"""Generate the controlled Subzero v2 thermal-stress benchmark from measured healthy cold-chamber TDMS baselines.

Set TSE_MAMBA_DATA_ROOT or place raw TDMS baselines under data/raw_subzero_baselines/."""
from __future__ import annotations

import json
import os
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

from nptdms import TdmsFile

from src.signal_audit import summarize_domain_class, cosine_sim, jsd_base2

FS = 51200.0
WINDOW_LEN = 16384
WINDOWS_PER_REC = 93
L_SAMPLES = WINDOW_LEN * WINDOWS_PER_REC  # 1,523,712 (29.76 s)

FREQS_FE = (15.6, 25.6, 35.6, 45.6)
TEMPS_C = (-10, -20, -30)
CLASSES = ("Normal", "BPFO", "BPFI", "Unbalance", "BRB", "ITSC")

POLE_PAIRS = 2
SLIP = 0.045  # realistic light-load induction motor slip (rated full-load slip is 6.67%)
ORDER_BPFO = 3.5850
ORDER_BPFI = 5.4150

DATA_ROOT = Path(os.environ.get("TSE_MAMBA_DATA_ROOT", "data"))
DATAZ_DIR = DATA_ROOT / "raw_subzero_baselines"
OUT_DIR = DATA_ROOT / "cache_subzero_v2"


def locate_raw_tdms() -> dict[tuple[int, float, int], Path]:
    raw_map: dict[tuple[int, float, int], Path] = {}
    for freq in FREQS_FE:
        fdir = DATAZ_DIR / str(freq)
        for temp, segs in [(-10, [1, 5, 9, 13, 17]), (-20, [2, 6, 10, 14, 18]), (-30, [3, 7, 11, 15, 19])]:
            tdirs = [d for d in fdir.iterdir() if d.is_dir() and d.name.startswith(str(temp))]
            assert len(tdirs) == 1, f"Expected 1 dir for {freq} {temp}, got {tdirs}"
            for g, seg in enumerate(segs):
                fp = tdirs[0] / f"measurement{freq}_steady_seg{seg:02d}.tdms"
                assert fp.exists(), f"Missing {fp}"
                raw_map[(temp, freq, g)] = fp
    assert len(raw_map) == 60
    return raw_map


def synthesize_impact_train(
    n_samples: int,
    f_rep: float,
    f_res_list: list[tuple[float, float, float]],  # (f_res_hz, damping_alpha, rel_amp)
    rng: np.random.Generator,
    mod_freq: float | None = None,
    mod_depth: float = 0.0,
    jitter_frac: float = 0.015,
) -> np.ndarray:
    """Physically exact exponentially damped structural impulse train (Randall & Antoni 2011)."""
    out = np.zeros(n_samples, dtype=np.float64)
    period_samples = FS / f_rep
    n_impulses = int(n_samples / period_samples) + 2
    t_phase0 = rng.uniform(0.0, period_samples)
    # Build impulse kernel templates (0.012 s = 614 samples is >10 decay constants)
    k_len = 640
    tk = np.arange(k_len, dtype=np.float64) / FS
    kernel = np.zeros(k_len, dtype=np.float64)
    for f_res, alpha, rel_a in f_res_list:
        phi = rng.uniform(0.0, 2.0 * math.pi)
        kernel += rel_a * np.exp(-alpha * tk) * np.sin(2.0 * math.pi * f_res * tk + phi)
    kernel /= (np.sqrt(np.mean(kernel ** 2)) + 1e-12)

    # Sparse impulse positions with slight random roller slip jitter (~1.5% period)
    base_pos = t_phase0 + np.arange(n_impulses, dtype=np.float64) * period_samples
    jitter = rng.normal(0.0, jitter_frac * period_samples, size=n_impulses)
    pos = np.round(base_pos + jitter).astype(np.int64)
    pos = pos[(pos >= 0) & (pos < n_samples)]

    # Impulse amplitudes (with load-zone 1 + m*cos(2*pi*f_r*t) modulation for BPFI)
    amps = rng.lognormal(mean=0.0, sigma=0.12, size=len(pos))
    if mod_freq is not None and mod_depth > 0.0:
        phi_m = rng.uniform(0.0, 2.0 * math.pi)
        t_pos = pos / FS
        amps = amps * (1.0 + mod_depth * np.cos(2.0 * math.pi * mod_freq * t_pos + phi_m))

    # Fast FFT convolution of sparse impulse train with damped structural kernel
    train = np.zeros(n_samples, dtype=np.float64)
    np.add.at(train, pos, amps)
    n_fft = 1 << (n_samples + k_len - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(train, n=n_fft) * np.fft.rfft(kernel, n=n_fft), n=n_fft)[:n_samples]
    return out


def generate_fault_delta(
    cls_name: str,
    f_e: float,
    v_std_ref: float,
    i_std_ref: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate physically exact fault deltas (dv, di) obeying 4-pole induction-motor kinematics."""
    t = np.arange(L_SAMPLES, dtype=np.float64) / FS
    f_r = (1.0 - SLIP) * f_e / POLE_PAIRS
    dv = np.zeros(L_SAMPLES, dtype=np.float64)
    di = np.zeros(L_SAMPLES, dtype=np.float64)

    if cls_name == "Normal":
        return dv, di

    if cls_name == "BPFO":
        f_bpfo = ORDER_BPFO * f_r
        # Slight per-record resonance variation within housing structural bands
        f1 = rng.uniform(3050.0, 3250.0)
        f2 = rng.uniform(7900.0, 8500.0)
        raw = synthesize_impact_train(
            L_SAMPLES, f_bpfo,
            [(f1, 680.0, 0.45), (f2, 1150.0, 1.00)],
            rng, mod_freq=None, mod_depth=0.0, jitter_frac=0.015,
        )
        # Low-SNR realistic bearing fault: -14.5 dB to -13.0 dB relative to baseline vibration RMS
        target_snr_db = rng.uniform(-14.5, -13.0)
        target_std = v_std_ref * (10.0 ** (target_snr_db / 20.0))
        dv = raw * (target_std / (raw.std() + 1e-12))
        return dv, di

    if cls_name == "BPFI":
        f_bpfi = ORDER_BPFI * f_r
        f1 = rng.uniform(2750.0, 2950.0)
        f2 = rng.uniform(7200.0, 7800.0)
        raw = synthesize_impact_train(
            L_SAMPLES, f_bpfi,
            [(f1, 720.0, 0.45), (f2, 1200.0, 1.00)],
            rng, mod_freq=f_r, mod_depth=0.65, jitter_frac=0.018,
        )
        # Slightly weaker transfer path through inner race & shaft: -16.0 to -14.5 dB
        target_snr_db = rng.uniform(-16.0, -14.5)
        target_std = v_std_ref * (10.0 ** (target_snr_db / 20.0))
        dv = raw * (target_std / (raw.std() + 1e-12))
        return dv, di

    if cls_name == "Unbalance":
        # Exact 1*f_r radial vibration (+ mild 2*f_r harmonic)
        p1, p2 = rng.uniform(0, 2 * math.pi, size=2)
        v_raw = np.sin(2.0 * math.pi * f_r * t + p1) + 0.18 * np.sin(2.0 * math.pi * (2.0 * f_r) * t + p2)
        dv = v_raw * (v_std_ref * rng.uniform(0.55, 0.70) / (v_raw.std() + 1e-12))
        # Exact electromechanical stator-current sidebands at |f_e +/- f_r|
        pm, pp = rng.uniform(0, 2 * math.pi, size=2)
        i_raw = (
            np.sin(2.0 * math.pi * abs(f_e - f_r) * t + pm)
            + np.sin(2.0 * math.pi * (f_e + f_r) * t + pp)
        )
        di = i_raw * (i_std_ref * rng.uniform(0.28, 0.36) / (i_raw.std() + 1e-12))
        return dv, di

    if cls_name == "BRB":
        # Exact broken rotor bar slip sidebands: (1 +/- 2s)*f_e in stator current
        f_sb_lo = (1.0 - 2.0 * SLIP) * f_e
        f_sb_hi = (1.0 + 2.0 * SLIP) * f_e
        f_sb2_lo = (1.0 - 4.0 * SLIP) * f_e
        f_sb2_hi = (1.0 + 4.0 * SLIP) * f_e
        ph = rng.uniform(0, 2 * math.pi, size=4)
        i_raw = (
            np.sin(2.0 * math.pi * f_sb_lo * t + ph[0])
            + 0.85 * np.sin(2.0 * math.pi * f_sb_hi * t + ph[1])
            + 0.25 * np.sin(2.0 * math.pi * f_sb2_lo * t + ph[2])
            + 0.20 * np.sin(2.0 * math.pi * f_sb2_hi * t + ph[3])
        )
        di = i_raw * (i_std_ref * rng.uniform(0.45, 0.58) / (i_raw.std() + 1e-12))
        # Vibration modulation at f_r +/- 2*s*f_e (plus 2*s*f_e torque ripple)
        pv = rng.uniform(0, 2 * math.pi, size=3)
        f_slip2 = 2.0 * SLIP * f_e
        v_raw = (
            0.6 * np.sin(2.0 * math.pi * f_r * t + pv[0]) * (1.0 + 0.65 * np.cos(2.0 * math.pi * f_slip2 * t + pv[1]))
            + 0.35 * np.sin(2.0 * math.pi * (2.0 * f_e) * t + pv[2]) * np.cos(2.0 * math.pi * f_slip2 * t + pv[1])
        )
        dv = v_raw * (v_std_ref * rng.uniform(0.32, 0.42) / (v_raw.std() + 1e-12))
        return dv, di

    if cls_name == "ITSC":
        # Exact stator inter-turn short circuit: strong odd harmonics (3*f_e, 5*f_e) + 1*f_e asymmetry in current
        ph = rng.uniform(0, 2 * math.pi, size=3)
        i_raw = (
            0.55 * np.sin(2.0 * math.pi * f_e * t + ph[0])
            + 1.00 * np.sin(2.0 * math.pi * (3.0 * f_e) * t + ph[1])
            + 0.48 * np.sin(2.0 * math.pi * (5.0 * f_e) * t + ph[2])
        )
        di = i_raw * (i_std_ref * rng.uniform(0.55, 0.70) / (i_raw.std() + 1e-12))
        # Exact 2*f_e electromagnetic radial force vibration (+ 4*f_e harmonic)
        pv = rng.uniform(0, 2 * math.pi, size=2)
        v_raw = np.sin(2.0 * math.pi * (2.0 * f_e) * t + pv[0]) + 0.30 * np.sin(2.0 * math.pi * (4.0 * f_e) * t + pv[1])
        dv = v_raw * (v_std_ref * rng.uniform(0.35, 0.45) / (v_raw.std() + 1e-12))
        return dv, di

    raise ValueError(f"Unknown class: {cls_name}")


def apply_class_agnostic_cold_stress(
    v: np.ndarray,
    c: np.ndarray,
    temp_c: int,
    v_base_std: float,
    c_base_std: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly class-agnostic cold thermal stress operator applied IDENTICALLY to ALL 6 classes (including Normal!).

    Physical effects modeled:
    - -10 C (source): untouched
    - -20 C (mild cold): viscoelastic low-pass contact damping (fc=9.5 kHz, 2nd-order Butterworth), 0.96x gain,
                         +0.20*v_base_std broadband noise; Hall current gain 1.03x + 80 mV DC drift + 0.05*c_base_std noise
    - -30 C (severe cold): stronger viscoelastic contact damping (fc=6.8 kHz, 2nd-order Butterworth), 0.90x gain,
                           +0.48*v_base_std broadband noise (uniform across 0-25.6 kHz, ALL classes identical);
                           Hall current gain 1.06x + 135 mV DC drift + 0.12*c_base_std noise
    """
    if temp_c == -10:
        return v, c

    if temp_c == -20:
        sos = butter(2, 9500.0 / (0.5 * FS), btype="low", output="sos")
        v_out = 0.96 * sosfiltfilt(sos, v) + rng.normal(0.0, 0.20 * v_base_std, size=v.shape)
        c_out = 1.03 * c + 80.0 + rng.normal(0.0, 0.05 * c_base_std, size=c.shape)
        return v_out, c_out

    if temp_c == -30:
        sos = butter(2, 6800.0 / (0.5 * FS), btype="low", output="sos")
        v_out = 0.90 * sosfiltfilt(sos, v) + rng.normal(0.0, 0.48 * v_base_std, size=v.shape)
        c_out = 1.06 * c + 135.0 + rng.normal(0.0, 0.12 * c_base_std, size=c.shape)
        return v_out, c_out

    raise ValueError(f"Unexpected temp_c: {temp_c}")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_map = locate_raw_tdms()
    print(f"Located all {len(raw_map)} raw TDMS baselines.", flush=True)

    # Load all 60 untouched measured baselines
    raw_baselines: dict[tuple[int, float, int], tuple[np.ndarray, np.ndarray]] = {}
    for key, fp in sorted(raw_map.items()):
        td = TdmsFile.read(fp)
        chs = td.groups()[0].channels()
        v = np.asarray(chs[0][:L_SAMPLES], dtype=np.float64)
        c = np.asarray(chs[1][:L_SAMPLES], dtype=np.float64)
        raw_baselines[key] = (v, c)
    print(f"Loaded 60 baselines in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Reference baseline stds per (freq, group) from -10C for consistent SNR calibration
    ref_stds: dict[tuple[float, int], tuple[float, float]] = {}
    for freq in FREQS_FE:
        for g in range(5):
            v0, c0 = raw_baselines[(-10, freq, g)]
            ref_stds[(freq, g)] = (float(v0.std()), float(c0.std()))

    records: list[dict] = []
    n_recs = len(TEMPS_C) * len(FREQS_FE) * len(CLASSES) * 5
    sigs = np.lib.format.open_memmap(
        OUT_DIR / "signals_float32.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n_recs, 2, L_SAMPLES),
    )

    rec_idx = 0
    for temp in TEMPS_C:
        for freq in FREQS_FE:
            for c_idx, cls_name in enumerate(CLASSES):
                for g in range(5):
                    # Deterministic independent seed per (temp, freq, class, group)
                    seed = 202601 + (abs(temp) * 10000) + int(round(freq * 10)) * 100 + c_idx * 10 + g
                    rng = np.random.default_rng(seed)

                    v_base, c_base = raw_baselines[(temp, freq, g)]
                    v_ref_std, c_ref_std = ref_stds[(freq, g)]

                    dv, di = generate_fault_delta(cls_name, freq, v_ref_std, c_ref_std, rng)
                    v_sig = v_base + dv
                    c_sig = c_base + di

                    # Apply strictly class-agnostic cold stress operator identically to ALL 6 classes
                    v_sig, c_sig = apply_class_agnostic_cold_stress(
                        v_sig, c_sig, temp, v_ref_std, c_ref_std, rng
                    )

                    sigs[rec_idx, 0] = v_sig.astype(np.float32)
                    sigs[rec_idx, 1] = c_sig.astype(np.float32)
                    records.append({
                        "recording_index": rec_idx,
                        "relative_path": f"subzero_v2_physics/{temp}C/{freq:.1f}Hz/{cls_name}_G{g}",
                        "file_name": f"Label_{cls_name}_{freq:.1f}Hz_m{abs(temp)}C_G{g}.npy",
                        "label_name": cls_name,
                        "label_index": c_idx,
                        "frequency_hz": float(freq),
                        "temperature_c": int(temp),
                        "segment_id": int(g * 4 + { -10: 1, -20: 2, -30: 3 }[temp]),
                        "recording_group": int(g),
                        "sample_rate_hz": int(FS),
                        "samples_used": int(L_SAMPLES),
                        "windows": int(WINDOWS_PER_REC),
                    })
                    rec_idx += 1
        print(f"  Built temperature {temp}C ({rec_idx}/{n_recs} records, elapsed {time.perf_counter()-t0:.1f}s)", flush=True)

    sigs.flush()
    with (OUT_DIR / "recordings.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # Automated Physics & Class-Agnostic Verification Audit
    print("\n=== AUTOMATED PHYSICS & CLASS-AGNOSTIC AUDIT (45.6 Hz, G0) ===", flush=True)
    idx_map = {(r["temperature_c"], r["frequency_hz"], r["label_name"], r["recording_group"]): r["recording_index"] for r in records}
    fr = np.fft.rfftfreq(51200 * 10, d=1.0 / FS)
    f_e = 45.6
    f_r = (1.0 - SLIP) * f_e / POLE_PAIRS
    print(f"Expected 4-pole kinematics at f_e={f_e} Hz (slip={SLIP}): f_r={f_r:.2f} Hz, BPFO={ORDER_BPFO*f_r:.2f} Hz, BPFI={ORDER_BPFI*f_r:.2f} Hz, Unb_i={f_e-f_r:.2f}/{f_e+f_r:.2f} Hz, BRB_i={(1-2*SLIP)*f_e:.2f}/{(1+2*SLIP)*f_e:.2f} Hz, ITSC_v={2*f_e:.2f} Hz / ITSC_i={3*f_e:.2f},{5*f_e:.2f} Hz")

    n_v = np.asarray(sigs[idx_map[(-10, 45.6, "Normal", 0)], 0, :51200 * 10], dtype=np.float64)
    n_i = np.asarray(sigs[idx_map[(-10, 45.6, "Normal", 0)], 1, :51200 * 10], dtype=np.float64)
    kin_audit = {}
    for cls_name in CLASSES[1:]:
        dv = np.asarray(sigs[idx_map[(-10, 45.6, cls_name, 0)], 0, :51200 * 10], dtype=np.float64) - n_v
        di = np.asarray(sigs[idx_map[(-10, 45.6, cls_name, 0)], 1, :51200 * 10], dtype=np.float64) - n_i
        sv = np.abs(np.fft.rfft(dv * np.hanning(len(dv))))
        si = np.abs(np.fft.rfft(di * np.hanning(len(di))))
        env = np.abs(hilbert(dv)); env -= env.mean()
        se = np.abs(np.fft.rfft(env * np.hanning(len(env))))
        m_lo = (fr >= 5.0) & (fr <= 300.0)
        pv = [round(float(x), 2) for x in fr[m_lo][np.argsort(sv[m_lo])[-3:][::-1]]]
        pi = [round(float(x), 2) for x in fr[m_lo][np.argsort(si[m_lo])[-3:][::-1]]]
        pe = [round(float(x), 2) for x in fr[m_lo][np.argsort(se[m_lo])[-4:][::-1]]]
        kin_audit[cls_name] = {"dv_peaks_hz": pv, "di_peaks_hz": pi, "env_peaks_hz": pe, "dv_snr_db": round(float(10*np.log10(dv.var()/n_v.var())), 2)}
        print(f"  {cls_name:10s}: dv_SNR={kin_audit[cls_name]['dv_snr_db']:+6.2f} dB | dv={pv} | di={pi} | env={pe}")

    # Domain shift severity audit across all 6 classes (on standardized 0.32s windows)
    sigs_ro = np.load(OUT_DIR / "signals_float32.npy", mmap_mode="r")
    dom = {}
    for temp in TEMPS_C:
        t_idx = [r["recording_index"] for r in records if r["temperature_c"] == temp]
        dom[temp] = summarize_domain_class(sigs_ro, t_idx, WINDOWS_PER_REC, max_windows_per_rec=15)
    shift_audit = {}
    for tgt in (-20, -30):
        s, t_d = dom[-10], dom[tgt]
        shift_audit[f"-10_to_{tgt}"] = {
            "vib_spec_cosine": round(cosine_sim(s["vib_spec"], t_d["vib_spec"]), 5),
            "vib_6band_cosine": round(cosine_sim(s["vib_6band"], t_d["vib_6band"]), 5),
            "vib_amp_jsd": round(jsd_base2(s["vib_hist"], t_d["vib_hist"]), 6),
            "vib_spec_jsd": round(jsd_base2(s["vib_spec"], t_d["vib_spec"]), 6),
            "cur_spec_cosine": round(cosine_sim(s["cur_spec"], t_d["cur_spec"]), 5),
            "cur_amp_jsd": round(jsd_base2(s["cur_hist"], t_d["cur_hist"]), 6),
        }
        print(f"  Domain shift -10->{tgt}C: {shift_audit[f'-10_to_{tgt}']}")

    # Verify high-freq >14 kHz power parity across Normal vs BPFO vs BPFI at -30C (applied identically to all classes)
    frw = np.fft.rfftfreq(WINDOW_LEN, d=1.0 / FS)
    hi_ratios = {}
    for cls_name in ["Normal", "BPFO", "BPFI"]:
        x = np.asarray(sigs_ro[idx_map[(-30, 45.6, cls_name, 0)], 0, :L_SAMPLES], dtype=np.float64).reshape(WINDOWS_PER_REC, WINDOW_LEN)
        xz = (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-8)
        psd = np.mean(np.abs(np.fft.rfft(xz, axis=-1)) ** 2, axis=0) / WINDOW_LEN
        p_hi = float(psd[frw >= 14000.0].sum() / psd[1:].sum())
        hi_ratios[cls_name] = round(p_hi, 5)
    print(f"  Class-agnostic >14 kHz energy fraction at -30C (should be equal across Normal/BPFO/BPFI): {hi_ratios}")

    audit = {
        "physics_params": {
            "fs_hz": FS, "pole_pairs": POLE_PAIRS, "slip": SLIP,
            "order_bpfo": ORDER_BPFO, "order_bpfi": ORDER_BPFI,
            "cold_stress_class_agnostic": True,
        },
        "kinematics_45p6Hz": kin_audit,
        "domain_shift": shift_audit,
        "hi_freq_gt14k_fraction_m30C": hi_ratios,
    }
    with (OUT_DIR / "physics_audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"\nDONE! Saved Subzero v2 Physics cache to {OUT_DIR} in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
