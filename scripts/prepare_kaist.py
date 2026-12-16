"""Prepare the KAIST 2023 multimodal rotating-machinery cache (25.6 kHz, 0.32 s windows, 3-fold splits).

Place the raw KAIST 2023 dataset under data/raw_kaist/ (or set TSE_MAMBA_DATA_ROOT)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np
import scipy.io as sio

from nptdms import TdmsFile

DATA_ROOT = Path(os.environ.get("TSE_MAMBA_DATA_ROOT", "data"))
ROOT = DATA_ROOT / "raw_kaist"
VIB_DIR = ROOT / "vibration"
CUR_DIR = ROOT / "current,temp"
OUT_DIR = DATA_ROOT / "cache_kaist_2023"

FS = 25600
WIN_LEN = 8192       # 0.32 s (identical physical duration to Subzero & Paderborn!)
WINS_PER_REC = 25    # 8.00 s per analysis record
REC_SAMPLES = WIN_LEN * WINS_PER_REC  # 204,800 samples

# 4 strictly disjoint 8.00 s blocks inside each 40 s segment (2.0 s guard gap between every adjacent block)
BLOCK_STARTS_SEC = (0.5, 10.5, 20.5, 30.5)

CLASSES = ("Normal", "BPFO", "BPFI", "Misalign", "Unbalance")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
LOADS = ("0Nm", "2Nm", "4Nm")

# Specimen list: (class_name, specimen_id, fold_group_3way, file_stem_suffix, start_offset_sec)
SPECIMENS = [
    ("Normal",    "Normal_S0",      0, "Normal",           0.0),
    ("Normal",    "Normal_S1",      1, "Normal",          40.0),
    ("Normal",    "Normal_S2",      2, "Normal",          80.0),
    ("BPFO",      "BPFO_03",        0, "BPFO_03",          0.0),
    ("BPFO",      "BPFO_10",        1, "BPFO_10",          0.0),
    ("BPFO",      "BPFO_30",        2, "BPFO_30",          0.0),
    ("BPFI",      "BPFI_03",        0, "BPFI_03",          0.0),
    ("BPFI",      "BPFI_10",        1, "BPFI_10",          0.0),
    ("BPFI",      "BPFI_30",        2, "BPFI_30",          0.0),
    ("Misalign",  "Misalign_01",    0, "Misalign_01",      0.0),
    ("Misalign",  "Misalign_03",    1, "Misalign_03",      0.0),
    ("Misalign",  "Misalign_05",    2, "Misalign_05",      0.0),
    ("Unbalance", "Unb_0583mg",     0, "Unbalance_0583mg", 0.0),
    ("Unbalance", "Unb_1169mg",     0, "Unbalance_1169mg", 0.0),
    ("Unbalance", "Unb_1751mg",     1, "Unbalance_1751mg", 0.0),
    ("Unbalance", "Unb_2239mg",     1, "Unbalance_2239mg", 0.0),
    ("Unbalance", "Unb_3318mg",     2, "Unbalance_3318mg", 0.0),
]


def find_vib_file(load: str, suffix: str) -> Path:
    p = VIB_DIR / f"{load}_{suffix}.mat"
    if p.exists():
        return p
    # Handle known dataset filename typo in 2Nm: "2Nm_Unbalalnce_xxxxmg.mat"
    p_typo = VIB_DIR / f"{load}_{suffix.replace('Unbalance', 'Unbalalnce')}.mat"
    if p_typo.exists():
        return p_typo
    raise FileNotFoundError(f"Missing vib file for {load}_{suffix}")


def find_cur_file(load: str, suffix: str) -> Path:
    p = CUR_DIR / f"{load}_{suffix}.tdms"
    if p.exists():
        return p
    raise FileNotFoundError(f"Missing cur file for {load}_{suffix}")


def load_paired_60s(load: str, suffix: str, offset_sec: float) -> tuple[np.ndarray, np.ndarray]:
    vpath = find_vib_file(load, suffix)
    cpath = find_cur_file(load, suffix)

    m = sio.loadmat(vpath, simplify_cells=True)["Signal"]
    v_fs = round(1.0 / float(m["x_values"]["increment"]))
    assert v_fs == FS, f"Unexpected vib fs {v_fs} in {vpath}"
    v_full = np.asarray(m["y_values"]["values"][:, 0], dtype=np.float64)  # Housing-A radial vibration x_A

    td = TdmsFile.read(cpath)
    ch = td["Log"]["cDAQ9185-1F486B5Mod2/ai0"]  # U-phase motor current (A)
    c_inc = float(ch.properties["wf_increment"])
    c_full = np.asarray(ch[:], dtype=np.float64)

    # Extract [offset_sec, offset_sec + 40.0] s on exact 25,600 Hz time grid
    n40 = 40 * FS
    v_start = int(round(offset_sec * FS))
    v_seg = v_full[v_start : v_start + n40]
    assert len(v_seg) == n40, f"Short vib seg {len(v_seg)} in {vpath}"

    t_target = offset_sec + np.arange(n40, dtype=np.float64) / FS
    t_cur_idx = t_target / c_inc
    c_seg = np.interp(t_cur_idx, np.arange(len(c_full), dtype=np.float64), c_full)
    return v_seg, c_seg


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_total = len(LOADS) * len(SPECIMENS) * len(BLOCK_STARTS_SEC)
    sigs = np.lib.format.open_memmap(
        OUT_DIR / "signals_float32.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n_total, 2, REC_SAMPLES),
    )
    records: list[dict] = []
    rec_idx = 0

    # Cache loaded (load, suffix, offset) to avoid re-reading 300s Normal 3 times
    for load in LOADS:
        for cls_name, spec_id, spec_fold, suffix, off_s in SPECIMENS:
            v60, c60 = load_paired_60s(load, suffix, off_s)
            for b_idx, b_start in enumerate(BLOCK_STARTS_SEC):
                s0 = int(round(b_start * FS))
                v_blk = v60[s0 : s0 + REC_SAMPLES]
                c_blk = c60[s0 : s0 + REC_SAMPLES]
                assert len(v_blk) == REC_SAMPLES and len(c_blk) == REC_SAMPLES
                sigs[rec_idx, 0] = v_blk.astype(np.float32)
                sigs[rec_idx, 1] = c_blk.astype(np.float32)
                records.append({
                    "recording_index": rec_idx,
                    "load": load,
                    "label_name": cls_name,
                    "label_index": CLASS_TO_IDX[cls_name],
                    "specimen_id": spec_id,
                    "specimen_fold": int(spec_fold),
                    "block_fold": int(b_idx),
                    "sample_rate_hz": FS,
                    "window_length": WIN_LEN,
                    "windows": WINS_PER_REC,
                    "samples_used": REC_SAMPLES,
                })
                rec_idx += 1
        print(f"Prepared KAIST load {load} ({rec_idx}/{n_total} records, elapsed {time.perf_counter()-t0:.1f}s)", flush=True)

    sigs.flush()
    with (OUT_DIR / "recordings.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # Basic signal & cross-load RMS audit
    sigs_ro = np.load(OUT_DIR / "signals_float32.npy", mmap_mode="r")
    load_stats = {}
    for load in LOADS:
        idxs = [r["recording_index"] for r in records if r["load"] == load]
        v_stds = [float(np.std(sigs_ro[i, 0])) for i in idxs]
        c_stds = [float(np.std(sigs_ro[i, 1])) for i in idxs]
        load_stats[load] = {
            "n_records": len(idxs),
            "vib_rms_mean": round(float(np.mean(v_stds)), 4),
            "cur_rms_mean": round(float(np.mean(c_stds)), 4),
        }
        print(f"  KAIST {load}: {load_stats[load]}")

    with (OUT_DIR / "kaist_audit.json").open("w", encoding="utf-8") as f:
        json.dump({"fs_hz": FS, "window_length": WIN_LEN, "windows_per_record": WINS_PER_REC, "load_stats": load_stats}, f, indent=2)
    print(f"DONE! Saved KAIST 2023 cache ({n_total} records, {n_total*WINS_PER_REC} windows) to {OUT_DIR} in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
