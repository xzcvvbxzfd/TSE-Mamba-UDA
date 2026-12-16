"""Five-seed channel-specific test-time calibration-shift stress test and zero-retraining causal branch perturbation on Paderborn and KAIST 2023."""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

warnings.filterwarnings("ignore", category=FutureWarning)

from src.data import (
    PB_WINDOWS_PER_REC,
    get_paderborn_fold,
    load_paderborn_contract,
    load_paderborn_records,
    load_paderborn_signals,
)
from src.metrics import compute_metrics
from src.models import LogFreqFilterbank, MultiBandHilbertEnvelope, standardize_window
from src.utils import load_json_or_empty, save_json_atomic
from scripts.run_kaist import CACHE_DIR as KAIST_CACHE, FS as KAIST_FS, KAIST_CFG, NUM_CLASSES as KAIST_C, WIN_LEN as KAIST_L, WPR as KAIST_WPR, get_kaist_fold
from scripts.run_paderborn import LOCKED_JCAP, PB_CFG, SEEDS_5
from scripts.run_subzero import CACHE_DIR as SUB_CACHE, SEEDS_3, eval_cold_method
from src.engine import (
    BANDS_25K,
    BANDS_51K,
    V3MethodSpec,
    build_spec_env_pool_cache,
    build_tse_model_general,
    train_and_eval_fold_v3,
)

OUT_PATH = REPO_ROOT / "results" / "real_drift_and_causal.json"
TMP_CKPT = REPO_ROOT / "checkpoints" / "_tmp_eval_ckpt.pt"

# Physically realistic channel-specific drift: (name, gain_vib, gain_cur, off_vib_sigma, off_cur_sigma)
# IEPE vibration is AC-coupled (off_vib=0); Hall current is DC-coupled (off_cur in {0, 1, 3} sigma_cur)
DRIFT_LEVELS: list[tuple[str, float, float, float, float]] = [
    ("Clean", 1.0, 1.0, 0.0, 0.0),
    ("Hall offset +1s", 1.0, 1.0, 0.0, 1.0),
    ("Hall offset +3s", 1.0, 1.0, 0.0, 3.0),
    ("Dual gain 0.5x", 0.5, 0.5, 0.0, 0.0),
    ("Dual gain 2.0x", 2.0, 2.0, 0.0, 0.0),
    ("Dual gain 0.25x", 0.25, 0.25, 0.0, 0.0),
    ("Dual gain 4.0x", 4.0, 4.0, 0.0, 0.0),
    ("Comb (0.5x, Hall+3s)", 0.5, 0.5, 0.0, 3.0),
    ("Comb (0.25x, Hall+3s)", 0.25, 0.25, 0.0, 3.0),
]

CAUSAL_MODES = ["clean", "zero_T", "zero_S", "zero_E", "zero_cur", "zero_vib"]

NORM_SPECS = [
    ("Per-window z-score (Ours)", "window_zscore"),
    ("Demean + SrcStd", "window_demean_src_std"),
    ("Global z-score (Src)", "global_zscore"),
    ("Target-Global z-score (Tgt)", "target_global_zscore"),
]


@torch.no_grad()
def compute_tri_features(
    xz: torch.Tensor,
    log_fb: LogFreqFilterbank,
    hilb_env: MultiBandHilbertEnvelope,
    pool_k: int,
    win_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (xp, sp, en) bit-identically to v3_engine.py (float16)."""
    xp = F.avg_pool1d(xz, pool_k, pool_k).half()
    sp_l, en_l = [], []
    for b0 in range(0, xz.shape[0], 256):
        xb = xz[b0 : b0 + 256]
        bs_c, be_c = [], []
        for ch in range(2):
            xc = xb[:, ch]
            mag = torch.abs(torch.fft.rfft(xc.float(), dim=-1))[..., 1:] / math.sqrt(win_len)
            bd = log_fb(torch.log1p(mag * 10.0))
            bd = (bd - bd.mean(dim=-1, keepdim=True)) / bd.std(dim=-1, keepdim=True).clamp(min=1e-5)
            bs_c.append(bd)
            be_c.append(hilb_env(xc))
        sp_l.append(torch.stack(bs_c, dim=1))
        en_l.append(torch.stack(be_c, dim=1))
    return xp, torch.cat(sp_l, dim=0).half(), torch.cat(en_l, dim=0).half()


@torch.no_grad()
def build_norm_cache_for_fold(
    signals: np.ndarray,
    norm_mode: str,
    src_tr_idx: list[int],
    tgt_ad_idx: list[int],
    tgt_indices_set: set[int],
    wpr: int,
    win_len: int,
    fs: float,
    log_fb: LogFreqFilterbank,
    hilb_env: MultiBandHilbertEnvelope,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute per-fold (sp, en, xp) once and share across all 5 seeds."""
    src_arr = np.asarray(signals[src_tr_idx, :, : wpr * win_len], dtype=np.float32)
    src_mean = torch.from_numpy(src_arr.mean(axis=(0, 2)).astype(np.float32)).to(device).view(1, 2, 1)
    src_std = torch.from_numpy(np.maximum(src_arr.std(axis=(0, 2)).astype(np.float32), 1e-5)).to(device).view(1, 2, 1)
    del src_arr

    tgt_arr = np.asarray(signals[tgt_ad_idx, :, : wpr * win_len], dtype=np.float32)
    tgt_mean = torch.from_numpy(tgt_arr.mean(axis=(0, 2)).astype(np.float32)).to(device).view(1, 2, 1)
    tgt_std = torch.from_numpy(np.maximum(tgt_arr.std(axis=(0, 2)).astype(np.float32), 1e-5)).to(device).view(1, 2, 1)
    del tgt_arr

    pool_k = 4 if win_len == 16384 else 2
    n_rec = signals.shape[0]
    all_sp = torch.empty((n_rec, wpr, 2, 256), dtype=torch.float16, device=device)
    all_en = torch.empty((n_rec, wpr, 2, 6, 192), dtype=torch.float16, device=device)
    all_xp = torch.empty((n_rec, wpr, 2, win_len // pool_k), dtype=torch.float16, device=device)

    for start in range(0, n_rec, 24):
        stop = min(start + 24, n_rec)
        arr = np.array(signals[start:stop, :, : wpr * win_len], dtype=np.float32, copy=True)
        m = stop - start
        xw = torch.from_numpy(
            arr.reshape(m, 2, wpr, win_len).transpose(0, 2, 1, 3).reshape(-1, 2, win_len)
        ).to(device)
        if norm_mode == "target_global_zscore":
            # Source records use (src_mean, src_std); target records use (tgt_mean, tgt_std) from unlabeled t_ad
            is_tgt = torch.tensor([r in tgt_indices_set for r in range(start, stop)], device=device).repeat_interleave(wpr).view(-1, 1, 1)
            mu = torch.where(is_tgt, tgt_mean, src_mean)
            sd = torch.where(is_tgt, tgt_std, src_std)
            xz = torch.clamp((xw.float() - mu) / sd.clamp(min=1e-5), -10.0, 10.0)
        else:
            xz = standardize_window(xw, mode=norm_mode, src_mean=src_mean, src_std=src_std)
        xp, sp, en = compute_tri_features(xz, log_fb, hilb_env, pool_k, win_len)
        all_xp[start:stop] = xp.view(m, wpr, 2, win_len // pool_k)
        all_sp[start:stop] = sp.view(m, wpr, 2, 256)
        all_en[start:stop] = en.view(m, wpr, 2, 6, 192)
    return (all_sp, all_en, all_xp), src_mean, src_std, tgt_mean, tgt_std


@torch.no_grad()
def eval_drift_and_causal_fold(
    model: torch.nn.Module,
    norm_mode: str,
    run_causal: bool,
    signals: np.ndarray,
    records: list[dict],
    src_mean: torch.Tensor,
    src_std: torch.Tensor,
    tgt_mean: torch.Tensor,
    tgt_std: torch.Tensor,
    tgt_te_idx: list[int],
    wpr: int,
    win_len: int,
    num_classes: int,
    label_key: str,
    unit_key: str,
    log_fb: LogFreqFilterbank,
    hilb_env: MultiBandHilbertEnvelope,
    device: torch.device,
) -> tuple[dict[str, tuple[list[int], list[np.ndarray], list[str]]], dict[str, tuple[list[int], list[np.ndarray], list[str]]]]:
    model.eval()
    pool_k = 4 if win_len == 16384 else 2
    m = len(tgt_te_idx)
    raw_arr = np.array(signals[tgt_te_idx, :, : wpr * win_len], dtype=np.float32, copy=True)
    x_raw = torch.from_numpy(
        raw_arr.reshape(m, 2, wpr, win_len).transpose(0, 2, 1, 3).reshape(-1, 2, win_len)
    ).to(device)
    lbls = [int(records[r][label_key]) for r in tgt_te_idx]
    units = [str(records[r].get(unit_key, records[r].get("bearing", records[r].get("specimen_id")))) for r in tgt_te_idx]

    eval_mean = tgt_mean if norm_mode == "target_global_zscore" else src_mean
    eval_std = tgt_std if norm_mode == "target_global_zscore" else src_std
    eff_mode = "global_zscore" if norm_mode == "target_global_zscore" else norm_mode

    drift_out: dict[str, tuple[list[int], list[np.ndarray], list[str]]] = {}
    clean_tri: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    for dname, gv, gi, ov, oi in DRIFT_LEVELS:
        g_vec = torch.tensor([gv, gi], dtype=torch.float32, device=device).view(1, 2, 1)
        o_vec = torch.tensor([ov, oi], dtype=torch.float32, device=device).view(1, 2, 1) * src_std
        x_d = g_vec * x_raw + o_vec
        xz = standardize_window(x_d, mode=eff_mode, src_mean=eval_mean, src_std=eval_std)
        xp, sp, en = compute_tri_features(xz, log_fb, hilb_env, pool_k, win_len)
        if dname == "Clean":
            clean_tri = (xp, sp, en)

        probs_chunks = []
        for b0 in range(0, xp.shape[0], 256):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                lg = model(
                    xp[b0 : b0 + 256],
                    return_details=False,
                    pre_spec=sp[b0 : b0 + 256],
                    pre_env=en[b0 : b0 + 256],
                    already_standardized=True,
                )
            probs_chunks.append(F.softmax(lg.float(), dim=-1).cpu().numpy())
        pw = np.concatenate(probs_chunks, axis=0).reshape(m, wpr, num_classes).mean(axis=1)
        drift_out[dname] = (lbls, [pw[i] for i in range(m)], units)

    causal_out: dict[str, tuple[list[int], list[np.ndarray], list[str]]] = {}
    if run_causal:
        assert clean_tri is not None
        xp_c, sp_c, en_c = clean_tri
        mode_probs: dict[str, list[np.ndarray]] = {c: [] for c in CAUSAL_MODES}
        w_n = F.normalize(model.classifier_weight, dim=-1)
        for b0 in range(0, xp_c.shape[0], 256):
            xb = xp_c[b0 : b0 + 256]
            sb = sp_c[b0 : b0 + 256]
            eb = en_c[b0 : b0 + 256]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                v_out = model.vib_encoder(xb[:, 0], pre_spec=sb[:, 0], pre_env=eb[:, 0])
                c_out = model.cur_encoder(xb[:, 1], pre_spec=sb[:, 1], pre_env=eb[:, 1])
                for cmode in CAUSAL_MODES:
                    if cmode in ("zero_T", "zero_S", "zero_E"):
                        b_idx = {"zero_T": 0, "zero_S": 1, "zero_E": 2}[cmode]
                        def refuse(enc, out_d):
                            fs = [out_d["h_t"], out_d["h_s"], out_d["h_e"]]
                            fs[b_idx] = torch.zeros_like(fs[b_idx])
                            cat = torch.cat(fs, dim=-1)
                            bw = torch.softmax(enc.branch_gate(cat), dim=-1)
                            w = (torch.stack(fs, dim=1) * bw.unsqueeze(-1)).sum(dim=1)
                            return w + 0.5 * enc.branch_proj(cat)
                        hv = refuse(model.vib_encoder, v_out)
                        hc = refuse(model.cur_encoder, c_out)
                    else:
                        hv, hc = v_out["h"], c_out["h"]
                        if cmode == "zero_vib":
                            hv = torch.zeros_like(hv)
                        elif cmode == "zero_cur":
                            hc = torch.zeros_like(hc)
                    fused = model.concat_fuse(torch.cat([hv, hc], dim=-1))
                    feat = model.embed_norm(fused)
                    z_n = F.normalize(feat, dim=-1)
                    lg = model.cosine_scale * F.linear(z_n, w_n)
                    mode_probs[cmode].append(F.softmax(lg.float(), dim=-1).cpu().numpy())
        for cmode in CAUSAL_MODES:
            pw = np.concatenate(mode_probs[cmode], axis=0).reshape(m, wpr, num_classes).mean(axis=1)
            causal_out[cmode] = (lbls, [pw[i] for i in range(m)], units)

    del x_raw
    return drift_out, causal_out


def aggregate_seed_metric(ry: list[int], rp: list[np.ndarray], units: list[str], num_classes: int) -> dict[str, Any]:
    ry_a = np.asarray(ry, dtype=np.int64)
    rp_a = np.asarray(rp, dtype=np.float64)
    rm = compute_metrics(ry_a, rp_a, num_classes)
    u_acc: dict[str, list[int]] = {}
    preds = np.argmax(rp_a, axis=1)
    for u, y, p in zip(units, ry_a, preds):
        u_acc.setdefault(u, []).append(int(y == p))
    per_u = {u: float(np.mean(v)) for u, v in sorted(u_acc.items())}
    eq_u = float(np.mean(list(per_u.values())))
    return {
        "eq_unit_acc": eq_u,
        "rec_acc": float(rm["accuracy"]),
        "macro_f1": float(rm["macro_f1"]),
        "per_class_recall": [float(x) for x in rm["per_class_recall"]],
    }


def summarize_mode_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    eqs = np.asarray([r["eq_unit_acc"] for r in runs])
    f1s = np.asarray([r["macro_f1"] for r in runs])
    pcs = np.asarray([r["per_class_recall"] for r in runs])
    return {
        "eq_unit_mean": float(eqs.mean()),
        "eq_unit_sd": float(eqs.std(ddof=1)),
        "macro_f1_mean": float(f1s.mean()),
        "per_class_mean": pcs.mean(axis=0).tolist(),
        "per_class_sd": pcs.std(axis=0, ddof=1).tolist(),
        "values": eqs.tolist(),
    }


def run_task(
    data_root: dict[str, Any],
    task_key: str,
    task_name: str,
    n_folds: int,
    fold_fn,
    signals: np.ndarray,
    records: list[dict],
    cfg,
    wz_cache,
    num_classes: int,
    wpr: int,
    win_len: int,
    fs: float,
    label_key: str,
    unit_key: str,
    do_causal: bool,
    device: torch.device,
) -> None:
    t0 = time.perf_counter()
    print(f"\n================ {task_name} ================", flush=True)
    res = data_root.setdefault(task_key, {"drift": {}, "causal": {}})
    bands = BANDS_51K if fs > 30000.0 else BANDS_25K
    log_fb = LogFreqFilterbank(win_len, fs, 6.0, fs / 2.0, 256).to(device)
    hilb_env = MultiBandHilbertEnvelope(win_len, fs, carrier_bands_hz=bands, n_env_bands=192).to(device)

    for nlabel, nmode in NORM_SPECS:
        need_causal = do_causal and (nmode == "window_zscore")
        if nlabel in res["drift"] and (not need_causal or len(res["causal"]) == len(CAUSAL_MODES)):
            print(f"  [Skip cached] {task_name} / {nlabel}", flush=True)
            continue

        # Training uses precomputed fold cache (norm_mode='window_zscore' activates fast_cache path on our exact nmode tensors)
        spec_train = V3MethodSpec(nlabel, adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, norm_mode="window_zscore", **LOCKED_JCAP)
        drift_seed_runs: dict[str, list[dict[str, Any]]] = {d[0]: [] for d in DRIFT_LEVELS}
        causal_seed_runs: dict[str, list[dict[str, Any]]] = {c: [] for c in CAUSAL_MODES}

        # Precompute fold caches ONCE across all 5 seeds
        fold_caches = []
        for fold in range(n_folds):
            s_tr, s_va, t_ad, t_te = fold_fn(fold)
            tgt_set = set(t_ad) | set(t_te)
            if nmode == "window_zscore":
                src_arr = np.asarray(signals[s_tr, :, : wpr * win_len], dtype=np.float32)
                sm = torch.from_numpy(src_arr.mean(axis=(0, 2)).astype(np.float32)).to(device).view(1, 2, 1)
                ss = torch.from_numpy(np.maximum(src_arr.std(axis=(0, 2)).astype(np.float32), 1e-5)).to(device).view(1, 2, 1)
                del src_arr
                fold_caches.append((wz_cache, sm, ss, sm, ss, (s_tr, s_va, t_ad, t_te)))
            else:
                fc, sm, ss, tm, ts_ = build_norm_cache_for_fold(
                    signals, nmode, s_tr, t_ad, tgt_set, wpr, win_len, fs, log_fb, hilb_env, device
                )
                fold_caches.append((fc, sm, ss, tm, ts_, (s_tr, s_va, t_ad, t_te)))

        for seed in SEEDS_5:
            ts = time.perf_counter()
            d_ry = {d[0]: [] for d in DRIFT_LEVELS}
            d_rp = {d[0]: [] for d in DRIFT_LEVELS}
            d_un = {d[0]: [] for d in DRIFT_LEVELS}
            c_ry = {c: [] for c in CAUSAL_MODES}
            c_rp = {c: [] for c in CAUSAL_MODES}
            c_un = {c: [] for c in CAUSAL_MODES}

            for fold in range(n_folds):
                fc, sm, ss, tm, ts_, (s_tr, s_va, t_ad, t_te) = fold_caches[fold]
                train_out = train_and_eval_fold_v3(
                    spec_train, cfg, num_classes, seed, s_tr, s_va, t_ad, t_te, signals, records,
                    label_key=label_key, windows_per_record=wpr, window_length=win_len, sample_rate=fs,
                    precomputed_cache=fc,
                    save_ckpt_path=TMP_CKPT,
                )
                model = build_tse_model_general(spec_train, num_classes, sample_rate=fs, window_length=win_len).to(device)
                model.load_state_dict(torch.load(TMP_CKPT, map_location=device, weights_only=True))
                dout, cout = eval_drift_and_causal_fold(
                    model, nmode, need_causal, signals, records, sm, ss, tm, ts_, t_te,
                    wpr, win_len, num_classes, label_key, unit_key, log_fb, hilb_env, device,
                )
                del model

                # ASSERT BIT-EXACT CLEAN ACCURACY AGREEMENT!
                clean_y, clean_p, _ = dout["Clean"]
                clean_acc = compute_metrics(np.asarray(clean_y), np.asarray(clean_p), num_classes)["accuracy"]
                train_acc = float(train_out["test_rec_metrics"]["accuracy"])
                assert abs(clean_acc - train_acc) < 1e-5, (
                    f"MISMATCH on {task_key}/{nlabel}/seed={seed}/fold={fold}: clean={clean_acc} vs train={train_acc}"
                )

                for dname, (ly, lp, lu) in dout.items():
                    d_ry[dname].extend(ly); d_rp[dname].extend(lp); d_un[dname].extend(lu)
                if need_causal:
                    for cmode, (ly, lp, lu) in cout.items():
                        c_ry[cmode].extend(ly); c_rp[cmode].extend(lp); c_un[cmode].extend(lu)

            for dname in d_ry:
                drift_seed_runs[dname].append(aggregate_seed_metric(d_ry[dname], d_rp[dname], d_un[dname], num_classes))
            if need_causal:
                for cmode in c_ry:
                    causal_seed_runs[cmode].append(aggregate_seed_metric(c_ry[cmode], c_rp[cmode], c_un[cmode], num_classes))
            print(
                f"    [{nlabel}] seed={seed} ({time.perf_counter()-ts:.1f}s) | "
                f"Clean={drift_seed_runs['Clean'][-1]['eq_unit_acc']*100:.2f}% | "
                f"Hall+3s={drift_seed_runs['Hall offset +3s'][-1]['eq_unit_acc']*100:.2f}% | "
                f"Gain0.25x={drift_seed_runs['Dual gain 0.25x'][-1]['eq_unit_acc']*100:.2f}% | "
                f"Comb={drift_seed_runs['Comb (0.5x, Hall+3s)'][-1]['eq_unit_acc']*100:.2f}%",
                flush=True,
            )

        if nmode != "window_zscore":
            del fold_caches
            torch.cuda.empty_cache()

        res["drift"][nlabel] = {}
        for dname, *_ in DRIFT_LEVELS:
            s = summarize_mode_runs(drift_seed_runs[dname])
            res["drift"][nlabel][dname] = s
            print(f"  [Drift 5s] {nlabel:28s} | {dname:21s} | eq={s['eq_unit_mean']*100:6.2f}±{s['eq_unit_sd']*100:4.2f}%", flush=True)

        if need_causal:
            for cmode in CAUSAL_MODES:
                s = summarize_mode_runs(causal_seed_runs[cmode])
                res["causal"][cmode] = s
                print(
                    f"  [Causal 5s] {cmode:9s} | eq={s['eq_unit_mean']*100:6.2f}±{s['eq_unit_sd']*100:4.2f}% | "
                    f"cls={[round(x*100,1) for x in s['per_class_mean']]}",
                    flush=True,
                )

        save_json_atomic(OUT_PATH, data_root)

    del log_fb, hilb_env
    print(f"Finished {task_name} in {time.perf_counter()-t0:.1f}s", flush=True)


def run_linear_head_lofo(data_root: dict[str, Any]) -> None:
    lofo_blk = data_root.setdefault("subzero_lofo_extra", {})
    if "Abl: Linear head" in lofo_blk:
        print("  [Skip cached] Subzero LOFO Linear head", flush=True)
        return
    print("\n================ SUBZERO V2 LOFO: LINEAR HEAD (3 SEEDS) ================", flush=True)
    recs = json.loads((SUB_CACHE / "recordings.json").read_text(encoding="utf-8"))
    sigs = np.load(SUB_CACHE / "signals_float32.npy", mmap_mode="r")
    cache = build_spec_env_pool_cache(sigs, windows_per_record=93, window_length=16384, sample_rate=51200.0)
    sp = V3MethodSpec("Abl: Linear head", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_cosine_head=False, **LOCKED_JCAP)
    lofo_blk["Abl: Linear head"] = eval_cold_method(sp, recs, sigs, cache, src_t=-10, tgt_t=-30, seeds=SEEDS_3, lofo=True)
    save_json_atomic(OUT_PATH, data_root)
    del sigs, cache
    torch.cuda.empty_cache()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running 5-seed real-data drift, causal perturbation, and LOFO evaluation on:", device, flush=True)
    data = load_json_or_empty(OUT_PATH)

    # 0. Subzero LOFO Linear Head (3 seeds, ~35s)
    run_linear_head_lofo(data)

    # 1. Paderborn University (5 seeds x 4 folds x 4 norm modes)
    pb_recs = load_paderborn_records()
    pb_sigs = load_paderborn_signals()
    pb_contract = load_paderborn_contract()
    pb_cache = build_spec_env_pool_cache(pb_sigs, windows_per_record=PB_WINDOWS_PER_REC, window_length=16384, sample_rate=51200.0)

    def pb_fold(cond, f):
        fd = get_paderborn_fold(pb_recs, pb_sigs, pb_contract, target_condition=cond, fold=f)
        return fd.source_train_idx, fd.source_val_idx, fd.target_adapt_idx, fd.target_test_idx

    run_task(
        data, "pb_cross_speed", "PB Cross-Speed (1500->900)", 4,
        lambda f: pb_fold("N09_M07_F10", f),
        pb_sigs, pb_recs, PB_CFG, pb_cache, 3, PB_WINDOWS_PER_REC, 16384, 51200.0,
        "label", "bearing", True, device,
    )
    run_task(
        data, "pb_cross_load", "PB Cross-Load (0.7->0.1)", 4,
        lambda f: pb_fold("N15_M01_F10", f),
        pb_sigs, pb_recs, PB_CFG, pb_cache, 3, PB_WINDOWS_PER_REC, 16384, 51200.0,
        "label", "bearing", False, device,
    )
    del pb_sigs, pb_cache
    torch.cuda.empty_cache()

    # 2. KAIST 2023 (5 seeds x 3 folds x 4 norm modes)
    ka_recs = json.loads((KAIST_CACHE / "recordings.json").read_text(encoding="utf-8"))
    ka_sigs = np.load(KAIST_CACHE / "signals_float32.npy", mmap_mode="r")
    ka_cache = build_spec_env_pool_cache(ka_sigs, windows_per_record=KAIST_WPR, window_length=KAIST_L, sample_rate=KAIST_FS)

    run_task(
        data, "kaist_0_to_4", "KAIST 0->4 Nm", 3,
        lambda f: get_kaist_fold(ka_recs, "0Nm", "4Nm", f),
        ka_sigs, ka_recs, KAIST_CFG, ka_cache, KAIST_C, KAIST_WPR, KAIST_L, KAIST_FS,
        "label_index", "specimen_id", True, device,
    )
    run_task(
        data, "kaist_4_to_0", "KAIST 4->0 Nm", 3,
        lambda f: get_kaist_fold(ka_recs, "4Nm", "0Nm", f),
        ka_sigs, ka_recs, KAIST_CFG, ka_cache, KAIST_C, KAIST_WPR, KAIST_L, KAIST_FS,
        "label_index", "specimen_id", True, device,
    )
    del ka_sigs, ka_cache
    if TMP_CKPT.exists():
        TMP_CKPT.unlink()
    print(f"\nReal-data drift and causal perturbation experiments completed -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
