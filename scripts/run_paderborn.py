"""Five-seed evaluation on Paderborn University Cross-Speed and Cross-Load transfers under frozen hyperparameters."""
from __future__ import annotations

import json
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

from src.data import (
    PB_WINDOWS_PER_REC,
    get_paderborn_fold,
    load_paderborn_contract,
    load_paderborn_records,
    load_paderborn_signals,
)
from src.metrics import compute_metrics
from src.utils import load_json_or_empty, save_json_atomic, summarize_seeds
from src.engine import V3MethodSpec, V3RunConfig, build_spec_env_pool_cache, train_and_eval_fold_v3

OUT_PATH = REPO_ROOT / "results" / "paderborn_results.json"
SEEDS_5 = [2026, 3407, 4219, 7713, 9011]
PB_CFG = V3RunConfig(epochs=24, batch_size=256, lr=3.0e-3, warmup_epochs=8, selection_start_epoch=14)

# Frozen JCAP-Align weights selected on Subzero v2 development seed 2026
LOCKED_JCAP = dict(w_uda=0.50, w_scoral=0.0, w_aux_scoral=0.0, w_proto=0.20, w_mcc=0.10, w_bal=0.04)


def coral_align(xs: np.ndarray, xt: np.ndarray, reg: float = 0.1) -> np.ndarray:
    ms, mt = xs.mean(0, keepdims=True), xt.mean(0, keepdims=True)
    cs = np.cov(xs - ms, rowvar=False) + reg * np.eye(xs.shape[1])
    ct = np.cov(xt - mt, rowvar=False) + reg * np.eye(xt.shape[1])
    es, vs = np.linalg.eigh(cs); es = np.maximum(es, 1e-6)
    et, vt = np.linalg.eigh(ct); et = np.maximum(et, 1e-6)
    return (xs - ms) @ ((vs / np.sqrt(es)) @ vs.T) @ ((vt * np.sqrt(et)) @ vt.T) + mt


def run_shallow_paderborn(recs, sigs, contract, sp_np, en_np, target_condition: str) -> dict[str, Any]:
    n_rec, wpr = sp_np.shape[0], sp_np.shape[1]
    sp_p = sp_np.reshape(n_rec, wpr, 2, 32, 8).mean(-1).reshape(n_rec, wpr, -1)
    en_p = en_np.reshape(n_rec, wpr, 2, 6, 24, 8).mean(-1).reshape(n_rec, wpr, -1)
    feats = np.concatenate([sp_p, en_p], axis=-1).astype(np.float64)
    out = {}
    for mname in ("Shallow LR", "Shallow RBF-SVM", "Shallow CORAL + RBF-SVM"):
        rec_y, rec_p = [], []
        b_acc: dict[str, list[int]] = {}
        for fold in range(4):
            fd = get_paderborn_fold(recs, sigs, contract, target_condition=target_condition, fold=fold)
            x_tr = feats[fd.source_train_idx].reshape(-1, 352)
            y_tr = np.repeat([recs[r]["label"] for r in fd.source_train_idx], wpr)
            x_ad = feats[fd.target_adapt_idx].reshape(-1, 352)
            x_te = feats[fd.target_test_idx].reshape(-1, 352)

            sc = StandardScaler().fit(x_tr)
            x_tr_s, x_te_s = sc.transform(x_tr), sc.transform(x_te)
            if mname == "Shallow CORAL + RBF-SVM":
                x_tr_s = coral_align(x_tr_s, sc.transform(x_ad), reg=0.1)
            if mname == "Shallow LR":
                clf = LogisticRegression(C=1.0, max_iter=500).fit(x_tr_s, y_tr)
            else:
                clf = SVC(C=3.0, kernel="rbf", probability=True, random_state=2026).fit(x_tr_s, y_tr)
            p_te = clf.predict_proba(x_te_s).reshape(len(fd.target_test_idx), wpr, 3).mean(axis=1)
            for i, ridx in enumerate(fd.target_test_idx):
                lbl = int(recs[ridx]["label"])
                rec_y.append(lbl); rec_p.append(p_te[i])
                b_acc.setdefault(recs[ridx]["bearing"], []).append(int(np.argmax(p_te[i]) == lbl))
        rm = compute_metrics(np.asarray(rec_y), np.asarray(rec_p), 3)
        per_b = {b: float(np.mean(v)) for b, v in sorted(b_acc.items())}
        eq_b = float(np.mean(list(per_b.values())))
        out[mname] = {
            "equal_bearing_accuracy": {"mean": eq_b, "sd": 0.0, "values": [eq_b]},
            "per_bearing_mean": per_b,
            "record_accuracy": {"mean": rm["accuracy"], "sd": 0.0, "values": [rm["accuracy"]]},
            "record_macro_f1": {"mean": rm["macro_f1"], "sd": 0.0, "values": [rm["macro_f1"]]},
            "record_brier": {"mean": rm["brier"], "sd": 0.0, "values": [rm["brier"]]},
            "record_ece": {"mean": rm["ece"], "sd": 0.0, "values": [rm["ece"]]},
            "per_class_recall_mean": rm["per_class_recall"],
        }
        print(f"  [PB {target_condition}] {mname:28s} | eq_b={eq_b*100:6.2f}% f1={rm['macro_f1']*100:6.2f}% | [N,O,I]={[round(x*100,1) for x in rm['per_class_recall']]}", flush=True)
    return out


def eval_pb_method(spec: V3MethodSpec, recs, sigs, contract, cache, target_condition: str, seeds: list[int], target_only: bool = False) -> dict[str, Any]:
    t_all = time.perf_counter()
    seed_runs = []
    for seed in seeds:
        rec_y, rec_p, win_y_all, win_p_all = [], [], [], []
        b_acc: dict[str, list[int]] = {}
        tr_sec = 0.0
        n_params = 0
        for fold in range(4):
            fd = get_paderborn_fold(recs, sigs, contract, target_condition=target_condition, fold=fold)
            if target_only:
                # Train strictly on labeled target-adaptation bearings (validating on source_val)
                s_tr = fd.target_adapt_idx
                s_va = fd.source_val_idx
                t_ad = fd.target_adapt_idx
                spec_eff = V3MethodSpec(spec.name, adaptation="none", fusion_mode=spec.fusion_mode, mod_drop=spec.mod_drop)
            else:
                s_tr, s_va, t_ad = fd.source_train_idx, fd.source_val_idx, fd.target_adapt_idx
                spec_eff = spec
            out = train_and_eval_fold_v3(
                spec_eff, PB_CFG, 3, seed, s_tr, s_va, t_ad, fd.target_test_idx, sigs, recs,
                label_key="label", windows_per_record=PB_WINDOWS_PER_REC, window_length=16384, sample_rate=51200.0,
                precomputed_cache=cache,
            )
            tr_sec += out["train_seconds"]
            n_params = out["n_params"]
            for ridx in sorted(out["per_record_probs"].keys()):
                lbl, prob = out["per_record_probs"][ridx]
                rec_y.append(lbl); rec_p.append(prob)
                b_acc.setdefault(recs[ridx]["bearing"], []).append(int(np.argmax(prob) == lbl))
            win_y_all.append(out["window_labels"]); win_p_all.append(out["window_probs"])

        ry_arr, rp_arr = np.asarray(rec_y, dtype=np.int64), np.asarray(rec_p, dtype=np.float64)
        rm = compute_metrics(ry_arr, rp_arr, 3)
        wm = compute_metrics(np.concatenate(win_y_all), np.concatenate(win_p_all), 3)
        per_b = {b: float(np.mean(v)) for b, v in sorted(b_acc.items())}
        eq_b = float(np.mean(list(per_b.values())))
        seed_runs.append({
            "seed": seed, "n_params": n_params, "train_seconds": tr_sec,
            "equal_bearing_acc": eq_b, "per_bearing_acc": per_b,
            "record_metrics": rm, "window_metrics": wm,
            "rec_y": ry_arr.tolist(), "rec_pred": np.argmax(rp_arr, axis=1).tolist(),
        })
    summ = summarize_seeds(seed_runs, 3)
    # Keep per-seed per-bearing matrix for exact physical-unit statistical tests!
    summ["per_bearing_by_seed"] = {str(r["seed"]): r["per_bearing_acc"] for r in seed_runs}
    print(
        f"  [PB {target_condition}] {spec.name:28s} | "
        f"eq_b={summ['equal_bearing_accuracy']['mean']*100:6.2f}±{summ['equal_bearing_accuracy']['sd']*100:4.2f}% "
        f"f1={summ['record_macro_f1']['mean']*100:6.2f}% | win={summ['window_accuracy']['mean']*100:6.2f}% | "
        f"[N,O,I]={[round(x*100,1) for x in summ['per_class_recall_mean']]} | {time.perf_counter()-t_all:.1f}s",
        flush=True,
    )
    return summ


def main():
    recs = load_paderborn_records()
    sigs = load_paderborn_signals()
    contract = load_paderborn_contract()
    print("Precomputing Paderborn GPU cache...", flush=True)
    cache = build_spec_env_pool_cache(sigs, windows_per_record=PB_WINDOWS_PER_REC, window_length=16384, sample_rate=51200.0)
    sp_np = cache[0].float().cpu().numpy()
    en_np = cache[1].float().cpu().numpy()

    data = load_json_or_empty(OUT_PATH)

    main_specs = [
        V3MethodSpec("TSE-Mamba (Source-only)", adaptation="none", fusion_mode="concat", mod_drop=0.0),
        V3MethodSpec("DANN", adaptation="dann", fusion_mode="concat", mod_drop=0.0, w_uda=0.40),
        V3MethodSpec("Deep CORAL", adaptation="coral", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("CDAN", adaptation="cdan", fusion_mode="concat", mod_drop=0.0, w_uda=0.40),
        V3MethodSpec("JAN / JMMD", adaptation="jmmd", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("DSAN / LMMD", adaptation="lmmd", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("MCC", adaptation="mcc", fusion_mode="concat", mod_drop=0.0),
        V3MethodSpec("SHOT", adaptation="shot", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("BNM", adaptation="bnm", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("DALN", adaptation="daln", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("CAT (fair)", adaptation="cat_fair", fusion_mode="concat", mod_drop=0.0),
        V3MethodSpec("OSAA (fair)", adaptation="osaa_fair", fusion_mode="concat", mod_drop=0.0),
        V3MethodSpec("Kim et al. (2025)", adaptation="coral", arch="kim2025", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("VibrMamba-UDA (MM)", adaptation="coral", arch="vibrmamba_mm", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("TSE-Mamba-UDA (Ours)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
        V3MethodSpec("Joint-Supervised Ref.", adaptation="oracle", fusion_mode="concat", mod_drop=0.0),
    ]

    ablation_specs = [
        V3MethodSpec("Abl: Global z-score", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, norm_mode="global_zscore", **LOCKED_JCAP),
        V3MethodSpec("Abl: Vibration only", adaptation="cap_jmmd", input_mode="vibration", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
        V3MethodSpec("Abl: T+S (w/o E)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_envelope=False, **LOCKED_JCAP),
        V3MethodSpec("Abl: S+E (w/o T)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_temporal=False, **LOCKED_JCAP),
        V3MethodSpec("Abl: T+E (w/o S)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_spectral=False, **LOCKED_JCAP),
        V3MethodSpec("Abl: Cross-modal gate", adaptation="cap_jmmd", fusion_mode="reliability_gate", mod_drop=0.0, **LOCKED_JCAP),
        V3MethodSpec("Abl: w/o ModDrop", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
        V3MethodSpec("Abl: Linear head", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_cosine_head=False, **LOCKED_JCAP),
        V3MethodSpec("Abl: 1D ResNet", adaptation="cap_jmmd", backbone="resnet", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
        V3MethodSpec("Abl: BiGRU", adaptation="cap_jmmd", backbone="gru", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
        V3MethodSpec("Abl: Transformer", adaptation="cap_jmmd", backbone="transformer", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
    ]

    for cond, tkey in [("N09_M07_F10", "cross_speed"), ("N15_M01_F10", "cross_load")]:
        print(f"\n================ PADERBORN {tkey.upper()} ({cond}) ================", flush=True)
        blk = data.setdefault(tkey, {})
        if "Shallow CORAL + RBF-SVM" not in blk:
            blk.update(run_shallow_paderborn(recs, sigs, contract, sp_np, en_np, cond))
            save_json_atomic(OUT_PATH, data)
        for sp in main_specs:
            if sp.name in blk:
                continue
            blk[sp.name] = eval_pb_method(sp, recs, sigs, contract, cache, cond, SEEDS_5)
            save_json_atomic(OUT_PATH, data)
        if "Target-Only Supervised Ref." not in blk:
            blk["Target-Only Supervised Ref."] = eval_pb_method(
                V3MethodSpec("Target-Only Supervised Ref.", adaptation="none", fusion_mode="concat", mod_drop=0.0),
                recs, sigs, contract, cache, cond, SEEDS_5, target_only=True,
            )
            save_json_atomic(OUT_PATH, data)

        abl_blk = data.setdefault(f"{tkey}_ablations", {})
        for sp in ablation_specs:
            if sp.name in abl_blk:
                continue
            abl_blk[sp.name] = eval_pb_method(sp, recs, sigs, contract, cache, cond, SEEDS_5)
            save_json_atomic(OUT_PATH, data)

    print(f"\nPaderborn experiments completed. Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
