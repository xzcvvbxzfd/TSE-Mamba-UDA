"""Controlled Subzero v2 thermal-stress benchmark: cross-temperature transfers, ablations, LOFO, 3x3 matrix, vibration dropout, and branch perturbation."""
from __future__ import annotations

import json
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

from src.metrics import aggregate_recording_metrics, compute_metrics
from src.utils import load_json_or_empty, save_json_atomic, summarize_seeds
from src.engine import (
    V3MethodSpec,
    V3RunConfig,
    build_spec_env_pool_cache,
    build_tse_model_general,
    train_and_eval_fold_v3,
)

DATA_ROOT = Path(os.environ.get("TSE_MAMBA_DATA_ROOT", "data"))
CACHE_DIR = DATA_ROOT / "cache_subzero_v2"
OUT_PATH = REPO_ROOT / "results" / "subzero_results.json"
EMB_DIR = REPO_ROOT / "results" / "embeddings"
CKPT_DIR = REPO_ROOT / "checkpoints"

SEEDS_5 = [2026, 3407, 4219, 7713, 9011]
SEEDS_3 = [2026, 3407, 4219]
FREQS = (15.6, 25.6, 35.6, 45.6)
WPR = 93
WIN_LEN = 16384
FS = 51200.0
COLD_CFG = V3RunConfig(epochs=18, batch_size=256, lr=3.0e-3, warmup_epochs=6, selection_start_epoch=10)

LOCKED_JCAP = dict(w_uda=0.50, w_scoral=0.0, w_aux_scoral=0.0, w_proto=0.20, w_mcc=0.10, w_bal=0.04)


def get_cold_indices(recs, src_t, tgt_t, fold, freq=None, tgt_freq=None):
    val_g = (fold + 1) % 5
    tr_g = {g for g in range(5) if g not in (fold, val_g)}
    ad_g = {g for g in range(5) if g != fold}
    if tgt_freq is not None:
        s_tr = [r["recording_index"] for r in recs if r["temperature_c"] == src_t and r["recording_group"] in tr_g and r["frequency_hz"] != tgt_freq]
        s_va = [r["recording_index"] for r in recs if r["temperature_c"] == src_t and r["recording_group"] == val_g and r["frequency_hz"] != tgt_freq]
        t_ad = [r["recording_index"] for r in recs if r["temperature_c"] == tgt_t and r["recording_group"] in ad_g and r["frequency_hz"] == tgt_freq]
        t_te = [r["recording_index"] for r in recs if r["temperature_c"] == tgt_t and r["recording_group"] == fold and r["frequency_hz"] == tgt_freq]
    else:
        s_tr = [r["recording_index"] for r in recs if r["temperature_c"] == src_t and r["recording_group"] in tr_g and r["frequency_hz"] == freq]
        s_va = [r["recording_index"] for r in recs if r["temperature_c"] == src_t and r["recording_group"] == val_g and r["frequency_hz"] == freq]
        t_ad = [r["recording_index"] for r in recs if r["temperature_c"] == tgt_t and r["recording_group"] in ad_g and r["frequency_hz"] == freq]
        t_te = [r["recording_index"] for r in recs if r["temperature_c"] == tgt_t and r["recording_group"] == fold and r["frequency_hz"] == freq]
    return s_tr, s_va, t_ad, t_te


def coral_align(xs: np.ndarray, xt: np.ndarray, reg: float = 0.1) -> np.ndarray:
    ms, mt = xs.mean(0, keepdims=True), xt.mean(0, keepdims=True)
    cs = np.cov(xs - ms, rowvar=False) + reg * np.eye(xs.shape[1])
    ct = np.cov(xt - mt, rowvar=False) + reg * np.eye(xt.shape[1])
    es, vs = np.linalg.eigh(cs); es = np.maximum(es, 1e-6)
    et, vt = np.linalg.eigh(ct); et = np.maximum(et, 1e-6)
    return (xs - ms) @ ((vs / np.sqrt(es)) @ vs.T) @ ((vt * np.sqrt(et)) @ vt.T) + mt


def run_shallow_cold(recs, sp_np, en_np, tgt_t: int) -> dict[str, Any]:
    n_rec, wpr = sp_np.shape[0], sp_np.shape[1]
    sp_p = sp_np.reshape(n_rec, wpr, 2, 32, 8).mean(-1).reshape(n_rec, wpr, -1)
    en_p = en_np.reshape(n_rec, wpr, 2, 6, 24, 8).mean(-1).reshape(n_rec, wpr, -1)
    feats = np.concatenate([sp_p, en_p], axis=-1).astype(np.float64)
    out = {}
    for mname in ("Shallow LR", "Shallow RBF-SVM", "Shallow CORAL + RBF-SVM"):
        rec_y, rec_p = [], []
        strata: dict[str, list[int]] = {}
        for freq in FREQS:
            for fold in range(5):
                s_tr, _, t_ad, t_te = get_cold_indices(recs, -10, tgt_t, fold, freq=freq)
                x_tr = feats[s_tr].reshape(-1, 352)
                y_tr = np.repeat([recs[r]["label_index"] for r in s_tr], wpr)
                x_ad = feats[t_ad].reshape(-1, 352)
                x_te = feats[t_te].reshape(-1, 352)

                sc = StandardScaler().fit(x_tr)
                x_tr_s, x_te_s = sc.transform(x_tr), sc.transform(x_te)
                if mname == "Shallow CORAL + RBF-SVM":
                    x_tr_s = coral_align(x_tr_s, sc.transform(x_ad), reg=0.1)
                if mname == "Shallow LR":
                    clf = LogisticRegression(C=1.0, max_iter=500).fit(x_tr_s, y_tr)
                else:
                    clf = SVC(C=3.0, kernel="rbf", probability=True, random_state=2026).fit(x_tr_s[::2], y_tr[::2])
                p_te = clf.predict_proba(x_te_s).reshape(len(t_te), wpr, 6).mean(axis=1)
                skey = f"{freq:.1f}Hz_G{fold}"
                for i, ridx in enumerate(t_te):
                    lbl = int(recs[ridx]["label_index"])
                    rec_y.append(lbl); rec_p.append(p_te[i])
                    strata.setdefault(skey, []).append(int(np.argmax(p_te[i]) == lbl))
        rm = compute_metrics(np.asarray(rec_y), np.asarray(rec_p), 6)
        per_stratum = {k: float(np.mean(v)) for k, v in sorted(strata.items())}
        out[mname] = {
            "record_accuracy": {"mean": rm["accuracy"], "sd": 0.0, "values": [rm["accuracy"]]},
            "record_macro_f1": {"mean": rm["macro_f1"], "sd": 0.0, "values": [rm["macro_f1"]]},
            "record_brier": {"mean": rm["brier"], "sd": 0.0, "values": [rm["brier"]]},
            "record_ece": {"mean": rm["ece"], "sd": 0.0, "values": [rm["ece"]]},
            "per_class_recall_mean": rm["per_class_recall"],
            "per_stratum_by_seed": {"2026": per_stratum},
        }
        print(f"  [Subzero -10->{tgt_t}C] {mname:28s} | rec={rm['accuracy']*100:6.2f}% f1={rm['macro_f1']*100:6.2f}% brier={rm['brier']:.3f} | cls={[round(x*100,1) for x in rm['per_class_recall']]}", flush=True)
    return out


def eval_cold_method(
    spec: V3MethodSpec,
    recs,
    sigs,
    cache,
    *,
    src_t: int = -10,
    tgt_t: int = -30,
    seeds: list[int] = SEEDS_5,
    lofo: bool = False,
    compute_agg_curve: bool = False,
    save_ckpts_tag: str | None = None,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    seed_runs = []
    per_stratum_by_seed: dict[str, dict[str, float]] = {}

    for seed in seeds:
        rec_y, rec_p = [], []
        win_y_all, win_p_all, win_r_all = [], [], []
        by_freq_y: dict[str, list[int]] = {}
        by_freq_p: dict[str, list[np.ndarray]] = {}
        by_grp_y: dict[str, list[int]] = {}
        by_grp_p: dict[str, list[np.ndarray]] = {}
        strata: dict[str, list[int]] = {}
        tr_sec = 0.0
        n_params = 0

        for freq in FREQS:
            fkey = f"{freq:.1f}Hz"
            by_freq_y[fkey], by_freq_p[fkey] = [], []
            for fold in range(5):
                gkey = f"G{fold}"
                skey = f"{fkey}_{gkey}"
                by_grp_y.setdefault(gkey, []); by_grp_p.setdefault(gkey, [])
                if lofo:
                    s_tr, s_va, t_ad, t_te = get_cold_indices(recs, src_t, tgt_t, fold, tgt_freq=freq)
                else:
                    s_tr, s_va, t_ad, t_te = get_cold_indices(recs, src_t, tgt_t, fold, freq=freq)

                ckpt_p = None
                if save_ckpts_tag is not None:
                    ckpt_p = CKPT_DIR / f"{save_ckpts_tag}_s{seed}_f{freq:.1f}_g{fold}.pt"

                out = train_and_eval_fold_v3(
                    spec, COLD_CFG, 6, seed, s_tr, s_va, t_ad, t_te, sigs, recs,
                    label_key="label_index", windows_per_record=WPR, window_length=WIN_LEN, sample_rate=FS,
                    precomputed_cache=cache, save_ckpt_path=ckpt_p,
                )
                tr_sec += out["train_seconds"]
                n_params = out["n_params"]
                for ridx in sorted(out["per_record_probs"].keys()):
                    lbl, prob = out["per_record_probs"][ridx]
                    rec_y.append(lbl); rec_p.append(prob)
                    by_freq_y[fkey].append(lbl); by_freq_p[fkey].append(prob)
                    by_grp_y[gkey].append(lbl); by_grp_p[gkey].append(prob)
                    strata.setdefault(skey, []).append(int(np.argmax(prob) == lbl))
                win_y_all.append(out["window_labels"])
                win_p_all.append(out["window_probs"])
                win_r_all.append(out["window_rec_ids"])

        ry_arr, rp_arr = np.asarray(rec_y, dtype=np.int64), np.asarray(rec_p, dtype=np.float64)
        wy_arr, wp_arr, wr_arr = np.concatenate(win_y_all), np.concatenate(win_p_all), np.concatenate(win_r_all)
        rm = compute_metrics(ry_arr, rp_arr, 6)
        wm = compute_metrics(wy_arr, wp_arr, 6)
        per_stratum_by_seed[str(seed)] = {k: float(np.mean(v)) for k, v in sorted(strata.items())}
        entry: dict[str, Any] = {
            "seed": seed, "n_params": n_params, "train_seconds": tr_sec,
            "record_metrics": rm, "window_metrics": wm,
            "rec_y": ry_arr.tolist(), "rec_pred": np.argmax(rp_arr, axis=1).tolist(),
            "by_frequency": {fk: float(np.mean(np.argmax(np.asarray(by_freq_p[fk]), axis=1) == np.asarray(by_freq_y[fk]))) for fk in by_freq_y},
            "by_group": {gk: float(np.mean(np.argmax(np.asarray(by_grp_p[gk]), axis=1) == np.asarray(by_grp_y[gk]))) for gk in by_grp_y},
        }
        if compute_agg_curve:
            entry["agg_curve"] = {
                str(nw): aggregate_recording_metrics(wy_arr, wp_arr, wr_arr, 6, max_windows_per_rec=nw)[0]["accuracy"]
                for nw in [1, 3, 10, 31, 93]
            }
        seed_runs.append(entry)

    summ = summarize_seeds(seed_runs, 6)
    summ["per_stratum_by_seed"] = per_stratum_by_seed
    tag = f"LOFO {src_t}->{tgt_t}C" if lofo else f"{src_t}->{tgt_t}C"
    print(
        f"  [Subzero {tag:13s}] {spec.name:28s} | "
        f"rec={summ['record_accuracy']['mean']*100:6.2f}±{summ['record_accuracy']['sd']*100:4.2f}% "
        f"f1={summ['record_macro_f1']['mean']*100:6.2f}% | win={summ['window_accuracy']['mean']*100:6.2f}% | "
        f"cls={[round(x*100,1) for x in summ['per_class_recall_mean']]} | {time.perf_counter()-t_all:.1f}s",
        flush=True,
    )
    return summ


@torch.no_grad()
def run_stress_and_faithfulness(recs, sigs, device="cuda") -> tuple[dict[str, Any], dict[str, Any]]:
    """5-seed zero-retraining vibration-degradation stress test + faithfulness perturbation attribution using saved checkpoints."""
    dev = torch.device(device)
    conditions = [
        ("clean", None),
        ("+10dB", 10.0),
        ("+5dB", 5.0),
        ("0dB", 0.0),
        ("-5dB", -5.0),
        ("-10dB", -10.0),
        ("dropout_noise", "noise"),
        ("dropout_zero", "zero"),
    ]
    model_specs = [
        ("Vibration-only", "stress_vib", V3MethodSpec("Vibration-only", adaptation="cap_jmmd", input_mode="vibration", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP)),
        ("Current-only", "stress_cur", V3MethodSpec("Current-only", adaptation="cap_jmmd", input_mode="current", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP)),
        ("TSE-Mamba-UDA (Ours)", "stress_ours", V3MethodSpec("Ours", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP)),
        ("TSE-Mamba-UDA + ModDrop", "stress_md", V3MethodSpec("Ours+MD", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.10, **LOCKED_JCAP)),
    ]

    stress_res: dict[str, Any] = {}
    faith_res: dict[str, Any] = {}

    for mlabel, tag, spec in model_specs:
        stress_res[mlabel] = {}
        cond_seed_accs = {c[0]: [] for c in conditions}
        cond_seed_cls = {c[0]: [] for c in conditions}
        cond_strata = {c[0]: {} for c in conditions}

        # Faithfulness attribution only for Ours
        faith_modes = ["clean", "zero_vib", "zero_cur", "zero_T", "zero_S", "zero_E"]
        faith_cls_acc = {fm: [] for fm in faith_modes}

        for seed in SEEDS_5:
            rng = np.random.default_rng(seed + 9999)
            cond_ry = {c[0]: [] for c in conditions}
            cond_rp = {c[0]: [] for c in conditions}
            cond_st = {c[0]: {} for c in conditions}
            f_ry = {fm: [] for fm in faith_modes}
            f_rp = {fm: [] for fm in faith_modes}

            for freq in FREQS:
                for fold in range(5):
                    ckpt_p = CKPT_DIR / f"{tag}_s{seed}_f{freq:.1f}_g{fold}.pt"
                    model = build_tse_model_general(spec, 6, sample_rate=FS, window_length=WIN_LEN).to(dev)
                    model.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True))
                    model.eval()

                    _, _, _, t_te = get_cold_indices(recs, -10, -30, fold, freq=freq)
                    raw = np.array(sigs[t_te, :, : WPR * WIN_LEN], dtype=np.float32, copy=True)  # (6, 2, L)
                    m = len(t_te)
                    xw_clean = raw.reshape(m, 2, WPR, WIN_LEN).transpose(0, 2, 1, 3).reshape(-1, 2, WIN_LEN)  # (6*93, 2, 16384)
                    lbls = [int(recs[r]["label_index"]) for r in t_te]
                    skey = f"{freq:.1f}Hz_G{fold}"

                    for cname, cparam in conditions:
                        xw = xw_clean.copy()
                        if isinstance(cparam, float):
                            # Add AWGN to CH1 vibration at target SNR dB per window
                            sig_p = np.mean((xw[:, 0] - xw[:, 0].mean(axis=-1, keepdims=True)) ** 2, axis=-1, keepdims=True)
                            n_std = np.sqrt(sig_p / (10.0 ** (cparam / 10.0)))
                            xw[:, 0] = xw[:, 0] + rng.normal(0.0, 1.0, size=xw[:, 0].shape).astype(np.float32) * n_std
                        elif cparam == "noise":
                            xw[:, 0] = rng.normal(0.0, 1e-3, size=xw[:, 0].shape).astype(np.float32)
                        elif cparam == "zero":
                            xw[:, 0] = rng.normal(0.0, 1e-8, size=xw[:, 0].shape).astype(np.float32)

                        probs_all = []
                        for b0 in range(0, xw.shape[0], 256):
                            xb = torch.from_numpy(xw[b0:b0+256]).to(dev)
                            with torch.amp.autocast("cuda", enabled=True):
                                lg = model(xb, return_details=False)
                            probs_all.append(F.softmax(lg.float(), dim=-1).cpu().numpy())
                        pw = np.concatenate(probs_all, axis=0).reshape(m, WPR, 6).mean(axis=1)
                        for i in range(m):
                            cond_ry[cname].append(lbls[i]); cond_rp[cname].append(pw[i])
                            cond_st[cname].setdefault(skey, []).append(int(np.argmax(pw[i]) == lbls[i]))

                    # Faithfulness perturbation test on clean -30C windows (Ours only)
                    if mlabel == "TSE-Mamba-UDA (Ours)":
                        xb_all = torch.from_numpy(xw_clean).to(dev)
                        # Helper forward with selective modality or branch zeroing
                        for fm in faith_modes:
                            probs_f = []
                            for b0 in range(0, xb_all.shape[0], 256):
                                xb = xb_all[b0:b0+256]
                                with torch.amp.autocast("cuda", enabled=True):
                                    x_std = torch.clamp((xb.float() - xb.float().mean(-1, keepdim=True)) / xb.float().std(-1, keepdim=True).clamp(min=1e-5), -10.0, 10.0)
                                    v_out = model.vib_encoder(x_std[:, 0])
                                    c_out = model.cur_encoder(x_std[:, 1])
                                    if fm in ("zero_T", "zero_S", "zero_E"):
                                        # Re-fuse single-modality branches with the target branch zeroed out
                                        b_idx = {"zero_T": 0, "zero_S": 1, "zero_E": 2}[fm]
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
                                        if fm == "zero_vib":
                                            hv = torch.zeros_like(hv)
                                        elif fm == "zero_cur":
                                            hc = torch.zeros_like(hc)
                                    fused = model.concat_fuse(torch.cat([hv, hc], dim=-1))
                                    feat = model.embed_norm(fused)
                                    z_n = F.normalize(feat, dim=-1)
                                    w_n = F.normalize(model.classifier_weight, dim=-1)
                                    lg = model.cosine_scale * F.linear(z_n, w_n)
                                probs_f.append(F.softmax(lg.float(), dim=-1).cpu().numpy())
                            pw = np.concatenate(probs_f, axis=0).reshape(m, WPR, 6).mean(axis=1)
                            for i in range(m):
                                f_ry[fm].append(lbls[i]); f_rp[fm].append(pw[i])
                    del model

            for cname, _ in conditions:
                rm = compute_metrics(np.asarray(cond_ry[cname]), np.asarray(cond_rp[cname]), 6)
                cond_seed_accs[cname].append(rm["accuracy"])
                cond_seed_cls[cname].append(rm["per_class_recall"])
                cond_strata[cname][str(seed)] = {k: float(np.mean(v)) for k, v in sorted(cond_st[cname].items())}

            if mlabel == "TSE-Mamba-UDA (Ours)":
                for fm in faith_modes:
                    rm = compute_metrics(np.asarray(f_ry[fm]), np.asarray(f_rp[fm]), 6)
                    faith_cls_acc[fm].append({"overall": rm["accuracy"], "per_class": rm["per_class_recall"]})

        for cname, _ in conditions:
            a = np.asarray(cond_seed_accs[cname])
            cm = np.mean(cond_seed_cls[cname], axis=0).tolist()
            stress_res[mlabel][cname] = {
                "mean": float(a.mean()), "sd": float(a.std(ddof=1)),
                "per_class_mean": cm,
                "per_stratum_by_seed": cond_strata[cname],
            }
            print(f"  [Stress] {mlabel:28s} | {cname:14s} | acc={a.mean()*100:5.2f}±{a.std(ddof=1)*100:4.2f}% | cls={[round(x*100,1) for x in cm]}", flush=True)

        if mlabel == "TSE-Mamba-UDA (Ours)":
            for fm in faith_modes:
                ov = np.asarray([x["overall"] for x in faith_cls_acc[fm]])
                pc = np.mean([x["per_class"] for x in faith_cls_acc[fm]], axis=0).tolist()
                faith_res[fm] = {"overall_mean": float(ov.mean()), "overall_sd": float(ov.std(ddof=1)), "per_class_mean": pc}
                print(f"  [Faithfulness] {fm:10s} | acc={ov.mean()*100:5.2f}% | cls={[round(x*100,1) for x in pc]}", flush=True)

    return stress_res, faith_res


def collect_tsne_embeddings(recs, sigs, cache) -> dict[str, Any]:
    """Collect 5-fold 64-D embeddings + Fold 0 (45.6 Hz, -30 C) for 6 representative methods."""
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    rep_specs = [
        ("Source_only", V3MethodSpec("Source-only", adaptation="none", fusion_mode="concat", mod_drop=0.0)),
        ("CAT_Fair", V3MethodSpec("CAT (fair)", adaptation="cat_fair", fusion_mode="concat", mod_drop=0.0)),
        ("DANN", V3MethodSpec("DANN", adaptation="dann", fusion_mode="concat", mod_drop=0.0, w_uda=0.40)),
        ("Deep_CORAL", V3MethodSpec("Deep CORAL", adaptation="coral", fusion_mode="concat", mod_drop=0.0, w_uda=0.50)),
        ("JAN_JMMD", V3MethodSpec("JAN / JMMD", adaptation="jmmd", fusion_mode="concat", mod_drop=0.0, w_uda=0.50)),
        ("TSE_Mamba_UDA", V3MethodSpec("TSE-Mamba-UDA", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP)),
    ]
    res = {}
    for key, sp in rep_specs:
        sils, fishers = [], []
        for fold in range(5):
            s_tr, s_va, t_ad, t_te = get_cold_indices(recs, -10, -30, fold, freq=45.6)
            out = train_and_eval_fold_v3(
                sp, COLD_CFG, 6, 2026, s_tr, s_va, t_ad, t_te, sigs, recs,
                label_key="label_index", windows_per_record=WPR, window_length=WIN_LEN, sample_rate=FS,
                precomputed_cache=cache, collect_diagnostics=True,
            )
            feats = out["diagnostics"]["features"]
            ys = out["window_labels"]
            sils.append(float(silhouette_score(feats, ys, metric="cosine")))
            # 64-D Fisher discriminant ratio: tr(S_B) / tr(S_W)
            mu = feats.mean(axis=0, keepdims=True)
            sb, sw = 0.0, 0.0
            for c in range(6):
                fc = feats[ys == c]
                mc = fc.mean(axis=0, keepdims=True)
                sb += len(fc) * float(np.sum((mc - mu) ** 2))
                sw += float(np.sum((fc - mc) ** 2))
            fishers.append(sb / max(sw, 1e-8))
            if fold == 0:
                np.savez_compressed(EMB_DIR / f"emb_{key}_f45p6_g0.npz", features=feats, labels=ys)
        res[key] = {"silhouette_5fold": float(np.mean(sils)), "fisher_5fold": float(np.mean(fishers))}
        print(f"  [Emb] {key:15s} | Sil={res[key]['silhouette_5fold']:.3f} | Fisher={res[key]['fisher_5fold']:.1f}", flush=True)
    return res


def main():
    with (CACHE_DIR / "recordings.json").open(encoding="utf-8") as f:
        recs = json.load(f)
    sigs = np.load(CACHE_DIR / "signals_float32.npy", mmap_mode="r")
    print("Precomputing Subzero v2 GPU cache...", flush=True)
    cache = build_spec_env_pool_cache(sigs, windows_per_record=WPR, window_length=WIN_LEN, sample_rate=FS)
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

    # 1. -10 -> -30 C (5 seeds, ALL 16 methods + Joint-Supervised Ref., save checkpoints for Ours!)
    print("\n================ SUBZERO V2: -10 -> -30 C (5 SEEDS) ================", flush=True)
    m30 = data.setdefault("m10_to_m30", {})
    if "Shallow CORAL + RBF-SVM" not in m30:
        m30.update(run_shallow_cold(recs, sp_np, en_np, tgt_t=-30))
        save_json_atomic(OUT_PATH, data)
    for sp in main_specs:
        if sp.name in m30:
            continue
        ck_tag = "stress_ours" if sp.name == "TSE-Mamba-UDA (Ours)" else None
        agg = sp.name in ("TSE-Mamba (Source-only)", "DANN", "Deep CORAL", "DSAN / LMMD", "JAN / JMMD", "TSE-Mamba-UDA (Ours)")
        m30[sp.name] = eval_cold_method(sp, recs, sigs, cache, src_t=-10, tgt_t=-30, seeds=SEEDS_5, compute_agg_curve=agg, save_ckpts_tag=ck_tag)
        save_json_atomic(OUT_PATH, data)

    # 2. -10 -> -20 C (3 seeds, ALL 16 methods — ZERO '—' dashes in Table 4!)
    print("\n================ SUBZERO V2: -10 -> -20 C (3 SEEDS, COMPLETE) ================", flush=True)
    m20 = data.setdefault("m10_to_m20", {})
    if "Shallow CORAL + RBF-SVM" not in m20:
        m20.update(run_shallow_cold(recs, sp_np, en_np, tgt_t=-20))
        save_json_atomic(OUT_PATH, data)
    for sp in main_specs:
        if sp.name in m20:
            continue
        m20[sp.name] = eval_cold_method(sp, recs, sigs, cache, src_t=-10, tgt_t=-20, seeds=SEEDS_3)
        save_json_atomic(OUT_PATH, data)

    # 3. Complete Ablations on -10 -> -30 C (5 seeds for core cross-benchmark ablations & stress ckpts; 3 seeds for auxiliary single-branch/sub-loss ablations)
    print("\n================ SUBZERO V2: ABLATIONS (-10 -> -30 C) ================", flush=True)
    abls = data.setdefault("ablations_m30", {})
    abl_specs = [
        ("Abl: Global z-score", V3MethodSpec("Abl: Global z-score", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, norm_mode="global_zscore", **LOCKED_JCAP), None, SEEDS_5),
        ("Abl: Demean + src std", V3MethodSpec("Abl: Demean + src std", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, norm_mode="window_demean_src_std", **LOCKED_JCAP), None, SEEDS_3),
        ("Abl: Vibration only", V3MethodSpec("Abl: Vibration only", adaptation="cap_jmmd", input_mode="vibration", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP), "stress_vib", SEEDS_5),
        ("Abl: Current only", V3MethodSpec("Abl: Current only", adaptation="cap_jmmd", input_mode="current", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP), "stress_cur", SEEDS_5),
        ("Abl: Temporal only (T)", V3MethodSpec("Abl: Temporal only (T)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_spectral=False, use_envelope=False, **LOCKED_JCAP), None, SEEDS_3),
        ("Abl: Spectral only (S)", V3MethodSpec("Abl: Spectral only (S)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_temporal=False, use_envelope=False, **LOCKED_JCAP), None, SEEDS_3),
        ("Abl: Envelope only (E)", V3MethodSpec("Abl: Envelope only (E)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_temporal=False, use_spectral=False, **LOCKED_JCAP), None, SEEDS_3),
        ("Abl: T+S (w/o E)", V3MethodSpec("Abl: T+S (w/o E)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_envelope=False, **LOCKED_JCAP), None, SEEDS_5),
        ("Abl: S+E (w/o T)", V3MethodSpec("Abl: S+E (w/o T)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_temporal=False, **LOCKED_JCAP), None, SEEDS_5),
        ("Abl: T+E (w/o S)", V3MethodSpec("Abl: T+E (w/o S)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_spectral=False, **LOCKED_JCAP), None, SEEDS_5),
        ("Abl: Cross-modal gate", V3MethodSpec("Abl: Cross-modal gate", adaptation="cap_jmmd", fusion_mode="reliability_gate", mod_drop=0.0, **LOCKED_JCAP), None, SEEDS_5),
        ("Abl: + ModDrop (0.10)", V3MethodSpec("Abl: + ModDrop (0.10)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.10, **LOCKED_JCAP), "stress_md", SEEDS_5),
        ("Abl: Linear head", V3MethodSpec("Abl: Linear head", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_cosine_head=False, **LOCKED_JCAP), None, SEEDS_5),
        ("Abl: EMA proto only", V3MethodSpec("Abl: EMA proto only", adaptation="cap_only", fusion_mode="concat", mod_drop=0.0, w_proto=0.20), None, SEEDS_3),
        ("Abl: JMMD + EMA (w/o MCC)", V3MethodSpec("Abl: JMMD + EMA (w/o MCC)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, w_uda=0.50, w_scoral=0.0, w_aux_scoral=0.0, w_proto=0.20, w_mcc=0.0, w_bal=0.0), None, SEEDS_3),
        ("Abl: 1D ResNet", V3MethodSpec("Abl: 1D ResNet", adaptation="cap_jmmd", backbone="resnet", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP), None, SEEDS_5),
        ("Abl: BiGRU", V3MethodSpec("Abl: BiGRU", adaptation="cap_jmmd", backbone="gru", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP), None, SEEDS_5),
        ("Abl: Transformer", V3MethodSpec("Abl: Transformer", adaptation="cap_jmmd", backbone="transformer", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP), None, SEEDS_5),
    ]
    for name, sp, ck, s_list in abl_specs:
        if name in abls:
            continue
        abls[name] = eval_cold_method(sp, recs, sigs, cache, src_t=-10, tgt_t=-30, seeds=s_list, save_ckpts_tag=ck)
        save_json_atomic(OUT_PATH, data)

    # 4. 3x3 Temperature Matrix (remaining 4 directions, 3 seeds)
    print("\n================ SUBZERO V2: 3x3 TEMPERATURE MATRIX (3 SEEDS) ================", flush=True)
    mat = data.setdefault("temp_matrix", {})
    mat_specs = [
        V3MethodSpec("Source-only", adaptation="none", fusion_mode="concat", mod_drop=0.0),
        V3MethodSpec("Deep CORAL", adaptation="coral", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("JAN / JMMD", adaptation="jmmd", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("TSE-Mamba-UDA (Ours)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
    ]
    for st, tt in [(-20, -10), (-20, -30), (-30, -10), (-30, -20)]:
        dkey = f"{st}_to_{tt}"
        dblk = mat.setdefault(dkey, {})
        for sp in mat_specs:
            if sp.name in dblk:
                continue
            dblk[sp.name] = eval_cold_method(sp, recs, sigs, cache, src_t=st, tgt_t=tt, seeds=SEEDS_3)
            save_json_atomic(OUT_PATH, data)

    # 5. LOFO Simultaneous Cross-Frequency + Cross-Temperature (-10 -> -30 C, 3 seeds)
    print("\n================ SUBZERO V2: LOFO CROSS-FREQUENCY (3 SEEDS) ================", flush=True)
    lofo = data.setdefault("lofo_m30", {})
    lofo_specs = [
        V3MethodSpec("Source-only", adaptation="none", fusion_mode="concat", mod_drop=0.0),
        V3MethodSpec("Deep CORAL", adaptation="coral", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("JAN / JMMD", adaptation="jmmd", fusion_mode="concat", mod_drop=0.0, w_uda=0.50),
        V3MethodSpec("Abl: Vibration only", adaptation="cap_jmmd", input_mode="vibration", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
        V3MethodSpec("Abl: T+S (w/o E)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_envelope=False, **LOCKED_JCAP),
        V3MethodSpec("Abl: S+E (w/o T)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, use_temporal=False, **LOCKED_JCAP),
        V3MethodSpec("Abl: Cross-modal gate", adaptation="cap_jmmd", fusion_mode="reliability_gate", mod_drop=0.0, **LOCKED_JCAP),
        V3MethodSpec("TSE-Mamba-UDA (Ours)", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0, **LOCKED_JCAP),
    ]
    for sp in lofo_specs:
        if sp.name in lofo:
            continue
        lofo[sp.name] = eval_cold_method(sp, recs, sigs, cache, src_t=-10, tgt_t=-30, seeds=SEEDS_3, lofo=True)
        save_json_atomic(OUT_PATH, data)

    # 6. Stress Test & Faithfulness Attribution (5 seeds from saved checkpoints)
    if "vib_stress_5seed" not in data or "faithfulness_5seed" not in data:
        print("\n================ SUBZERO V2: 5-SEED STRESS TEST & FAITHFULNESS ================", flush=True)
        stress_res, faith_res = run_stress_and_faithfulness(recs, sigs)
        data["vib_stress_5seed"] = stress_res
        data["faithfulness_5seed"] = faith_res
        save_json_atomic(OUT_PATH, data)

    # 7. Embeddings for t-SNE & Silhouette/Fisher
    if "embedding_metrics" not in data:
        print("\n================ SUBZERO V2: EMBEDDING METRICS & t-SNE ================", flush=True)
        data["embedding_metrics"] = collect_tsne_embeddings(recs, sigs, cache)
        save_json_atomic(OUT_PATH, data)

    print(f"\nALL SUBZERO V2 EXPERIMENTS COMPLETED! Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
