"""Raw vibration DC-offset audit and 1D DC-only vs. RMS-only classifier verification on Paderborn University and KAIST 2023."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

DATA_ROOT = Path(os.environ.get("TSE_MAMBA_DATA_ROOT", "data"))
PADERBORN_DIR = DATA_ROOT / "paderborn_prepared"
KAIST_CACHE = DATA_ROOT / "cache_kaist_2023"


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_predict_lr(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, n_classes: int, reg: float = 1e-2) -> np.ndarray:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-8)
    X = (x_tr - mu) / sd
    Xt = (x_te - mu) / sd
    n, d = X.shape
    Y = np.eye(n_classes)[y_tr]
    W = np.zeros((d, n_classes), dtype=np.float64)
    b = np.zeros((1, n_classes), dtype=np.float64)
    lr = 0.5
    for _ in range(1500):
        P = softmax(X @ W + b)
        diff = (P - Y) / n
        W -= lr * (X.T @ diff + reg * W)
        b -= lr * diff.sum(axis=0, keepdims=True)
    return softmax(Xt @ W + b)


def fit_predict_gnb(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, n_classes: int) -> np.ndarray:
    logp = np.zeros((len(x_te), n_classes), dtype=np.float64)
    for c in range(n_classes):
        xc = x_tr[y_tr == c]
        m = xc.mean(axis=0)
        v = np.maximum(xc.var(axis=0), 1e-10)
        prior = np.log(len(xc) / len(x_tr))
        logp[:, c] = prior - 0.5 * np.sum(np.log(2 * np.pi * v) + ((x_te - m) ** 2) / v, axis=1)
    return softmax(logp)


def fit_predict_centroid(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, n_classes: int) -> np.ndarray:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-8)
    X = (x_tr - mu) / sd
    Xt = (x_te - mu) / sd
    cents = np.stack([X[y_tr == c].mean(axis=0) for c in range(n_classes)], axis=0)
    d2 = np.sum((Xt[:, None, :] - cents[None, :, :]) ** 2, axis=2)
    return softmax(-d2)


def eval_paderborn() -> dict:
    contract = json.loads((PADERBORN_DIR / "data_contract_before_cache.json").read_text(encoding="utf-8"))
    records = json.loads((PADERBORN_DIR / "record_manifest_evaluation_only.json").read_text(encoding="utf-8"))
    signals = np.memmap(PADERBORN_DIR / "signals_51200_float32.dat", dtype="<f4", mode="r", shape=(len(records), 2, 196608))
    win_len = 16384
    wpr = 12
    rec_by_idx = {int(r["cache_index"]): r for r in records}
    lbl_key = "label_id" if "label_id" in records[0] else ("label_index" if "label_index" in records[0] else "label")

    conds = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10"]
    bearings_order = [
        "K001", "K002", "K003", "K004",
        "KA04", "KA15", "KA16", "KA22",
        "KI04", "KI14", "KI16", "KI18",
    ]
    cls_names = ["Healthy", "Outer", "Inner"]
    per_bearing = {}
    for b in bearings_order:
        per_bearing[b] = {}
        for cond in conds:
            idxs = [int(r["cache_index"]) for r in records if r["bearing"] == b and r["condition"] == cond]
            arr = np.asarray(signals[idxs, 0, : wpr * win_len], dtype=np.float64).reshape(-1, win_len)
            wmeans = arr.mean(axis=1)
            wstds = arr.std(axis=1)
            per_bearing[b][cond] = {
                "vib_dc_mean": float(wmeans.mean()),
                "vib_dc_sd": float(wmeans.std()),
                "vib_rms_mean": float(wstds.mean()),
                "class_name": cls_names[int(rec_by_idx[idxs[0]][lbl_key])],
            }

    tasks = {
        "PB_Speed": ("N15_M07_F10", "N09_M07_F10"),
        "PB_Load": ("N15_M07_F10", "N15_M01_F10"),
    }
    task_results = {}
    for tname, (src_c, tgt_c) in tasks.items():
        task_results[tname] = {}
        for feat_name in ("vib_dc_1d", "vib_cur_dc_2d", "vib_rms_1d"):
            for clf_name, clf_fn in (("LR", fit_predict_lr), ("GNB", fit_predict_gnb), ("Centroid", fit_predict_centroid)):
                all_true, all_pred, all_bearing = [], [], []
                for fold in range(4):
                    finfo = contract["folds"][fold]
                    src_b = set(finfo["source_training_specimens"]) | set(finfo["source_validation_specimens"])
                    tgt_b = set(finfo["target_test_specimens"])
                    tr_idx = [int(r["cache_index"]) for r in records if r["condition"] == src_c and r["bearing"] in src_b]
                    te_idx = [int(r["cache_index"]) for r in records if r["condition"] == tgt_c and r["bearing"] in tgt_b]

                    def extract(idxs):
                        a = np.asarray(signals[idxs, :, : wpr * win_len], dtype=np.float64).reshape(len(idxs), 2, wpr, win_len)
                        a = a.transpose(0, 2, 1, 3)
                        if feat_name == "vib_dc_1d":
                            f = a[:, :, 0, :].mean(axis=-1, keepdims=True)
                        elif feat_name == "vib_cur_dc_2d":
                            f = a.mean(axis=-1)
                        else:
                            f = a[:, :, 0, :].std(axis=-1, keepdims=True)
                        return f.reshape(-1, f.shape[-1])

                    X_tr = extract(tr_idx)
                    y_tr = np.repeat([int(rec_by_idx[i][lbl_key]) for i in tr_idx], wpr)
                    X_te = extract(te_idx)
                    probs_w = clf_fn(X_tr, y_tr, X_te, 3)
                    probs_rec = probs_w.reshape(len(te_idx), wpr, 3).mean(axis=1)
                    preds = probs_rec.argmax(axis=1)
                    trues = np.array([int(rec_by_idx[i][lbl_key]) for i in te_idx])
                    b_ids = [rec_by_idx[i]["bearing"] for i in te_idx]
                    all_true.extend(trues.tolist())
                    all_pred.extend(preds.tolist())
                    all_bearing.extend(b_ids)

                all_true = np.array(all_true)
                all_pred = np.array(all_pred)
                rec_acc = float((all_true == all_pred).mean() * 100.0)
                recalls = [float((all_pred[all_true == c] == c).mean() * 100.0) for c in range(3)]
                bin_acc = float(((all_true > 0) == (all_pred > 0)).mean() * 100.0)
                b_accs = {}
                for b in sorted(set(all_bearing)):
                    m = np.array([x == b for x in all_bearing])
                    b_accs[b] = float((all_true[m] == all_pred[m]).mean() * 100.0)
                eq_b = float(np.mean(list(b_accs.values())))
                task_results[tname][f"{feat_name}_{clf_name}"] = {
                    "equal_bearing_acc": eq_b,
                    "rec_acc": rec_acc,
                    "per_class_recall": recalls,
                    "healthy_vs_fault_acc": bin_acc,
                    "per_bearing_acc": b_accs,
                }
    return {"per_bearing_stats": per_bearing, "tasks": task_results}


def eval_kaist() -> dict:
    records = json.loads((KAIST_CACHE / "recordings.json").read_text(encoding="utf-8"))
    signals = np.load(KAIST_CACHE / "signals_float32.npy", mmap_mode="r")
    win_len = 8192
    wpr = 25
    rec_by_idx = {int(r["recording_index"]): r for r in records}

    class_names = ["Normal", "BPFO", "BPFI", "Misalign", "Unbalance"]
    loads = sorted({r["load"] for r in records})
    per_class = {}
    for load in loads:
        per_class[str(load)] = {}
        for c, cname in enumerate(class_names):
            idxs = [int(r["recording_index"]) for r in records if r["load"] == load and int(r["label_index"]) == c]
            arr = np.asarray(signals[idxs, 0, : wpr * win_len], dtype=np.float64).reshape(-1, win_len)
            wmeans = arr.mean(axis=1)
            wstds = arr.std(axis=1)
            per_class[str(load)][cname] = {
                "vib_dc_mean": float(wmeans.mean()),
                "vib_dc_sd": float(wmeans.std()),
                "vib_rms_mean": float(wstds.mean()),
            }

    load0 = [l for l in loads if "0" in str(l)][0]
    load4 = [l for l in loads if "4" in str(l)][0]
    tasks = {"KAIST_0to4": (load0, load4), "KAIST_4to0": (load4, load0)}
    task_results = {}
    for tname, (src_l, tgt_l) in tasks.items():
        task_results[tname] = {}
        for feat_name in ("vib_dc_1d", "vib_cur_dc_2d", "vib_rms_1d"):
            for clf_name, clf_fn in (("LR", fit_predict_lr), ("GNB", fit_predict_gnb), ("Centroid", fit_predict_centroid)):
                all_true, all_pred, all_unit = [], [], []
                for fold in range(3):
                    tr_idx = [int(r["recording_index"]) for r in records if r["load"] == src_l and r["specimen_fold"] != fold]
                    te_idx = [int(r["recording_index"]) for r in records if r["load"] == tgt_l and r["specimen_fold"] == fold]

                    def extract(idxs):
                        a = np.asarray(signals[idxs, :, : wpr * win_len], dtype=np.float64).reshape(len(idxs), 2, wpr, win_len)
                        a = a.transpose(0, 2, 1, 3)
                        if feat_name == "vib_dc_1d":
                            f = a[:, :, 0, :].mean(axis=-1, keepdims=True)
                        elif feat_name == "vib_cur_dc_2d":
                            f = a.mean(axis=-1)
                        else:
                            f = a[:, :, 0, :].std(axis=-1, keepdims=True)
                        return f.reshape(-1, f.shape[-1])

                    X_tr = extract(tr_idx)
                    y_tr = np.repeat([int(rec_by_idx[i]["label_index"]) for i in tr_idx], wpr)
                    X_te = extract(te_idx)
                    probs_w = clf_fn(X_tr, y_tr, X_te, 5)
                    probs_rec = probs_w.reshape(len(te_idx), wpr, 5).mean(axis=1)
                    preds = probs_rec.argmax(axis=1)
                    trues = np.array([int(rec_by_idx[i]["label_index"]) for i in te_idx])
                    u_ids = [rec_by_idx[i]["specimen_id"] for i in te_idx]
                    all_true.extend(trues.tolist())
                    all_pred.extend(preds.tolist())
                    all_unit.extend(u_ids)

                all_true = np.array(all_true)
                all_pred = np.array(all_pred)
                rec_acc = float((all_true == all_pred).mean() * 100.0)
                u_accs = {}
                for u in sorted(set(all_unit)):
                    m = np.array([x == u for x in all_unit])
                    u_accs[u] = float((all_true[m] == all_pred[m]).mean() * 100.0)
                eq_u = float(np.mean(list(u_accs.values())))
                task_results[tname][f"{feat_name}_{clf_name}"] = {
                    "equal_unit_acc": eq_u,
                    "rec_acc": rec_acc,
                }
    return {"per_class_stats": per_class, "tasks": task_results}


def main():
    pb = eval_paderborn()
    kaist = eval_kaist()
    out = {"paderborn": pb, "kaist": kaist}
    out_path = REPO_ROOT / "results" / "dc_shortcut_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== PADERBORN PER-BEARING VIBRATION DC MEAN (all 3 conditions) ===")
    print(f"{'Bearing':8s} {'Class':8s} {'N15_M07_F10':>18s} {'N09_M07_F10':>18s} {'N15_M01_F10':>18s}")
    for b, d in pb["per_bearing_stats"].items():
        c = d["N15_M07_F10"]["class_name"]
        s1 = f"{d['N15_M07_F10']['vib_dc_mean']:+.4f}±{d['N15_M07_F10']['vib_dc_sd']:.4f}"
        s2 = f"{d['N09_M07_F10']['vib_dc_mean']:+.4f}±{d['N09_M07_F10']['vib_dc_sd']:.4f}"
        s3 = f"{d['N15_M01_F10']['vib_dc_mean']:+.4f}±{d['N15_M01_F10']['vib_dc_sd']:.4f}"
        print(f"{b:8s} {c:8s} {s1:>18s} {s2:>18s} {s3:>18s}")

    print("\n=== PADERBORN DC-ONLY CLASSIFIER (3-class chance = 33.33%) ===")
    for tname, res in pb["tasks"].items():
        print(f"--- {tname} ---")
        for k, v in res.items():
            rec_s = "/".join(f"{r:.1f}" for r in v["per_class_recall"])
            print(f"  {k:22s}: eq_bearing={v['equal_bearing_acc']:6.2f}%  bin_H_vs_F={v['healthy_vs_fault_acc']:6.2f}%  [H/O/I]={rec_s}")

    print("\n=== KAIST PER-CLASS VIBRATION DC MEAN ===")
    for load, d in kaist["per_class_stats"].items():
        print(f"Load {load}:")
        for cname, v in d.items():
            print(f"  {cname:10s}: dc={v['vib_dc_mean']:+.6f} ± {v['vib_dc_sd']:.6f}  rms={v['vib_rms_mean']:.4f}")

    print("\n=== KAIST DC-ONLY CLASSIFIER (5-class chance = 20.00%) ===")
    for tname, res in kaist["tasks"].items():
        print(f"--- {tname} ---")
        for k, v in res.items():
            print(f"  {k:22s}: eq_unit={v['equal_unit_acc']:6.2f}%")


if __name__ == "__main__":
    main()
