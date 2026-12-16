from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_json_or_empty(path: Path) -> dict:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def summarize_seeds(seed_runs: list[dict[str, Any]], num_classes: int) -> dict[str, Any]:
    """Aggregate recording-level and window-level metrics across random seeds."""
    rec_accs = [r["record_metrics"]["accuracy"] for r in seed_runs]
    rec_f1s = [r["record_metrics"]["macro_f1"] for r in seed_runs]
    rec_precs = [r["record_metrics"]["macro_precision"] for r in seed_runs]
    rec_recs = [r["record_metrics"]["macro_recall"] for r in seed_runs]
    rec_nlls = [r["record_metrics"]["nll"] for r in seed_runs]
    rec_briers = [r["record_metrics"]["brier"] for r in seed_runs]
    rec_eces = [r["record_metrics"]["ece"] for r in seed_runs]
    win_accs = [r["window_metrics"]["accuracy"] for r in seed_runs]
    win_f1s = [r["window_metrics"]["macro_f1"] for r in seed_runs]
    per_cls_rec = np.mean([r["record_metrics"]["per_class_recall"] for r in seed_runs], axis=0).tolist()
    per_cls_sd = (
        np.std([r["record_metrics"]["per_class_recall"] for r in seed_runs], axis=0, ddof=1).tolist()
        if len(seed_runs) > 1
        else [0.0] * num_classes
    )
    avg_cm = np.mean([r["record_metrics"]["confusion_matrix"] for r in seed_runs], axis=0).tolist()

    def ms(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "values": a.tolist()}

    out = {
        "n_seeds": len(seed_runs),
        "n_params": seed_runs[0]["n_params"],
        "record_accuracy": ms(rec_accs),
        "record_macro_f1": ms(rec_f1s),
        "record_macro_precision": ms(rec_precs),
        "record_macro_recall": ms(rec_recs),
        "record_nll": ms(rec_nlls),
        "record_brier": ms(rec_briers),
        "record_ece": ms(rec_eces),
        "window_accuracy": ms(win_accs),
        "window_macro_f1": ms(win_f1s),
        "per_class_recall_mean": per_cls_rec,
        "per_class_recall_sd": per_cls_sd,
        "avg_confusion_matrix": avg_cm,
        "mean_train_seconds_per_seed": float(np.mean([r["train_seconds"] for r in seed_runs])),
    }
    if "equal_bearing_acc" in seed_runs[0]:
        out["equal_bearing_accuracy"] = ms([r["equal_bearing_acc"] for r in seed_runs])
        bearings = sorted(seed_runs[0]["per_bearing_acc"].keys())
        out["per_bearing_mean"] = {
            b: float(np.mean([r["per_bearing_acc"][b] for r in seed_runs])) for b in bearings
        }
        out["per_bearing_sd"] = {
            b: float(np.std([r["per_bearing_acc"][b] for r in seed_runs], ddof=1)) if len(seed_runs) > 1 else 0.0
            for b in bearings
        }
    if "agg_curve" in seed_runs[0]:
        out["agg_curve"] = {
            k: ms([r["agg_curve"][k] for r in seed_runs]) for k in seed_runs[0]["agg_curve"]
        }
    if "by_frequency" in seed_runs[0]:
        out["by_frequency"] = {
            fk: ms([r["by_frequency"][fk] for r in seed_runs]) for fk in seed_runs[0]["by_frequency"]
        }
    if "by_group" in seed_runs[0]:
        out["by_group"] = {
            gk: ms([r["by_group"][gk] for r in seed_runs]) for gk in seed_runs[0]["by_group"]
        }
    out["paired_rec_y"] = [int(v) for r in seed_runs for v in r["rec_y"]]
    out["paired_rec_pred"] = [int(v) for r in seed_runs for v in r["rec_pred"]]
    return out
