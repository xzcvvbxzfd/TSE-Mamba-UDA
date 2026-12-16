from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs (standard cuDNN benchmark mode)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def compute_metrics(labels: np.ndarray, probs: np.ndarray, num_classes: int) -> dict[str, Any]:
    """Compute accuracy, macro precision/recall/F1, NLL, Brier score, 10-bin ECE, and confusion matrix."""
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == labels))
    per_class_recall = []
    per_class_prec = []
    per_class_f1 = []
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[int(t), int(p)] += 1
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = float(tp / max(tp + fp, 1))
        rec = float(tp / max(tp + fn, 1))
        f1 = float(2 * prec * rec / max(prec + rec, 1e-12))
        per_class_prec.append(prec)
        per_class_recall.append(rec)
        per_class_f1.append(f1)

    probs_c = np.clip(probs, 1e-7, 1.0)
    nll = float(-np.mean(np.log(probs_c[np.arange(len(labels)), labels])))
    one_hot = np.eye(num_classes)[labels]
    brier = float(np.mean(np.sum((probs_c - one_hot) ** 2, axis=1)))
    conf = np.max(probs_c, axis=1)
    correct = (preds == labels).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf >= b0) & (conf < b1 if b1 < 1.0 else conf <= b1)
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(correct[mask]) - np.mean(conf[mask])))

    return {
        "accuracy": acc,
        "macro_precision": float(np.mean(per_class_prec)),
        "macro_recall": float(np.mean(per_class_recall)),
        "macro_f1": float(np.mean(per_class_f1)),
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "nll": nll,
        "brier": brier,
        "ece": ece,
        "confusion_matrix": cm.tolist(),
    }


def aggregate_recording_metrics(
    window_labels: np.ndarray,
    window_probs: np.ndarray,
    window_rec_ids: np.ndarray,
    num_classes: int,
    max_windows_per_rec: int | None = None,
) -> tuple[dict[str, Any], dict[int, tuple[int, np.ndarray]]]:
    """Average window softmax probabilities across each recording and evaluate recording-level metrics."""
    unique_recs = sorted(set(int(r) for r in window_rec_ids))
    rec_labels = []
    rec_probs = []
    per_rec_out: dict[int, tuple[int, np.ndarray]] = {}
    for r in unique_recs:
        mask = window_rec_ids == r
        p_r = window_probs[mask]
        if max_windows_per_rec is not None:
            p_r = p_r[:max_windows_per_rec]
        mean_p = p_r.mean(axis=0)
        lbl = int(window_labels[mask][0])
        rec_labels.append(lbl)
        rec_probs.append(mean_p)
        per_rec_out[r] = (lbl, mean_p)
    metrics = compute_metrics(np.asarray(rec_labels), np.asarray(rec_probs), num_classes)
    return metrics, per_rec_out
