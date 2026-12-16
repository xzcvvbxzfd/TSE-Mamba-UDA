from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_DATA_ROOT = Path(os.environ.get("TSE_MAMBA_DATA_ROOT", "data"))
SUBZERO_CACHE_DIR = DEFAULT_DATA_ROOT / "cache_subzero_v2"
PADERBORN_DIR = DEFAULT_DATA_ROOT / "paderborn_prepared"
KAIST_CACHE_DIR = DEFAULT_DATA_ROOT / "cache_kaist_2023"

SUBZERO_CLASSES = ["Normal", "BPFO", "BPFI", "Unbalance", "BRB", "ITSC"]
PADERBORN_CLASSES = ["Normal", "Outer", "Inner"]
KAIST_CLASSES = ["Normal", "BPFO", "BPFI", "Misalign", "Unbalance"]

WINDOW_LENGTH_51K = 16384
WINDOW_LENGTH_25K = 8192
SUBZERO_WINDOWS_PER_REC = 93
PB_WINDOWS_PER_REC = 12
KAIST_WINDOWS_PER_REC = 25


@dataclass(frozen=True)
class FoldData:
    source_train_idx: list[int]
    source_val_idx: list[int]
    target_adapt_idx: list[int]
    target_test_idx: list[int]
    src_mean: np.ndarray
    src_std: np.ndarray


def load_subzero_records(cache_dir: Path = SUBZERO_CACHE_DIR) -> list[dict]:
    with (cache_dir / "recordings.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_subzero_signals(cache_dir: Path = SUBZERO_CACHE_DIR) -> np.ndarray:
    return np.load(cache_dir / "signals_float32.npy", mmap_mode="r")


def load_paderborn_records(data_dir: Path = PADERBORN_DIR) -> list[dict]:
    with (data_dir / "record_manifest_evaluation_only.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_paderborn_signals(data_dir: Path = PADERBORN_DIR, n_records: int | None = None) -> np.ndarray:
    sig_path = data_dir / "signals_51200_float32.dat"
    rec_bytes = 2 * 196608 * 4
    if n_records is None:
        n_records = sig_path.stat().st_size // rec_bytes
    return np.memmap(
        sig_path,
        dtype="<f4",
        mode="r",
        shape=(n_records, 2, 196608),
    )


def load_paderborn_contract(data_dir: Path = PADERBORN_DIR) -> dict:
    with (data_dir / "data_contract_before_cache.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_kaist_records(cache_dir: Path = KAIST_CACHE_DIR) -> list[dict]:
    with (cache_dir / "recordings.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_kaist_signals(cache_dir: Path = KAIST_CACHE_DIR) -> np.ndarray:
    return np.load(cache_dir / "signals_float32.npy", mmap_mode="r")


def compute_channel_stats(signals: np.ndarray, record_indices: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    count = 0
    s1 = np.zeros(2, dtype=np.float64)
    s2 = np.zeros(2, dtype=np.float64)
    for ridx in record_indices:
        arr = np.asarray(signals[ridx], dtype=np.float64)
        count += arr.shape[1]
        s1 += arr.sum(axis=1)
        s2 += np.square(arr).sum(axis=1)
    mean = s1 / max(count, 1)
    var = np.maximum(s2 / max(count, 1) - mean * mean, 1e-12)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def get_subzero_fold(
    records: list[dict],
    signals: np.ndarray,
    *,
    source_temp: int,
    target_temp: int,
    fold: int,
    frequency_hz: float | None = None,
    target_frequency_hz: float | None = None,
) -> FoldData:
    """Five-fold recording-group-disjoint split for Subzero v2.

    For fold k:
      target_test_group = k
      source_val_group = (k + 1) % 5
      source_train_groups = remaining 3 groups
      target_adapt_groups = all 4 groups != k (unlabeled)
    """
    val_g = (fold + 1) % 5
    src_train_g = {g for g in range(5) if g not in (fold, val_g)}
    tgt_adapt_g = {g for g in range(5) if g != fold}

    def sel(temp: int, groups: set[int], freq: float | None, exclude_freq: float | None = None) -> list[int]:
        out = []
        for r in records:
            if int(r["temperature_c"]) != temp:
                continue
            if int(r["recording_group"]) not in groups:
                continue
            rf = float(r["frequency_hz"])
            if freq is not None and abs(rf - freq) > 1e-3:
                continue
            if exclude_freq is not None and abs(rf - exclude_freq) <= 1e-3:
                continue
            out.append(int(r["recording_index"]))
        return out

    if target_frequency_hz is not None and frequency_hz is None:
        src_train = sel(source_temp, src_train_g, None, exclude_freq=target_frequency_hz)
        src_val = sel(source_temp, {val_g}, None, exclude_freq=target_frequency_hz)
        tgt_adapt = sel(target_temp, tgt_adapt_g, target_frequency_hz)
        tgt_test = sel(target_temp, {fold}, target_frequency_hz)
    else:
        src_train = sel(source_temp, src_train_g, frequency_hz)
        src_val = sel(source_temp, {val_g}, frequency_hz)
        tgt_adapt = sel(target_temp, tgt_adapt_g, target_frequency_hz if target_frequency_hz is not None else frequency_hz)
        tgt_test = sel(target_temp, {fold}, target_frequency_hz if target_frequency_hz is not None else frequency_hz)

    mean, std = compute_channel_stats(signals, src_train)
    return FoldData(src_train, src_val, tgt_adapt, tgt_test, mean, std)


def get_paderborn_fold(
    records: list[dict],
    signals: np.ndarray,
    contract: dict,
    *,
    target_condition: str,
    fold: int,
    source_condition: str = "N15_M07_F10",
) -> FoldData:
    """Four-fold bearing-disjoint split for Paderborn University."""
    finfo = contract["folds"][fold]
    src_tr_b = set(finfo["source_training_specimens"])
    src_va_b = set(finfo["source_validation_specimens"])
    tgt_ad_b = set(finfo["target_adaptation_specimens"])
    tgt_te_b = set(finfo["target_test_specimens"])

    def sel(cond: str, bearings: set[str]) -> list[int]:
        return [
            int(r["cache_index"])
            for r in records
            if r["condition"] == cond and r["bearing"] in bearings
        ]

    src_train = sel(source_condition, src_tr_b)
    src_val = sel(source_condition, src_va_b)
    tgt_adapt = sel(target_condition, tgt_ad_b)
    tgt_test = sel(target_condition, tgt_te_b)

    mean, std = compute_channel_stats(signals, src_train)
    return FoldData(src_train, src_val, tgt_adapt, tgt_test, mean, std)


class InMemoryWindowDataset(Dataset):
    """In-memory window dataset for one fold; masks target adaptation labels to -1 when expose_labels=False."""

    def __init__(
        self,
        signals: np.ndarray,
        records: list[dict],
        record_indices: list[int],
        *,
        windows_per_record: int,
        window_length: int = WINDOW_LENGTH_51K,
        label_key: str,
        expose_labels: bool,
        meta_key: str | None = None,
        skip_raw_signal: bool = False,
    ) -> None:
        n_rec = len(record_indices)
        n_win = windows_per_record
        data = None if skip_raw_signal else np.empty((n_rec, n_win, 2, window_length), dtype=np.float32)
        labels = np.empty((n_rec, n_win), dtype=np.int64)
        rec_ids = np.empty((n_rec, n_win), dtype=np.int64)
        metas = []
        for i, ridx in enumerate(record_indices):
            if data is not None:
                arr = np.asarray(signals[ridx, :, : n_win * window_length], dtype=np.float32)
                data[i] = arr.reshape(2, n_win, window_length).transpose(1, 0, 2)
            lbl = int(records[ridx][label_key]) if expose_labels else -1
            labels[i] = lbl
            rec_ids[i] = ridx
            if meta_key is not None:
                metas.append(records[ridx][meta_key])
        self.x = (
            torch.empty((0,), dtype=torch.float32)
            if data is None
            else torch.from_numpy(data.reshape(n_rec * n_win, 2, window_length))
        )
        self.y = torch.from_numpy(labels.reshape(n_rec * n_win))
        self.rec_ids = torch.from_numpy(rec_ids.reshape(n_rec * n_win))
        self.record_indices = record_indices
        self.metas = metas

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx], self.rec_ids[idx]
