"""Prepare the Paderborn University bearing cache (51.2 kHz, 0.32 s windows, 4-fold bearing-disjoint splits).

Download the 12 real run-to-failure bearings from the Paderborn University KAt data center
and unpack the raw .mat files under data/raw_paderborn/ (or set TSE_MAMBA_DATA_ROOT)."""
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
from scipy.signal import resample_poly

DATA_ROOT = Path(os.environ.get("TSE_MAMBA_DATA_ROOT", "data"))
RAW_DIR = DATA_ROOT / "raw_paderborn"
OUT_DIR = DATA_ROOT / "paderborn_prepared"

FS_RAW = 64000
FS_OUT = 51200  # Exact 4/5 rational polyphase resampling from 64 kHz
WIN_LEN = 16384  # 0.32 s
WINS_PER_REC = 12
REC_SAMPLES = WIN_LEN * WINS_PER_REC  # 196,608 samples (3.84 s)

CONDITIONS = ("N15_M07_F10", "N09_M07_F10", "N15_M01_F10")
CLASSES = ("Normal", "Outer", "Inner")

# Four bearing-disjoint folds (one bearing per class in each fold)
FOLD_GROUPS: list[list[str]] = [
    ["K001", "KA04", "KI04"],
    ["K002", "KA15", "KI14"],
    ["K003", "KA16", "KI16"],
    ["K004", "KA22", "KI18"],
]

BEARING_LABEL: dict[str, tuple[int, str]] = {
    "K001": (0, "Normal"), "K002": (0, "Normal"), "K003": (0, "Normal"), "K004": (0, "Normal"),
    "KA04": (1, "Outer"),  "KA15": (1, "Outer"),  "KA16": (1, "Outer"),  "KA22": (1, "Outer"),
    "KI04": (2, "Inner"),  "KI14": (2, "Inner"),  "KI16": (2, "Inner"),  "KI18": (2, "Inner"),
}


def index_raw_mat_files(raw_dir: Path) -> dict[str, Path]:
    """Index all .mat files under raw_dir by lowercase filename stem."""
    found: dict[str, Path] = {}
    for p in sorted(raw_dir.rglob("*.mat")):
        found[p.stem.lower()] = p
    return found


def extract_vib_and_cur(mat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vibration_1 and phase_current_1 from a Paderborn KAt .mat struct."""
    mat = sio.loadmat(mat_path, simplify_cells=True)
    top_keys = [k for k in mat.keys() if not k.startswith("__")]
    if not top_keys:
        raise ValueError(f"No data struct found in {mat_path}")
    entry = mat[top_keys[0]]
    channels = entry["Y"]
    vib, cur = None, None
    for ch in channels:
        name = str(ch["Name"]).strip().lower()
        if name == "vibration_1":
            vib = np.asarray(ch["Data"], dtype=np.float64).ravel()
        elif name == "phase_current_1":
            cur = np.asarray(ch["Data"], dtype=np.float64).ravel()
    if vib is None or cur is None:
        raise KeyError(f"Missing vibration_1 or phase_current_1 in {mat_path}")
    return vib, cur


def build_fold_contract(n_records: int) -> dict:
    """Build four-fold bearing-disjoint split contract."""
    folds = []
    for k in range(4):
        val_fold = (k + 1) % 4
        src_train = [b for g in range(4) if g not in (k, val_fold) for b in FOLD_GROUPS[g]]
        src_val = list(FOLD_GROUPS[val_fold])
        tgt_adapt = [b for g in range(4) if g != k for b in FOLD_GROUPS[g]]
        tgt_test = list(FOLD_GROUPS[k])
        folds.append({
            "fold": k,
            "source_training_specimens": src_train,
            "source_validation_specimens": src_val,
            "target_adaptation_specimens": tgt_adapt,
            "target_test_specimens": tgt_test,
        })
    return {
        "dataset": "Paderborn University Bearing Dataset",
        "sample_rate_hz": FS_OUT,
        "raw_sample_rate_hz": FS_RAW,
        "window_length": WIN_LEN,
        "windows_per_record": WINS_PER_REC,
        "n_records": n_records,
        "classes": list(CLASSES),
        "conditions": list(CONDITIONS),
        "folds": folds,
    }


def main() -> None:
    t0 = time.perf_counter()
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw Paderborn directory not found: {RAW_DIR}. "
            "Place unpacked bearing folders (K001..KI18) there or set TSE_MAMBA_DATA_ROOT."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mat_index = index_raw_mat_files(RAW_DIR)
    if not mat_index:
        raise FileNotFoundError(f"No .mat files found under {RAW_DIR}")

    bearings = [b for grp in FOLD_GROUPS for b in grp]
    records: list[dict] = []
    arrays: list[np.ndarray] = []
    skipped = 0

    for cond in CONDITIONS:
        for bearing in bearings:
            label, cls_name = BEARING_LABEL[bearing]
            for rep in range(1, 21):
                stem = f"{cond}_{bearing}_{rep}".lower()
                mpath = mat_index.get(stem)
                if mpath is None:
                    skipped += 1
                    print(f"[WARN] Missing {cond}_{bearing}_{rep}.mat; skipping.", flush=True)
                    continue
                vib_raw, cur_raw = extract_vib_and_cur(mpath)
                vib_51k = resample_poly(vib_raw, up=4, down=5)
                cur_51k = resample_poly(cur_raw, up=4, down=5)
                if len(vib_51k) < REC_SAMPLES or len(cur_51k) < REC_SAMPLES:
                    skipped += 1
                    print(
                        f"[WARN] Short recording {mpath.name} "
                        f"(len={min(len(vib_51k), len(cur_51k))} < {REC_SAMPLES}); skipping.",
                        flush=True,
                    )
                    continue
                pair = np.stack(
                    [vib_51k[:REC_SAMPLES].astype(np.float32), cur_51k[:REC_SAMPLES].astype(np.float32)],
                    axis=0,
                )
                rec_idx = len(records)
                arrays.append(pair)
                records.append({
                    "cache_index": rec_idx,
                    "bearing": bearing,
                    "condition": cond,
                    "repeat": rep,
                    "label": label,
                    "class_name": cls_name,
                    "source_file": str(mpath.relative_to(RAW_DIR).as_posix()),
                })

    if not arrays:
        raise RuntimeError("No valid Paderborn recordings were prepared.")

    n_rec = len(arrays)
    sig_path = OUT_DIR / "signals_51200_float32.dat"
    mm = np.memmap(sig_path, dtype="<f4", mode="w+", shape=(n_rec, 2, REC_SAMPLES))
    for i, arr in enumerate(arrays):
        mm[i] = arr
    mm.flush()
    del mm

    with (OUT_DIR / "record_manifest_evaluation_only.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    contract = build_fold_contract(n_rec)
    with (OUT_DIR / "data_contract_before_cache.json").open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2)

    dt = time.perf_counter() - t0
    print(
        f"Prepared {n_rec} Paderborn recordings ({skipped} skipped) in {dt:.1f}s -> {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
