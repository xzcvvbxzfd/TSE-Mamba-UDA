# TSE-Mamba-UDA

PyTorch implementation for **"Tri-domain multimodal domain adaptation for induction motor fault diagnosis under variable operating conditions and sensor drift"**.

This repository contains the TSE-Mamba encoder, the JCAP-Align unsupervised domain adaptation objective, all 17 baseline comparators, benchmark evaluation scripts, real-data sensor drift and causal perturbation tests, the Paderborn DC-shortcut audit, statistical testing routines, and summary evaluation logs.

Raw and cached signal datasets are not included in this repository (see [Datasets](#datasets)).

## Repository Layout

```text
TSE-Mamba-UDA/
├── configs/
│   └── frozen_hyperparams.json      # Frozen model, loss, seed, and fold settings
├── src/
│   ├── models.py                    # TSE-Mamba, Mamba-2 SSD, Log-FFT, 6-band Hilbert, comparators
│   ├── losses.py                    # JMMD, LMMD, S-CORAL, EMA prototype bank, MCC, balance loss
│   ├── engine.py                    # Unified multi-sample-rate training and evaluation engine
│   ├── data.py                      # Fold splitters and in-memory window dataset
│   ├── metrics.py                   # Recording/window accuracy, macro-F1, Brier, ECE, seeding
│   ├── signal_audit.py              # Kurtosis, crest factor, spectral cosine, and JSD metrics
│   └── utils.py                     # Seed aggregation and JSON I/O helpers
├── scripts/
│   ├── prepare_kaist.py             # KAIST 2023 multimodal cache builder (25.6 kHz, 3-fold)
│   ├── generate_subzero_v2.py       # Subzero v2 controlled thermal-stress generator (51.2 kHz)
│   ├── run_paderborn.py             # 5-seed Paderborn Cross-Speed and Cross-Load benchmark
│   ├── profile_efficiency.py        # GPU latency, neural/FFT FLOPs, and throughput profiler
│   ├── run_kaist.py                 # 5-seed KAIST 2023 bidirectional cross-load benchmark
│   ├── run_subzero.py               # Subzero v2 main, LOFO, 3x3 matrix, ablation, and ModDrop tests
│   ├── run_real_drift_causal.py     # 5-seed real-data calibration-shift and causal branch perturbation
│   ├── run_dc_shortcut_audit.py     # 1D DC-only vs. RMS-only shortcut check on Paderborn and KAIST
│   └── compute_stats.py             # Friedman-Nemenyi, Holm-Wilcoxon, and bootstrap 95% CIs
└── results/
    ├── dc_shortcut_audit.json       # Paderborn and KAIST raw DC audit and 1D classifier results
    ├── efficiency_profile.json      # RTX 4060 GPU profiling summary
    ├── real_drift_and_causal.json   # 5-seed real-data drift and causal perturbation logs
    └── stats_summary.json           # Unit-level statistical tests and bootstrap confidence intervals
```

## Installation

Python 3.10+ with PyTorch and CUDA is recommended.

```bash
pip install -r requirements.txt
```

## Datasets

No dataset files are distributed in this archive. Place prepared datasets under `data/` (or set the `TSE_MAMBA_DATA_ROOT` environment variable):

1. **Paderborn University Bearing Dataset** (Lessmeier et al., PHME 2016)
   Download the 12 real run-to-failure bearings (`K001`–`K004`, `KA04`, `KA15`, `KA16`, `KA22`, `KI04`, `KI14`, `KI16`, `KI18`) under `N15_M07_F10`, `N09_M07_F10`, and `N15_M01_F10` from the Paderborn University KAt data center. Place the resampled 51.2 kHz cache under `data/paderborn_prepared/`.

2. **KAIST 2023 Multimodal Rotating Machinery Dataset** (Jung et al., *Data in Brief*, 2023)
   Download all 45 paired `.mat` vibration and `.tdms` current files from the official KAIST repository, unpack to `data/raw_kaist/`, and run:
   ```bash
   python scripts/prepare_kaist.py
   ```
   This builds `data/cache_kaist_2023/` (25.6 kHz, 0.32 s windows, 17 evaluation units, 68 records per load).

3. **Subzero v2 Controlled Cold-Chamber Benchmark**
   Requires the 60 healthy cold-chamber `.tdms` baselines placed under `data/raw_subzero_baselines/`. Generate the controlled benchmark cache with:
   ```bash
   python scripts/generate_subzero_v2.py
   ```

## Running Experiments

All scripts load frozen hyperparameters (`configs/frozen_hyperparams.json`) and evaluate five fixed seeds (`2026`, `3407`, `4219`, `7713`, `9011`).

```bash
# Real physical benchmarks
python scripts/run_paderborn.py
python scripts/run_kaist.py

# Controlled cold-chamber stress benchmark
python scripts/run_subzero.py

# Real-data test-time drift and causal branch perturbation
python scripts/run_real_drift_causal.py

# Paderborn and KAIST 1D DC-only shortcut check
python scripts/run_dc_shortcut_audit.py

# GPU efficiency profiling (no dataset required)
python scripts/profile_efficiency.py

# Unit-level statistical tests (Friedman-Nemenyi, Wilcoxon-Holm, bootstrap CIs)
python scripts/compute_stats.py
```

## License

This code is released under the MIT License (see `LICENSE`).
