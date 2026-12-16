"""Per-benchmark unit-level statistical testing: Friedman-Nemenyi rankings, Holm-Bonferroni paired Wilcoxon tests, and 10,000-resample bootstrap 95% CIs."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from typing import Any

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

RES_DIR = REPO_ROOT / "results"
OUT_PATH = RES_DIR / "stats_summary.json"


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def unit_means(by_seed: dict[str, dict[str, float]], units: list[str]) -> np.ndarray:
    seeds = sorted(by_seed.keys())
    mat = np.array([[float(by_seed[s][u]) for u in units] for s in seeds], dtype=np.float64)
    return mat.mean(axis=0)  # (N_units,)


def paired_unit_stats(ref_vec: np.ndarray, cmp_vec: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> dict[str, Any]:
    diff = (ref_vec - cmp_vec) * 100.0  # in percentage points (pp)
    mean_diff = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bmeans = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        p_raw = 1.0
    else:
        try:
            p_raw = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        except Exception:
            p_raw = 1.0
    return {
        "diff_pp": round(mean_diff, 2),
        "ci95_lo": round(ci_lo, 2),
        "ci95_hi": round(ci_hi, 2),
        "p_raw": p_raw,
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def compare_block(block: dict[str, Any], ref_key: str, unit_field: str, exclude_keys: set[str]) -> dict[str, Any]:
    ref_bs = block[ref_key][unit_field]
    units = sorted(next(iter(ref_bs.values())).keys())
    ref_v = unit_means(ref_bs, units)

    comps = {}
    keys = [k for k in block.keys() if k != ref_key and k not in exclude_keys and isinstance(block[k], dict) and unit_field in block[k]]
    pvals = []
    for k in keys:
        cmp_v = unit_means(block[k][unit_field], units)
        st = paired_unit_stats(ref_v, cmp_v)
        comps[k] = st
        pvals.append(st["p_raw"])
    if pvals:
        adj = holm_bonferroni(pvals)
        for k, pa in zip(keys, adj):
            comps[k]["p_holm"] = pa
    return {"n_units": len(units), "comparisons": comps}


def friedman_nemenyi(unit_matrix: np.ndarray, method_names: list[str], alpha: float = 0.05) -> dict[str, Any]:
    """Compute Friedman chi2, p-value, average ranks, and Nemenyi CD (Demsar 2006) across N units x k methods."""
    # unit_matrix: (N, k) accuracy; rank 1 = highest accuracy
    n, k = unit_matrix.shape
    ranks = np.array([rankdata(-unit_matrix[i]) for i in range(n)], dtype=np.float64)
    avg_ranks = ranks.mean(axis=0)
    stat, pval = friedmanchisquare(*[unit_matrix[:, j] for j in range(k)])
    # Studentized range critical value q_alpha / sqrt(2) for alpha=0.05 (exact tables for k=2..20)
    q_table = {
        10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354,
        15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544,
    }
    q_val = q_table[k]
    cd = float(q_val * math.sqrt(k * (k + 1) / (6.0 * n)))
    ranked = sorted(zip(method_names, avg_ranks.tolist()), key=lambda x: x[1])
    return {
        "n_units": int(n),
        "k_methods": int(k),
        "chi2": round(float(stat), 2),
        "p_value": float(pval),
        "nemenyi_cd_0p05": round(cd, 3),
        "avg_ranks": {m: round(r, 3) for m, r in ranked},
    }


def main():
    with (RES_DIR / "subzero_results.json").open(encoding="utf-8") as f:
        sub = json.load(f)
    with (RES_DIR / "paderborn_results.json").open(encoding="utf-8") as f:
        pb = json.load(f)
    with (RES_DIR / "kaist_results.json").open(encoding="utf-8") as f:
        kaist = json.load(f)

    ref_name = "TSE-Mamba-UDA (Ours)"
    excl_sup = {"Joint-Supervised Ref.", "Target-Only Supervised Ref.", "Shallow LR", "Shallow RBF-SVM"}

    stats: dict[str, Any] = {}

    # 1. Subzero v2 (-10 -> -30 C, N=20 strata)
    stats["subzero_m30_main"] = compare_block(sub["m10_to_m30"], ref_name, "per_stratum_by_seed", excl_sup)
    # Subzero v2 ablations vs Ours
    sub_abl_combined = dict(sub["ablations_m30"])
    sub_abl_combined[ref_name] = sub["m10_to_m30"][ref_name]
    stats["subzero_m30_ablations"] = compare_block(sub_abl_combined, ref_name, "per_stratum_by_seed", set())

    # 2. Paderborn (N=12 independent physical bearings per task)
    for tkey in ("cross_speed", "cross_load"):
        stats[f"paderborn_{tkey}_main"] = compare_block(pb[tkey], ref_name, "per_bearing_by_seed", excl_sup)
        pb_abl_c = dict(pb[f"{tkey}_ablations"])
        pb_abl_c[ref_name] = pb[tkey][ref_name]
        stats[f"paderborn_{tkey}_ablations"] = compare_block(pb_abl_c, ref_name, "per_bearing_by_seed", set())

    # 3. KAIST 2023 (N=17 independent physical specimens per task)
    for tkey in ("load_0_to_4", "load_4_to_0"):
        stats[f"kaist_{tkey}_main"] = compare_block(kaist[tkey], ref_name, "per_specimen_by_seed", excl_sup)
        k_abl_c = dict(kaist[f"{tkey}_ablations"])
        k_abl_c[ref_name] = kaist[tkey][ref_name]
        stats[f"kaist_{tkey}_ablations"] = compare_block(k_abl_c, ref_name, "per_specimen_by_seed", set())

    # 4. Separate Friedman-Nemenyi on STRICTLY REAL PHYSICAL BENCHMARKS:
    #    (a) Primary object-independent N=29 (12 Paderborn bearings + 17 KAIST units, averaging each unit's two tasks)
    #    (b) Run-independent sensitivity N=27 (collapsing the 3 KAIST Normal temporal blocks into 1 run)
    #    (c) Task-level sensitivity N=58 (12 PB Speed + 12 PB Load + 17 KAIST 0->4 + 17 KAIST 4->0)
    deep_methods = [
        "TSE-Mamba (Source-only)", "DANN", "Deep CORAL", "CDAN", "JAN / JMMD", "DSAN / LMMD",
        "MCC", "SHOT", "BNM", "DALN", "CAT (fair)", "OSAA (fair)",
        "Kim et al. (2025)", "VibrMamba-UDA (MM)", "TSE-Mamba-UDA (Ours)",
    ]
    pb_bearings = sorted(next(iter(pb["cross_speed"][ref_name]["per_bearing_by_seed"].values())).keys())
    pb_sp_mat = np.stack([unit_means(pb["cross_speed"][m]["per_bearing_by_seed"], pb_bearings) for m in deep_methods], axis=1)
    pb_ld_mat = np.stack([unit_means(pb["cross_load"][m]["per_bearing_by_seed"], pb_bearings) for m in deep_methods], axis=1)
    pb_obj_mat = 0.5 * (pb_sp_mat + pb_ld_mat)  # (12, 15)

    ka_specs = sorted(next(iter(kaist["load_0_to_4"][ref_name]["per_specimen_by_seed"].values())).keys())
    ka_04_mat = np.stack([unit_means(kaist["load_0_to_4"][m]["per_specimen_by_seed"], ka_specs) for m in deep_methods], axis=1)
    ka_40_mat = np.stack([unit_means(kaist["load_4_to_0"][m]["per_specimen_by_seed"], ka_specs) for m in deep_methods], axis=1)
    ka_obj_mat = 0.5 * (ka_04_mat + ka_40_mat)  # (17, 15)

    real_obj_29 = np.vstack([pb_obj_mat, ka_obj_mat])  # (29, 15) primary object-independent matrix
    stats["friedman_real_objects_29"] = friedman_nemenyi(real_obj_29, deep_methods)

    # Collapse the three KAIST Normal temporal blocks (Normal_S0, Normal_S1, Normal_S2) into one run -> N=27
    norm_idx = [i for i, s in enumerate(ka_specs) if s.startswith("Normal_")]
    fault_idx = [i for i, s in enumerate(ka_specs) if not s.startswith("Normal_")]
    ka_runs_15 = np.vstack([ka_obj_mat[norm_idx].mean(axis=0, keepdims=True), ka_obj_mat[fault_idx]])  # (15, 15)
    real_runs_27 = np.vstack([pb_obj_mat, ka_runs_15])  # (27, 15)
    stats["friedman_real_runs_27"] = friedman_nemenyi(real_runs_27, deep_methods)

    real_mat_58 = np.vstack([pb_sp_mat, pb_ld_mat, ka_04_mat, ka_40_mat])  # (58, 15) task-level sensitivity
    stats["friedman_real_physical_58"] = friedman_nemenyi(real_mat_58, deep_methods)

    # Also separate Friedman-Nemenyi strictly within Subzero v2 (N=20 strata)
    sub_strata = sorted(next(iter(sub["m10_to_m30"][ref_name]["per_stratum_by_seed"].values())).keys())
    sub_mat = np.stack([unit_means(sub["m10_to_m30"][m]["per_stratum_by_seed"], sub_strata) for m in deep_methods], axis=1)
    stats["friedman_subzero_20"] = friedman_nemenyi(sub_mat, deep_methods)

    # 5. Stress test paired Wilcoxon (Ours+ModDrop vs Vib-only and vs Ours w/o ModDrop across 8 conditions)
    st_blk = sub["vib_stress_5seed"]
    stress_stats = {}
    for cmp_m in ("Vibration-only", "TSE-Mamba-UDA (Ours)"):
        conds = list(st_blk["TSE-Mamba-UDA + ModDrop"].keys())
        pvals = []
        res_c = {}
        for c in conds:
            u_keys = sorted(next(iter(st_blk["TSE-Mamba-UDA + ModDrop"][c]["per_stratum_by_seed"].values())).keys())
            v_ref = unit_means(st_blk["TSE-Mamba-UDA + ModDrop"][c]["per_stratum_by_seed"], u_keys)
            v_cmp = unit_means(st_blk[cmp_m][c]["per_stratum_by_seed"], u_keys)
            r = paired_unit_stats(v_ref, v_cmp)
            res_c[c] = r
            pvals.append(r["p_raw"])
        for c, pa in zip(conds, holm_bonferroni(pvals)):
            res_c[c]["p_holm"] = pa
        stress_stats[f"ModDrop_vs_{cmp_m}"] = res_c
    stats["stress_test_stats"] = stress_stats

    # 6. Summary means table across all 5 main tasks (PB-Speed, PB-Load, KAIST 0->4, KAIST 4->0, Subzero -30C)
    summary_5task = {}
    for m in deep_methods + ["Shallow CORAL + RBF-SVM"]:
        pb_sp = pb["cross_speed"][m]["equal_bearing_accuracy"]["mean"] * 100
        pb_ld = pb["cross_load"][m]["equal_bearing_accuracy"]["mean"] * 100
        k_04 = kaist["load_0_to_4"][m]["record_accuracy"]["mean"] * 100
        k_40 = kaist["load_4_to_0"][m]["record_accuracy"]["mean"] * 100
        s_30 = sub["m10_to_m30"][m]["record_accuracy"]["mean"] * 100
        real4 = (pb_sp + pb_ld + k_04 + k_40) / 4.0
        all5 = (pb_sp + pb_ld + k_04 + k_40 + s_30) / 5.0
        summary_5task[m] = {
            "PB_Speed": round(pb_sp, 2), "PB_Load": round(pb_ld, 2),
            "KAIST_0to4": round(k_04, 2), "KAIST_4to0": round(k_40, 2),
            "Subzero_m30": round(s_30, 2),
            "Real_4Task_Mean": round(real4, 2),
            "All_5Task_Mean": round(all5, 2),
        }
    stats["summary_5task"] = summary_5task

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("=== SUMMARY ACROSS ALL 5 TASKS (REAL 4-TASK MEAN & ALL 5-TASK MEAN) ===")
    for m, d in sorted(summary_5task.items(), key=lambda x: -x[1]["Real_4Task_Mean"]):
        print(f"  {m:26s} | PB-Sp={d['PB_Speed']:5.2f} PB-Ld={d['PB_Load']:5.2f} | K04={d['KAIST_0to4']:5.2f} K40={d['KAIST_4to0']:5.2f} | Sub30={d['Subzero_m30']:5.2f} | Real4={d['Real_4Task_Mean']:5.2f}% | All5={d['All_5Task_Mean']:5.2f}%")

    print("\n=== FRIEDMAN-NEMENYI ON N=29 OBJECT-INDEPENDENT REAL UNITS (PB 12 + KAIST 17) ===")
    fn29 = stats["friedman_real_objects_29"]
    print(f"  chi2={fn29['chi2']}, p={fn29['p_value']:.2e}, CD(0.05)={fn29['nemenyi_cd_0p05']}")
    for m, r in fn29["avg_ranks"].items():
        print(f"    {m:26s}: {r:.3f}")

    print("\n=== FRIEDMAN-NEMENYI ON N=27 RUN-INDEPENDENT REAL UNITS (PB 12 + KAIST 15) ===")
    fn27 = stats["friedman_real_runs_27"]
    print(f"  chi2={fn27['chi2']}, p={fn27['p_value']:.2e}, CD(0.05)={fn27['nemenyi_cd_0p05']}")
    for m, r in fn27["avg_ranks"].items():
        print(f"    {m:26s}: {r:.3f}")

    print("\n=== FRIEDMAN-NEMENYI ON N=58 TASK-LEVEL REAL UNITS (PB 24 + KAIST 34) ===")
    fn = stats["friedman_real_physical_58"]
    print(f"  chi2={fn['chi2']}, p={fn['p_value']:.2e}, CD(0.05)={fn['nemenyi_cd_0p05']}")
    for m, r in fn["avg_ranks"].items():
        print(f"    {m:26s}: {r:.3f}")

    print("\n=== FRIEDMAN-NEMENYI ON 20 SUBZERO V2 STRATA ===")
    fn2 = stats["friedman_subzero_20"]
    print(f"  chi2={fn2['chi2']}, p={fn2['p_value']:.2e}, CD(0.05)={fn2['nemenyi_cd_0p05']}")
    for m, r in fn2["avg_ranks"].items():
        print(f"    {m:26s}: {r:.3f}")


if __name__ == "__main__":
    main()
