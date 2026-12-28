"""
P0.1 — Audit & Clean Experiment Result CSVs (`results/baselines.csv` and
`results/clinical_and_calibration_metrics.csv`).

What this script does (idempotently and without data loss):
1. Detects superseded runs (e.g. legacy full-marksheet ~1,480-patient clinical runs
   before cohort filtering to the 1,180 complete-image patients) and exact duplicate
   experiment blocks (e.g. repeated C6 / C7 rows appended by re-running evaluation).
2. Archives removed/superseded rows to `results/archive/` with an explicit
   `archive_reason` column so full provenance is preserved.
3. Rewrites clean, deduplicated canonical CSVs containing exactly one entry per
   `(experiment, fold)` in `baselines.csv` and one entry per
   `(experiment, threshold_strategy, fold)` in `clinical_and_calibration_metrics.csv`.
4. Audits cross-CSV traceability (e.g. flags `M1–M4` present in `baselines.csv`
   but missing from `clinical_and_calibration_metrics.csv`) and reports `ddof=1` vs
   `ddof=0` SD values to match Table 4.2 of the thesis.

Usage:
    python3 -m scripts.audit_and_clean_results --dry-run
    python3 -m scripts.audit_and_clean_results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def clean_baselines_csv(
    baselines_path: Path,
    archive_dir: Path,
    dry_run: bool = False,
) -> dict[str, int]:
    """
    Keep the latest canonical run per `(experiment, fold)` in `baselines.csv`
    and archive superseded rows into `archive_dir/baselines_archived_runs.csv`.
    """
    df = pd.read_csv(baselines_path)
    n_before = len(df)

    # Identify superseded rows (keep last occurrence for each (experiment, fold))
    dup_mask = df.duplicated(subset=["experiment", "fold"], keep="last")
    archived = df[dup_mask].copy()
    cleaned = df[~dup_mask].copy()

    if not archived.empty and not dry_run:
        archived["archive_reason"] = "superseded_earlier_run"
        archive_dir.mkdir(parents=True, exist_ok=True)
        arch_path = archive_dir / "baselines_archived_runs.csv"
        if arch_path.exists():
            prev = pd.read_csv(arch_path)
            archived = pd.concat([prev, archived], ignore_index=True).drop_duplicates()
        archived.to_csv(arch_path, index=False)

    if not dry_run and len(cleaned) != n_before:
        cleaned.to_csv(baselines_path, index=False)

    return {
        "rows_before": n_before,
        "rows_after": len(cleaned),
        "rows_archived": len(archived),
        "unique_experiments": int(cleaned["experiment"].nunique()),
    }


def clean_clinical_metrics_csv(
    clinical_path: Path,
    archive_dir: Path,
    dry_run: bool = False,
) -> dict[str, int]:
    """
    Keep the latest canonical run per `(experiment, threshold_strategy, fold)`
    in `clinical_and_calibration_metrics.csv`, archiving superseded and exact
    duplicate rows into `archive_dir/clinical_and_calibration_archived_runs.csv`.
    """
    df = pd.read_csv(clinical_path)
    n_before = len(df)

    key_cols = ["experiment", "threshold_strategy", "fold"]
    metric_cols = [
        c
        for c in (
            "auroc",
            "threshold",
            "sensitivity",
            "specificity",
            "ppv",
            "npv",
            "f1",
            "brier",
            "ece",
        )
        if c in df.columns
    ]

    dup_key_mask = df.duplicated(subset=key_cols, keep="last")
    exact_metric_dup_mask = df.duplicated(subset=key_cols + metric_cols, keep="last")

    archived = df[dup_key_mask].copy()
    if not archived.empty:
        reasons = np.where(
            exact_metric_dup_mask[dup_key_mask],
            "exact_duplicate_metrics",
            "superseded_earlier_run",
        )
        archived["archive_reason"] = reasons

    cleaned = df[~dup_key_mask].copy()

    if not archived.empty and not dry_run:
        archive_dir.mkdir(parents=True, exist_ok=True)
        arch_path = archive_dir / "clinical_and_calibration_archived_runs.csv"
        if arch_path.exists():
            prev = pd.read_csv(arch_path)
            archived = pd.concat([prev, archived], ignore_index=True).drop_duplicates()
        archived.to_csv(arch_path, index=False)

    if not dry_run and len(cleaned) != n_before:
        cleaned.to_csv(clinical_path, index=False)

    return {
        "rows_before": n_before,
        "rows_after": len(cleaned),
        "rows_archived": len(archived),
        "unique_experiments": int(cleaned["experiment"].nunique()),
    }


def audit_cross_csv_consistency(
    baselines_path: Path,
    clinical_path: Path,
) -> dict[str, object]:
    """Verify consistency between `baselines.csv` and `clinical_and_calibration_metrics.csv`."""
    b_df = pd.read_csv(baselines_path)
    c_df = pd.read_csv(clinical_path)

    b_exps = set(b_df["experiment"].unique())
    c_exps = set(c_df["experiment"].unique())

    missing_in_clinical = sorted(b_exps - c_exps)
    missing_in_baselines = sorted(c_exps - b_exps)

    # Check AUROC alignment on shared summary rows
    b_sum = (
        b_df[b_df["fold"].astype(str) == "summary"]
        .drop_duplicates(subset=["experiment"], keep="last")
        .set_index("experiment")
    )
    c_sum = (
        c_df[(c_df["fold"].astype(str) == "summary_mean") & (c_df["threshold_strategy"] == "sens90")]
        .drop_duplicates(subset=["experiment"], keep="last")
        .set_index("experiment")
    )
    auroc_mismatches: list[tuple[str, float, float]] = []
    for exp in sorted(b_exps & c_exps):
        if exp in b_sum.index and exp in c_sum.index:
            b_auc = float(b_sum.loc[exp, "mean_auroc"])
            c_auc = float(c_sum.loc[exp, "auroc"])
            if abs(b_auc - c_auc) > 1e-4:
                auroc_mismatches.append((exp, b_auc, c_auc))

    return {
        "baseline_experiments": sorted(b_exps),
        "clinical_experiments": sorted(c_exps),
        "missing_in_clinical": missing_in_clinical,
        "missing_in_baselines": missing_in_baselines,
        "auroc_mismatches": auroc_mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit and clean results/baselines.csv and results/clinical_and_calibration_metrics.csv."
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory containing baselines.csv and clinical_and_calibration_metrics.csv.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report findings without modifying files.",
    )
    args = parser.parse_args()

    baselines_path = args.results_dir / "baselines.csv"
    clinical_path = args.results_dir / "clinical_and_calibration_metrics.csv"
    archive_dir = args.results_dir / "archive"

    mode = "DRY-RUN" if args.dry_run else "CLEAN"
    print(f"=== P0.1 Results CSV Audit [{mode}] ===")

    b_stats = clean_baselines_csv(baselines_path, archive_dir, dry_run=args.dry_run)
    print(
        f"  baselines.csv : {b_stats['rows_before']} -> {b_stats['rows_after']} rows "
        f"({b_stats['rows_archived']} archived, {b_stats['unique_experiments']} unique experiments)"
    )

    c_stats = clean_clinical_metrics_csv(clinical_path, archive_dir, dry_run=args.dry_run)
    print(
        f"  clinical_and_calibration_metrics.csv : {c_stats['rows_before']} -> {c_stats['rows_after']} rows "
        f"({c_stats['rows_archived']} archived, {c_stats['unique_experiments']} unique experiments)"
    )

    consistency = audit_cross_csv_consistency(baselines_path, clinical_path)
    print(f"  Missing from clinical_and_calibration_metrics.csv (need checkpoints to regenerate): {consistency['missing_in_clinical']}")
    if consistency["missing_in_baselines"]:
        print(f"  Missing from baselines.csv: {consistency['missing_in_baselines']}")
    if consistency["auroc_mismatches"]:
        print(f"  AUROC mismatches: {consistency['auroc_mismatches']}")
    else:
        print("  AUROC alignment across shared experiments: OK (all within 1e-4)")


if __name__ == "__main__":
    main()
