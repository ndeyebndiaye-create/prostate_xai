"""
Step 6 — Evaluate Clinical Diagnostic Metrics & Probabilistic Calibration (Section 3.8):
Reads saved fold checkpoints (`best.pt`) containing `best_probs` and `best_labels`
for any trained deep learning experiment (`M1`–`M8`, `phase1_*`, `fusion_simple`,
`phase4`, `phase5_c5..c7`, ablations) and computes:
- AUROC, AUPRC
- Fair leak-free clinical decision thresholds (`oof_other_folds` default: locks threshold
  for fold k on the pooled out-of-sample predictions of the other folds j != k; or `val`
  for legacy per-fold oracle evaluation)
- Sensitivity, Specificity, PPV (Precision), NPV, F1-score
- Expected Calibration Error (ECE: equal-frequency per Thesis Eq. 3.3.2 & equal-width)
  & Brier Score

Upserts rows cleanly into `results/clinical_and_calibration_metrics.csv` without
creating duplicate experiment blocks.

Usage:
    python3 -m scripts.evaluate_calibration_and_metrics
    python3 -m scripts.evaluate_calibration_and_metrics --threshold_protocol oof_other_folds
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.utils.calibration_metrics import (
    ECEBinning,
    ThresholdProtocol,
    evaluate_cv_folds_with_threshold_protocol,
)
from src.utils.config_loader import get_git_hash

_DETAILED_COLUMNS = [
    "experiment",
    "modality",
    "threshold_strategy",
    "fold",
    "auroc",
    "threshold",
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "f1",
    "brier",
    "ece",
    "seed",
    "git_hash",
    "threshold_source",
    "ece_equal_freq",
    "ece_equal_width",
    "auprc",
]


def _upsert_detailed_metrics(rows: list[dict], output_csv: Path) -> None:
    """Upsert rows cleanly by `(experiment, threshold_strategy, fold)` without duplicates."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if output_csv.exists():
        existing_df = pd.read_csv(output_csv)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined["fold"] = combined["fold"].astype(str)
    combined = combined.drop_duplicates(
        subset=["experiment", "threshold_strategy", "fold"], keep="last"
    )
    ordered_cols = [c for c in _DETAILED_COLUMNS if c in combined.columns] + [
        c for c in combined.columns if c not in _DETAILED_COLUMNS
    ]
    combined[ordered_cols].to_csv(output_csv, index=False)


def evaluate_saved_checkpoints(
    checkpoints_root: Path | None = None,
    output_csv: Path | None = None,
    threshold_protocol: ThresholdProtocol = "oof_other_folds",
    ece_binning: ECEBinning = "equal_frequency",
    experiments_filter: list[str] | None = None,
) -> list[dict]:
    repo_root = Path(__file__).resolve().parents[1]
    out_root = Path(os.environ.get("RUN_OUTPUT_ROOT", str(repo_root)))
    if checkpoints_root is None:
        checkpoints_root = out_root / "checkpoints"
        if not checkpoints_root.exists():
            checkpoints_root = repo_root / "checkpoints"
    if output_csv is None:
        output_csv = repo_root / "results" / "clinical_and_calibration_metrics.csv"

    if not checkpoints_root.exists():
        print(f"[evaluate_calibration] Aucun dossier checkpoints trouvé sous {checkpoints_root}")
        return []

    git_hash = get_git_hash()
    all_rows: list[dict] = []

    for exp_dir in sorted(checkpoints_root.iterdir()):
        if not exp_dir.is_dir():
            continue
        exp_name = exp_dir.name
        if experiments_filter and exp_name not in experiments_filter:
            continue
        fold_dirs = sorted(exp_dir.glob("fold_*"))
        if not fold_dirs:
            continue

        fold_predictions: dict[str, tuple[list[int], list[float]]] = {}
        for fold_dir in fold_dirs:
            best_pt = fold_dir / "best.pt"
            if not best_pt.exists():
                continue
            fold_num = fold_dir.name.replace("fold_", "")
            state = torch.load(best_pt, map_location="cpu", weights_only=False)
            probs = state.get("best_probs", [])
            labels = state.get("best_labels", [])
            if not probs or not labels:
                continue
            fold_predictions[fold_num] = (labels, probs)

        if not fold_predictions:
            continue

        for strat in ("sens90", "youden"):
            per_fold_metrics = evaluate_cv_folds_with_threshold_protocol(
                fold_predictions,
                threshold_strategy=strat,
                threshold_protocol=threshold_protocol,
                ece_binning=ece_binning,
            )
            fold_metrics = [per_fold_metrics[k] for k in sorted(per_fold_metrics.keys())]
            for fold_num in sorted(per_fold_metrics.keys()):
                m = per_fold_metrics[fold_num]
                all_rows.append(
                    {
                        "experiment": exp_name,
                        "modality": "from_checkpoint",
                        "threshold_strategy": strat,
                        "fold": fold_num,
                        **{k: round(v, 6) for k, v in m.items()},
                        "seed": 42,
                        "git_hash": git_hash,
                        "threshold_source": threshold_protocol,
                    }
                )

            if fold_metrics:
                mean_m = {
                    k: round(float(np.mean([fm[k] for fm in fold_metrics])), 6)
                    for k in fold_metrics[0]
                }
                all_rows.append(
                    {
                        "experiment": exp_name,
                        "modality": "from_checkpoint",
                        "threshold_strategy": strat,
                        "fold": "summary_mean",
                        **mean_m,
                        "seed": 42,
                        "git_hash": git_hash,
                        "threshold_source": threshold_protocol,
                    }
                )
                if strat == "sens90":
                    print(
                        f"  [{exp_name} | {len(fold_metrics)} folds @ sens90 ({threshold_protocol})] "
                        f"AUROC={mean_m['auroc']:.4f} | Sens={mean_m['sensitivity']:.3f} | "
                        f"Spec={mean_m['specificity']:.3f} | F1={mean_m['f1']:.3f} | "
                        f"ECE(eq-freq)={mean_m['ece_equal_freq']:.4f} | "
                        f"ECE(eq-width)={mean_m['ece_equal_width']:.4f} | "
                        f"Brier={mean_m['brier']:.4f}"
                    )

    if all_rows:
        _upsert_detailed_metrics(all_rows, output_csv)
        print(f"[evaluate_calibration] {len(all_rows)} lignes upserted -> {output_csv}")

    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Step 6: Evaluate clinical & calibration metrics on saved fold checkpoints."
    )
    parser.add_argument("--checkpoints_root", type=Path, default=None)
    parser.add_argument("--output_csv", type=Path, default=None)
    parser.add_argument(
        "--threshold_protocol",
        choices=["oof_other_folds", "val"],
        default="oof_other_folds",
        help="Threshold locking protocol (default: oof_other_folds, leak-free across folds).",
    )
    parser.add_argument(
        "--ece_binning",
        choices=["equal_frequency", "equal_width"],
        default="equal_frequency",
        help="ECE binning strategy (default: equal_frequency per Thesis Eq. 3.3.2).",
    )
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Optional subset of experiment directory names to evaluate (e.g. phase1_t2w_only).",
    )
    args = parser.parse_args()

    evaluate_saved_checkpoints(
        checkpoints_root=args.checkpoints_root,
        output_csv=args.output_csv,
        threshold_protocol=args.threshold_protocol,
        ece_binning=args.ece_binning,
        experiments_filter=args.experiments,
    )
