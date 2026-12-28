"""
Step 5.2 & Step 6 — Clinical-Only Baselines & Calibration Evaluation (Section 3.6.1 & 3.8):
1. Logistic Regression (Guerbet-inspired clinical baseline, Section 2.2.1 & 3.6.1)
   on [patient_age, log(PSA), PSAD, prostate_volume]
2. Gradient Boosting (shallow tree ensemble on the 4 clinical features)
3. Descriptive PI-RADS clinical reference (evaluated on the subset of cases with valid
   PI-RADS >= 1, strictly as an external clinical reference — never used as model input)

P0.2 / P0.4 upgrades:
- Default threshold protocol is `inner_oof` (5-fold cross-fitted OOF predictions strictly
  inside each outer training fold) or `oof_other_folds` (locked on the 4 other validation
  folds), eliminating BOTH Gradient Boosting training-set threshold overfitting (the 79.7%
  sensitivity anomaly) AND validation-set threshold leakage.
- Default ECE uses 10 equal-frequency bins (Thesis Eq. 3.3.2), while also computing
  equal-width ECE for backward comparability.
- Deduplicating upsert when writing to `results/clinical_and_calibration_metrics.csv`.

Usage:
    python3 -m scripts.train_clinical_baselines
    python3 -m scripts.train_clinical_baselines --threshold_protocol oof_other_folds
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.config import DATA_ROOT
from src.data.multimodal_dataset import (
    CLINICAL_FEATURE_NAMES,
    fit_transform_clinical_features,
)
from src.data.picai_paths import find_complete_patients, load_marksheet
from src.utils.calibration_metrics import (
    ECEBinning,
    compute_clinical_and_calibration_metrics,
    evaluate_cv_folds_with_threshold_protocol,
    find_decision_threshold,
)
from src.utils.config_loader import get_git_hash
from src.utils.fold_guard import assert_no_patient_overlap
from src.utils.results_logger import save_results
from src.utils.seed import set_seed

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


def _save_detailed_metrics(rows: list[dict], out_csv: Path) -> None:
    """Upsert rows into `out_csv` without duplicating `(experiment, threshold_strategy, fold)`."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if out_csv.exists():
        existing_df = pd.read_csv(out_csv)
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
    combined[ordered_cols].to_csv(out_csv, index=False)


def _compute_inner_oof_probs(
    model_fn,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_inner_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate out-of-sample probability predictions on `X_train` via stratified
    inner cross-validation so decision thresholds can be locked without train-set
    overfitting (fixing the GBoost threshold collapse) and without touching `X_val`.
    """
    oof_probs = np.zeros(len(y_train), dtype=np.float64)
    inner_skf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=seed)
    for tr_i, cal_i in inner_skf.split(X_train, y_train):
        inner_clf = model_fn()
        inner_clf.fit(X_train[tr_i], y_train[tr_i])
        oof_probs[cal_i] = inner_clf.predict_proba(X_train[cal_i])[:, 1]
    return oof_probs


def run_clinical_baselines(
    data_root: Path = DATA_ROOT,
    n_folds: int = 5,
    seed: int = 42,
    threshold_protocol: str = "inner_oof",
    ece_binning: ECEBinning = "equal_frequency",
    save_to_csv: bool = True,
) -> dict[str, list[float]]:
    if threshold_protocol not in ("inner_oof", "oof_other_folds", "train", "val"):
        raise ValueError(
            f"Unknown threshold_protocol '{threshold_protocol}'. "
            "Expected one of: 'inner_oof', 'oof_other_folds', 'train', 'val'."
        )

    set_seed(seed)
    git_hash = get_git_hash()

    csv_path = Path(data_root) / "picai" / "picai_labels" / "clinical_information" / "marksheet.csv"
    if not csv_path.exists():
        import urllib.request

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/DIAGNijmegen/picai_labels/main/clinical_information/marksheet.csv"
        print(f"[train_clinical_baselines] Téléchargement de marksheet.csv depuis {url} -> {csv_path}")
        urllib.request.urlretrieve(url, csv_path)

    complete_ids, incomplete = find_complete_patients(data_root)
    marksheet = load_marksheet(data_root, complete_ids=complete_ids if complete_ids else None)
    patient_ids = marksheet["patient_id"].tolist()
    labels = marksheet["label"].tolist()

    print(
        f"=== Baselines Cliniques Seules (Section 3.6.1) — {len(patient_ids)} patients | "
        f"features={CLINICAL_FEATURE_NAMES} | threshold_protocol={threshold_protocol} | "
        f"ece_binning={ece_binning} | seed={seed} | git={git_hash} ==="
    )

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    models_spec = {
        "clinical_logreg": (
            "clin_4vars",
            lambda: LogisticRegression(
                class_weight="balanced", C=1.0, max_iter=1000, random_state=seed
            ),
        ),
        "clinical_gboost": (
            "clin_4vars",
            lambda: GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                random_state=seed,
            ),
        ),
    }

    repo_root = Path(__file__).resolve().parents[1]
    out_root = Path(os.environ.get("RUN_OUTPUT_ROOT", str(repo_root)))
    detailed_csv = out_root / "results" / "clinical_and_calibration_metrics.csv"
    results_summary: dict[str, list[float]] = {}

    for exp_name, (mod_str, model_fn) in models_spec.items():
        fold_aurocs: list[float] = []
        detailed_rows: list[dict] = []
        strat_buckets: dict[str, list[dict[str, float]]] = {
            "sens90": [],
            "youden": [],
        }

        fold_val_predictions: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        fold_train_predictions: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        fold_inner_oof_predictions: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(patient_ids, labels)):
            fold_num = fold_idx + 1
            train_ids = [patient_ids[i] for i in train_idx]
            val_ids = [patient_ids[i] for i in val_idx]
            assert_no_patient_overlap(train_ids, val_ids)

            train_clin, val_clin, _ = fit_transform_clinical_features(
                marksheet, train_ids, val_ids
            )
            X_train = np.stack([train_clin[pid] for pid in train_ids], axis=0)
            y_train = np.array([labels[i] for i in train_idx], dtype=np.int64)
            X_val = np.stack([val_clin[pid] for pid in val_ids], axis=0)
            y_val = np.array([labels[i] for i in val_idx], dtype=np.int64)

            if threshold_protocol == "inner_oof":
                inner_oof_probs = _compute_inner_oof_probs(
                    model_fn, X_train, y_train, n_inner_folds=5, seed=seed + fold_num
                )
                fold_inner_oof_predictions[fold_num] = (y_train, inner_oof_probs)

            clf = model_fn()
            clf.fit(X_train, y_train)

            train_probs = clf.predict_proba(X_train)[:, 1]
            val_probs = clf.predict_proba(X_val)[:, 1]

            fold_train_predictions[fold_num] = (y_train, train_probs)
            fold_val_predictions[fold_num] = (y_val, val_probs)

        for strat in ("sens90", "youden"):
            if threshold_protocol in ("oof_other_folds", "val"):
                per_fold_metrics = evaluate_cv_folds_with_threshold_protocol(
                    fold_val_predictions,
                    threshold_strategy=strat,
                    threshold_protocol=threshold_protocol,  # type: ignore[arg-type]
                    ece_binning=ece_binning,
                )
            else:
                per_fold_metrics = {}
                for fold_num, (y_val, val_probs) in fold_val_predictions.items():
                    if threshold_protocol == "inner_oof":
                        ref_y, ref_p = fold_inner_oof_predictions[fold_num]
                    else:  # legacy "train"
                        ref_y, ref_p = fold_train_predictions[fold_num]
                    locked_thresh = find_decision_threshold(
                        ref_y, ref_p, threshold_strategy=strat
                    )
                    per_fold_metrics[fold_num] = compute_clinical_and_calibration_metrics(
                        y_val,
                        val_probs,
                        threshold=locked_thresh,
                        threshold_strategy=strat,
                        ece_binning=ece_binning,
                    )

            for fold_num in sorted(per_fold_metrics.keys()):
                val_m = per_fold_metrics[fold_num]
                strat_buckets[strat].append(val_m)
                detailed_rows.append(
                    {
                        "experiment": exp_name,
                        "modality": mod_str,
                        "threshold_strategy": strat,
                        "fold": fold_num,
                        **{k: round(v, 6) for k, v in val_m.items()},
                        "seed": seed,
                        "git_hash": git_hash,
                        "threshold_source": threshold_protocol,
                    }
                )

        fold_aurocs = [m["auroc"] for m in strat_buckets["sens90"]]

        for strat, metrics_list in strat_buckets.items():
            mean_row = {
                k: round(float(np.mean([m[k] for m in metrics_list])), 6)
                for k in metrics_list[0]
            }
            detailed_rows.append(
                {
                    "experiment": exp_name,
                    "modality": mod_str,
                    "threshold_strategy": strat,
                    "fold": "summary_mean",
                    **mean_row,
                    "seed": seed,
                    "git_hash": git_hash,
                    "threshold_source": threshold_protocol,
                }
            )

        if save_to_csv:
            _save_detailed_metrics(detailed_rows, detailed_csv)
            save_results(
                exp_name,
                mod_str,
                fold_aurocs,
                {
                    "seed": seed,
                    "git_hash": git_hash,
                    "config_file": "scripts/train_clinical_baselines.py",
                },
            )
        results_summary[exp_name] = fold_aurocs

        s90 = strat_buckets["sens90"]
        print(
            f"  -> {exp_name}: AUROC={np.mean(fold_aurocs):.4f} ± {np.std(fold_aurocs, ddof=1):.4f} | "
            f"Sens@90={np.mean([m['sensitivity'] for m in s90]):.3f} | "
            f"Spec@90={np.mean([m['specificity'] for m in s90]):.3f} | "
            f"ECE(eq-freq)={np.mean([m['ece_equal_freq'] for m in s90]):.4f} | "
            f"ECE(eq-width)={np.mean([m['ece_equal_width'] for m in s90]):.4f} | "
            f"Brier={np.mean([m['brier'] for m in s90]):.4f}"
        )

    # Descriptive PI-RADS reference (Section 3.2.2 & 3.6.1)
    pirads_col = "lesion_PIRADS" if "lesion_PIRADS" in marksheet.columns else (
        "pirads_max" if "pirads_max" in marksheet.columns else None
    )
    if pirads_col is not None:
        valid_pirads = marksheet.copy()
        # Handle string/multi-lesion formats in lesion_PIRADS (e.g., "4", "4,3", "NO") by taking max integer score 1..5
        def _parse_max_pirads(val: object) -> float:
            if pd.isna(val):
                return np.nan
            s = str(val).strip()
            nums = []
            for tok in s.replace(";", ",").replace("/", ",").split(","):
                try:
                    v = float(tok.strip())
                    if 1.0 <= v <= 5.0:
                        nums.append(v)
                except ValueError:
                    continue
            return max(nums) if nums else np.nan

        valid_pirads["_pirads_num"] = valid_pirads[pirads_col].apply(_parse_max_pirads)
        valid_pirads = valid_pirads.dropna(subset=["_pirads_num"]).copy()
        if len(valid_pirads) > 10 and valid_pirads["label"].nunique() >= 2:
            p_scores = (valid_pirads["_pirads_num"].to_numpy(dtype=np.float64) - 1.0) / 4.0
            p_labels = valid_pirads["label"].to_numpy(dtype=np.int64)
            m_pirads = compute_clinical_and_calibration_metrics(
                p_labels, p_scores, threshold=0.5, ece_binning=ece_binning  # PI-RADS >= 3
            )
            print(
                f"\n[Référentiel Clinique Externe — {pirads_col} (n={len(valid_pirads)} cas annotés)] "
                f"AUROC={m_pirads['auroc']:.4f} | "
                f"Sens(PI-RADS>=3)={m_pirads['sensitivity']:.3f} | "
                f"Spec(PI-RADS>=3)={m_pirads['specificity']:.3f}"
            )

    return results_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Step 5.2 & 6: Clinical Baselines (LogReg, GBoost) + Calibration Metrics."
    )
    parser.add_argument("--data_root", type=Path, default=DATA_ROOT)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--threshold_protocol",
        choices=["inner_oof", "oof_other_folds", "train", "val"],
        default="inner_oof",
        help="How operating-point thresholds are locked (default: inner_oof, leak-free & unbiased).",
    )
    parser.add_argument(
        "--ece_binning",
        choices=["equal_frequency", "equal_width"],
        default="equal_frequency",
        help="ECE binning strategy (default: equal_frequency per Thesis Eq. 3.3.2).",
    )
    parser.add_argument(
        "--no_save",
        action="store_true",
        help="Print metrics without modifying results/*.csv.",
    )
    args = parser.parse_args()

    run_clinical_baselines(
        data_root=args.data_root,
        n_folds=args.n_folds,
        seed=args.seed,
        threshold_protocol=args.threshold_protocol,
        ece_binning=args.ece_binning,
        save_to_csv=not args.no_save,
    )
