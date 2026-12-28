"""
Clinical & Calibration Metrics (Chapter 3, Section 3.3 / 3.8):
- Decision threshold selection:
  * OP1 — Target clinical sensitivity (default 90%, maximizing specificity subject to sens >= target)
  * OP2 — Youden's J index (maximizing Sensitivity + Specificity - 1)
  * Fair leak-free out-of-fold threshold locking (`oof_other_folds` across CV folds,
    or `inner_oof` inside a training fold) to prevent both train-set overfitting
    (e.g., Gradient Boosting threshold collapse) and validation-set leakage.
- Full diagnostic confusion metrics: AUROC, AUPRC, Sensitivity, Specificity, PPV, NPV, F1-score
- Probabilistic calibration:
  * Expected Calibration Error (ECE) supporting both 10-bin equal-frequency
    (quantile bins, Thesis Eq. 3.3.2) and equal-width (uniform bins)
  * Brier Score
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

ECEBinning = Literal["equal_frequency", "equal_width"]
ThresholdStrategy = Literal["sens90", "youden", "fixed"]
ThresholdProtocol = Literal["oof_other_folds", "val"]


def find_threshold_at_sensitivity(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    target_sensitivity: float = 0.90,
) -> float:
    """
    Find the highest decision threshold on `probs` that achieves at least
    `target_sensitivity` on `labels` (maximizing specificity subject to
    sensitivity >= target_sensitivity).
    """
    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(tpr >= target_sensitivity)[0]
    if len(valid) == 0:
        return float(np.min(y_prob))
    # Among valid indices, pick the one with lowest FPR (highest specificity)
    best_idx = valid[np.argmin(fpr[valid])]
    thresh = float(thresholds[best_idx])
    if not np.isfinite(thresh):
        thresh = 0.5
    return thresh


def find_youden_threshold(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
) -> float:
    """
    Find the decision threshold maximizing Youden's J statistic:
        J = Sensitivity + Specificity - 1 = TPR - FPR.
    """
    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    thresh = float(thresholds[best_idx])
    if not np.isfinite(thresh):
        thresh = 0.5
    return thresh


def find_decision_threshold(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    threshold_strategy: str = "sens90",
    target_sensitivity: float = 0.90,
) -> float:
    """Dispatch helper returning the operating-point threshold for `threshold_strategy`."""
    if threshold_strategy == "sens90":
        return find_threshold_at_sensitivity(
            labels, probs, target_sensitivity=target_sensitivity
        )
    if threshold_strategy == "youden":
        return find_youden_threshold(labels, probs)
    return 0.5


def compute_expected_calibration_error(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    n_bins: int = 10,
    binning: ECEBinning = "equal_frequency",
) -> float:
    """
    Compute Expected Calibration Error (ECE):
        ECE = sum_{b=1}^{B} (|I_b| / N) * |acc(I_b) - conf(I_b)|

    Parameters
    ----------
    labels : array-like of {0, 1}
    probs : array-like of predicted probabilities in [0, 1]
    n_bins : int, default 10
        Number of calibration bins.
    binning : {"equal_frequency", "equal_width"}, default "equal_frequency"
        - "equal_frequency": quantile / rank-based equal-sized bins (Thesis Eq. 3.3.2).
          Uses stable sort + `np.array_split` so tied probabilities never collapse bins.
        - "equal_width": uniform intervals in [0, 1] (legacy convention).
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")

    y_true = np.asarray(labels, dtype=np.float64)
    y_prob = np.asarray(probs, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return 0.0

    if binning == "equal_frequency":
        order = np.argsort(y_prob, kind="mergesort")
        n_effective_bins = min(n_bins, n)
        bins = np.array_split(order, n_effective_bins)
        ece = 0.0
        for idx in bins:
            count = len(idx)
            if count > 0:
                acc = float(np.mean(y_true[idx]))
                conf = float(np.mean(y_prob[idx]))
                ece += (count / n) * abs(acc - conf)
        return float(ece)

    if binning == "equal_width":
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            if i == n_bins - 1:
                mask = (y_prob >= lo) & (y_prob <= hi)
            else:
                mask = (y_prob >= lo) & (y_prob < hi)
            count = int(np.sum(mask))
            if count > 0:
                acc = float(np.mean(y_true[mask]))
                conf = float(np.mean(y_prob[mask]))
                ece += (count / n) * abs(acc - conf)
        return float(ece)

    raise ValueError(
        f"Unknown binning strategy '{binning}'. Expected 'equal_frequency' or 'equal_width'."
    )


def compute_clinical_and_calibration_metrics(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    threshold: float | None = None,
    threshold_strategy: str = "sens90",
    target_sensitivity: float = 0.90,
    n_bins: int = 10,
    ece_binning: ECEBinning = "equal_frequency",
) -> dict[str, float]:
    """
    Compute the full diagnostic and calibration metrics required by Tables 4.3, 4.4, and 5.1:
    - auroc, auprc
    - threshold
    - sensitivity (Recall), specificity, ppv (Precision), npv, f1
    - brier
    - ece (using `ece_binning`, default equal-frequency per Eq. 3.3.2),
      plus explicit `ece_equal_freq` and `ece_equal_width` for full auditability.
    """
    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs, dtype=np.float64)

    has_two_classes = len(np.unique(y_true)) >= 2
    auroc = float(roc_auc_score(y_true, y_prob)) if has_two_classes else 0.5
    auprc = (
        float(average_precision_score(y_true, y_prob))
        if has_two_classes
        else float(np.mean(y_true)) if len(y_true) > 0 else 0.0
    )

    if threshold is None:
        threshold = find_decision_threshold(
            y_true,
            y_prob,
            threshold_strategy=threshold_strategy,
            target_sensitivity=target_sensitivity,
        )

    preds = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    sensitivity = float(tp / (tp + fn + 1e-8))
    specificity = float(tn / (tn + fp + 1e-8))
    ppv = float(tp / (tp + fp + 1e-8))
    npv = float(tn / (tn + fn + 1e-8))
    f1 = float(2.0 * tp / (2.0 * tp + fp + fn + 1e-8))
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    ece_equal_freq = compute_expected_calibration_error(
        y_true, y_prob, n_bins=n_bins, binning="equal_frequency"
    )
    ece_equal_width = compute_expected_calibration_error(
        y_true, y_prob, n_bins=n_bins, binning="equal_width"
    )
    ece = ece_equal_freq if ece_binning == "equal_frequency" else ece_equal_width

    return {
        "auroc": auroc,
        "auprc": auprc,
        "threshold": float(threshold),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "brier": brier,
        "ece": ece,
        "ece_equal_freq": ece_equal_freq,
        "ece_equal_width": ece_equal_width,
    }


def evaluate_cv_folds_with_threshold_protocol(
    fold_predictions: dict[int | str, tuple[list[int] | np.ndarray, list[float] | np.ndarray]],
    threshold_strategy: str = "sens90",
    threshold_protocol: ThresholdProtocol = "oof_other_folds",
    target_sensitivity: float = 0.90,
    n_bins: int = 10,
    ece_binning: ECEBinning = "equal_frequency",
) -> dict[int | str, dict[str, float]]:
    """
    Evaluate per-fold clinical & calibration metrics under a unified, explicit threshold protocol:
    - `"oof_other_folds"` (recommended, leak-free): for each fold `k`, lock the decision
      threshold on the pooled out-of-sample validation predictions of all OTHER folds `j != k`,
      then evaluate strictly on fold `k`. Eliminates both training-set overfitting
      (e.g., GBoost collapse) and validation-set leakage (searching threshold on fold `k`).
      Falls back to fold `k` only if fewer than 2 folds are provided.
    - `"val"` (legacy / oracle): lock threshold directly on fold `k`'s own validation predictions.
    """
    if threshold_protocol not in ("oof_other_folds", "val"):
        raise ValueError(
            f"Unknown threshold_protocol '{threshold_protocol}'. "
            "Expected 'oof_other_folds' or 'val'."
        )

    fold_keys = list(fold_predictions.keys())
    results: dict[int | str, dict[str, float]] = {}

    for k in fold_keys:
        y_k, p_k = fold_predictions[k]
        if threshold_protocol == "oof_other_folds" and len(fold_keys) >= 2:
            other_labels = np.concatenate(
                [np.asarray(fold_predictions[j][0], dtype=np.int64) for j in fold_keys if j != k]
            )
            other_probs = np.concatenate(
                [np.asarray(fold_predictions[j][1], dtype=np.float64) for j in fold_keys if j != k]
            )
            locked_thresh = find_decision_threshold(
                other_labels,
                other_probs,
                threshold_strategy=threshold_strategy,
                target_sensitivity=target_sensitivity,
            )
        else:
            locked_thresh = find_decision_threshold(
                y_k,
                p_k,
                threshold_strategy=threshold_strategy,
                target_sensitivity=target_sensitivity,
            )

        results[k] = compute_clinical_and_calibration_metrics(
            y_k,
            p_k,
            threshold=locked_thresh,
            threshold_strategy=threshold_strategy,
            target_sensitivity=target_sensitivity,
            n_bins=n_bins,
            ece_binning=ece_binning,
        )

    return results
