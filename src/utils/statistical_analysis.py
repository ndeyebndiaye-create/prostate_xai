"""
Priority P1 — Confirmatory Statistical Analysis, Recalibration, AURC & Decision-Curve Analysis
(Chapter 3, Sections 3.3 & 3.8 of the thesis manuscript):

1. OOF prediction pooling (`pool_fold_predictions`)
2. Exact paired DeLong test for correlated ROC curves (`delong_paired_test`, Sun & Xu 2014)
3. Stratified patient-level Bootstrap 95% CIs (`B=2000` default) for single metrics
   and paired differences (`bootstrap_metric_ci`, `bootstrap_paired_delta_ci`)
4. Holm-Bonferroni step-down multiple-testing correction (`holm_bonferroni_correction`)
5. Post-hoc probabilistic recalibration (`fit_temperature_scaling`, `fit_logistic_recalibration`,
   `evaluate_cv_recalibration`) strictly fit out-of-fold / on inner validation splits
6. Clinical utility metrics: Balanced Accuracy, Biopsies Avoided per 100 patients,
   csPCa Missed per 100 patients, and Decision-Curve Analysis (Net Benefit, Eq. 3.3.3)
7. Selective prediction Risk-Coverage Curve & Area Under Risk-Coverage (AURC / E-AURC)
"""

from __future__ import annotations

import math
from typing import Callable, Literal

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from src.utils.calibration_metrics import (
    compute_expected_calibration_error,
    find_decision_threshold,
)

RecalibrationMethod = Literal["temperature", "logistic"]


# ---------------------------------------------------------------------------
# 1. OOF Pooling
# ---------------------------------------------------------------------------


def pool_fold_predictions(
    fold_predictions: dict[int | str, tuple[list[int] | np.ndarray, list[float] | np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate per-fold validation `(labels, probs)` into pooled patient-level OOF arrays."""
    keys = sorted(fold_predictions.keys(), key=lambda k: str(k))
    y_all = np.concatenate([np.asarray(fold_predictions[k][0], dtype=np.int64) for k in keys])
    p_all = np.concatenate([np.asarray(fold_predictions[k][1], dtype=np.float64) for k in keys])
    return y_all, p_all


# ---------------------------------------------------------------------------
# 2. Exact Fast Paired DeLong Test (Sun & Xu, 2014)
# ---------------------------------------------------------------------------


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute midranks for 1D array `x` in O(N log N) (Sun & Xu, 2014)."""
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = t
    return out


def _fast_delong_components(
    y_true: np.ndarray,
    preds_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact AUROCs and DeLong covariance matrix for `K` models evaluated on
    the SAME patient labels `y_true` (shape `[N]`), given `preds_matrix` of shape `[K, N]`.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    preds_matrix = np.asarray(preds_matrix, dtype=np.float64)
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        raise ValueError(f"DeLong test requires >=2 positives and >=2 negatives, got m={m}, n={n}")

    k = preds_matrix.shape[0]
    pos_preds = preds_matrix[:, pos_mask]  # [K, m]
    neg_preds = preds_matrix[:, neg_mask]  # [K, n]
    all_preds = np.concatenate([pos_preds, neg_preds], axis=1)  # [K, m+n]

    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(all_preds[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n  # structural components for positives [K, m]
    v10 = 1.0 - (tz[:, m:] - ty) / m  # structural components for negatives [K, n]

    sx = np.cov(v01, ddof=1) if k > 1 else np.array([[np.var(v01[0], ddof=1)]])
    sy = np.cov(v10, ddof=1) if k > 1 else np.array([[np.var(v10[0], ddof=1)]])
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_paired_test(
    y_true: list[int] | np.ndarray,
    probs_a: list[float] | np.ndarray,
    probs_b: list[float] | np.ndarray,
) -> dict[str, float]:
    """
    Two-sided paired DeLong test comparing AUROC(probs_a) vs AUROC(probs_b)
    on identical patient labels `y_true`.

    Returns dict with:
    `auroc_a`, `auroc_b`, `delta_auroc` (A - B), `se_diff`, `ci95_low`, `ci95_high`,
    `z_stat`, `p_value`, `se_a`, `se_b`.
    """
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    if not (len(y) == len(pa) == len(pb)):
        raise ValueError("y_true, probs_a, and probs_b must have the same length.")

    aucs, cov = _fast_delong_components(y, np.vstack([pa, pb]))
    auc_a, auc_b = float(aucs[0]), float(aucs[1])
    delta = auc_a - auc_b
    var_diff = float(max(0.0, cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]))
    se_diff = math.sqrt(var_diff)
    if se_diff < 1e-12:
        z_stat = 0.0
        p_value = 1.0
    else:
        z_stat = delta / se_diff
        p_value = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))

    z_975 = 1.959963984540054
    return {
        "auroc_a": auc_a,
        "auroc_b": auc_b,
        "delta_auroc": delta,
        "se_a": math.sqrt(max(0.0, float(cov[0, 0]))),
        "se_b": math.sqrt(max(0.0, float(cov[1, 1]))),
        "se_diff": se_diff,
        "ci95_low": delta - z_975 * se_diff,
        "ci95_high": delta + z_975 * se_diff,
        "z_stat": z_stat,
        "p_value": p_value,
    }


# ---------------------------------------------------------------------------
# 3. Stratified Patient-Level Bootstrap CIs (B=2000)
# ---------------------------------------------------------------------------


def bootstrap_metric_ci(
    y_true: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """
    Stratified patient-level percentile bootstrap CI preserving class counts
    on every resample (Chapter 3, Section 3.3.3: B=2000).
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    point = float(metric_fn(y, p))

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)

    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        boot_vals[b] = float(metric_fn(y[idx], p[idx]))

    lo = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "estimate": point,
        "ci_low": lo,
        "ci_high": hi,
        "boot_se": float(np.std(boot_vals, ddof=1)),
    }


def bootstrap_paired_delta_ci(
    y_true: list[int] | np.ndarray,
    probs_a: list[float] | np.ndarray,
    probs_b: list[float] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = roc_auc_score,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """
    Paired stratified patient-level bootstrap for `metric(A) - metric(B)`.
    Both models are resampled on the EXACT same patient indices per replicate.
    """
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    delta_point = float(metric_fn(y, pa) - metric_fn(y, pb))

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)

    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        deltas[b] = float(metric_fn(y[idx], pa[idx]) - metric_fn(y[idx], pb[idx]))

    lo = float(np.percentile(deltas, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value testing H0: delta = 0
    p_pos = float(np.mean(deltas <= 0.0))
    p_neg = float(np.mean(deltas >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "delta": delta_point,
        "ci_low": lo,
        "ci_high": hi,
        "boot_se": float(np.std(deltas, ddof=1)),
        "p_boot": p_two_sided,
    }


# ---------------------------------------------------------------------------
# 4. Holm-Bonferroni Multiple Testing Correction
# ---------------------------------------------------------------------------


def holm_bonferroni_correction(p_values: list[float] | np.ndarray) -> list[float]:
    """
    Step-down Holm-Bonferroni family-wise error rate correction.
    Preserves the original order of `p_values`.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj_sorted[rank] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return [float(x) for x in adj]


# ---------------------------------------------------------------------------
# 5. Post-Hoc Probabilistic Recalibration (Temperature & 2-Param Logistic)
# ---------------------------------------------------------------------------


def _probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _binary_nll(y_true: np.ndarray, logits: np.ndarray) -> float:
    # Stable binary cross-entropy from logits: log(1 + exp(z)) - y*z
    z = np.clip(logits, -40.0, 40.0)
    loss = np.logaddexp(0.0, z) - y_true * z
    return float(np.mean(loss))


def fit_temperature_scaling(
    labels: list[int] | np.ndarray,
    probs_or_logits: list[float] | np.ndarray,
    from_logits: bool = False,
) -> float:
    """
    Fit 1-parameter Temperature Scaling `T > 0` minimizing NLL of `sigmoid(z / T)`
    strictly on calibration / inner-validation data (Thesis Chapter 3, p. 28–29).
    """
    y = np.asarray(labels, dtype=np.float64)
    z = (
        np.asarray(probs_or_logits, dtype=np.float64)
        if from_logits
        else _probs_to_logits(np.asarray(probs_or_logits, dtype=np.float64))
    )
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 1.0

    def _obj(log_t: float) -> float:
        t = math.exp(log_t)
        return _binary_nll(y, z / t)

    res = minimize_scalar(_obj, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
    return float(math.exp(res.x))


def apply_temperature_scaling(
    probs_or_logits: list[float] | np.ndarray,
    temperature: float,
    from_logits: bool = False,
) -> np.ndarray:
    z = (
        np.asarray(probs_or_logits, dtype=np.float64)
        if from_logits
        else _probs_to_logits(np.asarray(probs_or_logits, dtype=np.float64))
    )
    return _sigmoid(z / max(float(temperature), 1e-6))


def fit_logistic_recalibration(
    labels: list[int] | np.ndarray,
    probs_or_logits: list[float] | np.ndarray,
    from_logits: bool = False,
    l2_reg: float = 1e-4,
) -> tuple[float, float]:
    """
    Fit 2-parameter Logistic / Platt recalibration `sigmoid(a * z + b)`
    minimizing NLL (Thesis Chapter 3, p. 28–29).
    Enforces `a > 0` (monotonic rank-preserving recalibration).
    """
    y = np.asarray(labels, dtype=np.float64)
    z = (
        np.asarray(probs_or_logits, dtype=np.float64)
        if from_logits
        else _probs_to_logits(np.asarray(probs_or_logits, dtype=np.float64))
    )
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 1.0, 0.0

    def _obj(params: np.ndarray) -> float:
        log_a, b = float(params[0]), float(params[1])
        a = math.exp(log_a)
        reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
        return _binary_nll(y, a * z + b) + reg

    res = minimize(
        _obj,
        x0=np.array([0.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(math.log(0.05), math.log(20.0)), (-10.0, 10.0)],
    )
    a_opt = float(math.exp(res.x[0]))
    b_opt = float(res.x[1])
    return a_opt, b_opt


def apply_logistic_recalibration(
    probs_or_logits: list[float] | np.ndarray,
    slope: float,
    intercept: float,
    from_logits: bool = False,
) -> np.ndarray:
    z = (
        np.asarray(probs_or_logits, dtype=np.float64)
        if from_logits
        else _probs_to_logits(np.asarray(probs_or_logits, dtype=np.float64))
    )
    return _sigmoid(float(slope) * z + float(intercept))


def evaluate_cv_recalibration(
    fold_predictions: dict[int | str, tuple[list[int] | np.ndarray, list[float] | np.ndarray]],
    method: RecalibrationMethod = "temperature",
    n_bins: int = 10,
) -> dict[str, object]:
    """
    Strict leak-free out-of-fold recalibration across CV folds:
    for each fold `k`, fit recalibrator ONLY on pooled folds `j != k`,
    apply to fold `k`, and return recalibrated fold predictions + pooled summary metrics.
    """
    keys = sorted(fold_predictions.keys(), key=lambda k: str(k))
    recal_folds: dict[int | str, tuple[np.ndarray, np.ndarray]] = {}
    fitted_params: list[tuple[float, ...]] = []

    for k in keys:
        y_k = np.asarray(fold_predictions[k][0], dtype=np.int64)
        p_k = np.asarray(fold_predictions[k][1], dtype=np.float64)
        if len(keys) >= 2:
            y_cal = np.concatenate(
                [np.asarray(fold_predictions[j][0], dtype=np.int64) for j in keys if j != k]
            )
            p_cal = np.concatenate(
                [np.asarray(fold_predictions[j][1], dtype=np.float64) for j in keys if j != k]
            )
        else:
            y_cal, p_cal = y_k, p_k

        if method == "temperature":
            t = fit_temperature_scaling(y_cal, p_cal)
            p_recal = apply_temperature_scaling(p_k, t)
            fitted_params.append((t,))
        elif method == "logistic":
            a, b = fit_logistic_recalibration(y_cal, p_cal)
            p_recal = apply_logistic_recalibration(p_k, a, b)
            fitted_params.append((a, b))
        else:
            raise ValueError(f"Unknown recalibration method '{method}'.")

        recal_folds[k] = (y_k, p_recal)

    y_raw, p_raw = pool_fold_predictions(fold_predictions)
    y_rec, p_rec = pool_fold_predictions(recal_folds)

    return {
        "method": method,
        "recalibrated_folds": recal_folds,
        "fitted_params": fitted_params,
        "auroc_before": float(roc_auc_score(y_raw, p_raw)),
        "auroc_after": float(roc_auc_score(y_rec, p_rec)),
        "brier_before": float(brier_score_loss(y_raw, np.clip(p_raw, 0.0, 1.0))),
        "brier_after": float(brier_score_loss(y_rec, np.clip(p_rec, 0.0, 1.0))),
        "ece_eqfreq_before": compute_expected_calibration_error(
            y_raw, p_raw, n_bins=n_bins, binning="equal_frequency"
        ),
        "ece_eqfreq_after": compute_expected_calibration_error(
            y_rec, p_rec, n_bins=n_bins, binning="equal_frequency"
        ),
        "ece_eqwidth_before": compute_expected_calibration_error(
            y_raw, p_raw, n_bins=n_bins, binning="equal_width"
        ),
        "ece_eqwidth_after": compute_expected_calibration_error(
            y_rec, p_rec, n_bins=n_bins, binning="equal_width"
        ),
    }


# ---------------------------------------------------------------------------
# 6. Clinical Utility & Decision-Curve Analysis (Thesis Eq. 3.3.3)
# ---------------------------------------------------------------------------


def compute_clinical_utility_metrics(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    threshold: float | None = None,
    threshold_strategy: str = "sens90",
    target_sensitivity: float = 0.90,
) -> dict[str, float]:
    """
    Compute clinical decision-impact metrics at an operating threshold:
    - `balanced_accuracy`
    - `biopsies_avoided_per_100` (predicted negative rate = 100 * (TN + FN) / N)
    - `true_unnecessary_biopsies_avoided_per_100` (100 * TN / N)
    - `cspca_missed_per_100` (100 * FN / N)
    - `auprc`
    """
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {
            "balanced_accuracy": 0.0,
            "biopsies_avoided_per_100": 0.0,
            "true_unnecessary_biopsies_avoided_per_100": 0.0,
            "cspca_missed_per_100": 0.0,
            "auprc": 0.0,
        }

    if threshold is None:
        threshold = find_decision_threshold(
            y, p, threshold_strategy=threshold_strategy, target_sensitivity=target_sensitivity
        )
    preds = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn + 1e-8))
    spec = float(tn / (tn + fp + 1e-8))
    auprc = (
        float(average_precision_score(y, p))
        if len(np.unique(y)) >= 2
        else float(np.mean(y))
    )
    return {
        "threshold": float(threshold),
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": 0.5 * (sens + spec),
        "biopsies_avoided_per_100": 100.0 * float(tn + fn) / n,
        "true_unnecessary_biopsies_avoided_per_100": 100.0 * float(tn) / n,
        "cspca_missed_per_100": 100.0 * float(fn) / n,
        "auprc": auprc,
    }


def compute_decision_curve(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    thresholds: list[float] | np.ndarray | None = None,
) -> list[dict[str, float]]:
    """
    Decision-Curve Analysis (Vickers & Elkin, 2006; Thesis Eq. 3.3.3):
        NB(p_t) = TP / N - (FP / N) * (p_t / (1 - p_t))
        NB_all(p_t) = prevalence - (1 - prevalence) * (p_t / (1 - p_t))
        NRI(p_t) = 100 * (NB(p_t) - NB_all(p_t)) / (p_t / (1 - p_t))
    """
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    if thresholds is None:
        thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]

    prevalence = float(np.mean(y)) if n > 0 else 0.0
    curve: list[dict[str, float]] = []
    for pt in thresholds:
        pt_f = float(pt)
        if not (0.0 < pt_f < 1.0):
            raise ValueError(f"DCA threshold must be in (0, 1), got {pt_f}")
        odds = pt_f / (1.0 - pt_f)
        preds = (p >= pt_f).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
        nb_model = (tp / n) - (fp / n) * odds if n > 0 else 0.0
        nb_all = prevalence - (1.0 - prevalence) * odds
        net_biopsies_avoided_per_100 = 100.0 * (nb_model - nb_all) / odds
        curve.append(
            {
                "threshold_pt": pt_f,
                "net_benefit_model": float(nb_model),
                "net_benefit_treat_all": float(nb_all),
                "net_benefit_treat_none": 0.0,
                "delta_nb_vs_all": float(nb_model - nb_all),
                "net_biopsies_avoided_per_100": float(net_biopsies_avoided_per_100),
            }
        )
    return curve


# ---------------------------------------------------------------------------
# 7. Risk-Coverage Curve & Area Under Risk-Coverage (AURC / E-AURC)
# ---------------------------------------------------------------------------


def compute_risk_coverage_and_aurc(
    labels: list[int] | np.ndarray,
    probs: list[float] | np.ndarray,
    uncertainty: list[float] | np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, object]:
    """
    Compute the selective misclassification risk-coverage curve, AURC, and Excess-AURC
    (Geifman & El-Yaniv, 2017; Thesis Appendix A.1).

    If `uncertainty` is omitted, uses binary predictive entropy `H(p)` as the
    uncertainty ranking score (higher entropy = abstained first).
    """
    y = np.asarray(labels, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n = len(y)
    if n == 0:
        return {
            "aurc": 0.0,
            "e_aurc": 0.0,
            "full_risk": 0.0,
            "coverages": np.array([]),
            "risks": np.array([]),
        }

    if uncertainty is None:
        unc = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    else:
        unc = np.asarray(uncertainty, dtype=np.float64)

    preds = (p >= threshold).astype(np.int64)
    errors = (preds != y).astype(np.float64)

    # Sort by ascending uncertainty (most confident retained first)
    order = np.argsort(unc, kind="mergesort")
    sorted_errors = errors[order]
    k = np.arange(1, n + 1, dtype=np.float64)
    coverages = k / n
    risks = np.cumsum(sorted_errors) / k
    aurc = float(np.mean(risks))

    # Oracle AURC: sort errors ascending (0s first, 1s last)
    oracle_errors = np.sort(errors)
    oracle_risks = np.cumsum(oracle_errors) / k
    oracle_aurc = float(np.mean(oracle_risks))

    return {
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "e_aurc": float(aurc - oracle_aurc),
        "full_risk": float(np.mean(errors)),
        "coverages": coverages,
        "risks": risks,
    }
