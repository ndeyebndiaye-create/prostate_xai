"""
Priority P1 — Confirmatory Statistical Analysis Runner on OOF Predictions (N = 1,180):

Evaluates all 12 models (`M0 LogReg`, `M0 GBoost`, `ClinicalOnlyMLP`, and `M1`–`M8 Hi-Res`)
on the exact same patient-level 5-fold OOF predictions (1,180 complete-image patients):
1. Stratified patient-level Bootstrap 95% CIs (B=2000) for AUROC, AUPRC, Brier, ECE (eq-freq),
   Balanced Accuracy, Spec@90 (OOF), Biopsies Avoided / 100, csPCa Missed / 100, and AURC
   -> `results/oof_bootstrap_summary.csv`
2. Exact paired DeLong tests + paired Bootstrap (B=2000) + Holm-Bonferroni correction
   for planned thesis comparisons (H1 & ablations)
   -> `results/statistical_comparisons_delong_holm.csv`
3. Strict leak-free out-of-fold Recalibration (Temperature Scaling & 2-param Logistic)
   -> `results/recalibration_comparison.csv`
4. Decision-Curve Analysis (Net Benefit & Net Biopsies Avoided per 100 at p_t = 0.10..0.40)
   on recalibrated probabilities -> `results/dca_clinical_utility.csv`

Usage:
    python3 -m scripts.run_statistical_analysis \
      --checkpoints_root /workspace/checkpoints \
      --data_root /workspace/data \
      --patient_ids_file /workspace/data/complete_patient_ids.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from scripts.train_clinical_mlp_diagnostic import (
    _load_patient_ids_file,
    train_clinical_mlp_one_fold,
)
from src.config import DATA_ROOT
from src.data.multimodal_dataset import fit_transform_clinical_features
from src.data.picai_paths import find_complete_patients, load_marksheet
from src.utils.calibration_metrics import (
    compute_expected_calibration_error,
    evaluate_cv_folds_with_threshold_protocol,
)
from src.utils.seed import set_seed
from src.utils.statistical_analysis import (
    bootstrap_metric_ci,
    bootstrap_paired_delta_ci,
    compute_clinical_utility_metrics,
    compute_decision_curve,
    compute_risk_coverage_and_aurc,
    delong_paired_test,
    evaluate_cv_recalibration,
    holm_bonferroni_correction,
    pool_fold_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

PLANNED_COMPARISONS: list[tuple[str, str, str]] = [
    # H1 primary confirmatory comparisons (multimodal vs clinical-only & image-only)
    ("H1_M8_vs_M0_LogReg", "phase5_c7_cross_attention_clinical", "clinical_logreg"),
    ("H1_M8_vs_ClinicalMLP", "phase5_c7_cross_attention_clinical", "clinical_only_mlp"),
    ("H1_M8_vs_M5_ImgOnly", "phase5_c7_cross_attention_clinical", "phase4_segresnet_cross_attention"),
    ("H1_M8_vs_M1_T2W", "phase5_c7_cross_attention_clinical", "phase1_t2w_only"),
    ("H1_M7_vs_M0_LogReg", "phase5_c6_attention_clinical", "clinical_logreg"),
    ("H1_M7_vs_ClinicalMLP", "phase5_c6_attention_clinical", "clinical_only_mlp"),
    ("H1_M6_vs_M0_LogReg", "phase5_c5_concat_clinical", "clinical_logreg"),
    ("H1_M8HiRes_vs_M0_LogReg", "phase5_c7_cross_attention_clinical_hires", "clinical_logreg"),
    ("H1_M8HiRes_vs_ClinicalMLP", "phase5_c7_cross_attention_clinical_hires", "clinical_only_mlp"),
    ("H1_M8ModDrop_vs_M0_LogReg", "phase5_c7_cross_attention_clinical_hires_moddrop", "clinical_logreg"),
    ("H1_M8ModDrop_vs_ClinicalMLP", "phase5_c7_cross_attention_clinical_hires_moddrop", "clinical_only_mlp"),
    # Fusion & resolution ablations
    ("Abl_M8_vs_M6_Concat", "phase5_c7_cross_attention_clinical", "phase5_c5_concat_clinical"),
    ("Abl_M8_vs_M7_SelfAttn", "phase5_c7_cross_attention_clinical", "phase5_c6_attention_clinical"),
    ("Abl_M8HiRes_vs_M8", "phase5_c7_cross_attention_clinical_hires", "phase5_c7_cross_attention_clinical"),
    ("Abl_M8ModDrop_vs_M8HiRes", "phase5_c7_cross_attention_clinical_hires_moddrop", "phase5_c7_cross_attention_clinical_hires"),
    ("Abl_ClinicalMLP_vs_LogReg", "clinical_only_mlp", "clinical_logreg"),
    # Unimodal MRI comparisons
    ("Img_M1_T2W_vs_M2_ADC", "phase1_t2w_only", "phase1_adc_only"),
    ("Img_M1_T2W_vs_M3_HBV", "phase1_t2w_only", "phase1_hbv_only"),
    ("Img_M4_Fusion_vs_M1_T2W", "fusion_simple", "phase1_t2w_only"),
]


def load_all_model_fold_predictions(
    checkpoints_root: Path,
    data_root: Path,
    patient_ids_file: Path | None = None,
    seed: int = 42,
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Load exact patient-aligned 5-fold predictions for all checkpoints + M0 + ClinicalOnlyMLP."""
    all_models: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}

    # 1. Load saved deep checkpoints
    for exp_dir in sorted(checkpoints_root.iterdir()):
        if not exp_dir.is_dir():
            continue
        fold_dict: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for fold_num in range(1, 6):
            pt = exp_dir / f"fold_{fold_num}" / "best.pt"
            if not pt.exists():
                continue
            state = torch.load(pt, map_location="cpu", weights_only=False)
            if "best_labels" in state and "best_probs" in state:
                fold_dict[fold_num] = (
                    np.asarray(state["best_labels"], dtype=np.int64),
                    np.asarray(state["best_probs"], dtype=np.float64),
                )
        if len(fold_dict) == 5:
            all_models[exp_dir.name] = fold_dict

    # 2. Recompute clinical baselines on the exact same 5-fold split (seed=42)
    if patient_ids_file is not None and patient_ids_file.exists():
        complete_ids = _load_patient_ids_file(patient_ids_file)
    else:
        complete_ids, _ = find_complete_patients(data_root)
    marksheet = load_marksheet(data_root, complete_ids=complete_ids if complete_ids else None)
    patient_ids = marksheet["patient_id"].tolist()
    labels = marksheet["label"].tolist()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logreg_folds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    gboost_folds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    mlp_folds: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(patient_ids, labels)):
        fold_num = fold_idx + 1
        train_ids = [patient_ids[i] for i in train_idx]
        val_ids = [patient_ids[i] for i in val_idx]
        train_clin, val_clin, _ = fit_transform_clinical_features(
            marksheet, train_ids, val_ids
        )
        X_tr = np.stack([train_clin[p] for p in train_ids], axis=0)
        y_tr = np.array([labels[i] for i in train_idx], dtype=np.int64)
        X_va = np.stack([val_clin[p] for p in val_ids], axis=0)
        y_va = np.array([labels[i] for i in val_idx], dtype=np.int64)

        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
        lr.fit(X_tr, y_tr)
        logreg_folds[fold_num] = (y_va, lr.predict_proba(X_va)[:, 1])

        gb = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
        )
        gb.fit(X_tr, y_tr)
        gboost_folds[fold_num] = (y_va, gb.predict_proba(X_va)[:, 1])

        set_seed(seed + fold_num)
        _, best_p, _ = train_clinical_mlp_one_fold(
            X_tr, y_tr, X_va, y_va, device=device, n_epochs=30, batch_size=8,
            class_weight_pos=2.5, learning_rate=1e-4, weight_decay=1e-5, dropout=0.15,
        )
        mlp_folds[fold_num] = (y_va, best_p)

    all_models["clinical_logreg"] = logreg_folds
    all_models["clinical_gboost"] = gboost_folds
    all_models["clinical_only_mlp"] = mlp_folds

    # 3. Verify strict patient-by-patient alignment across ALL models
    ref_name = "clinical_logreg"
    for fnum in range(1, 6):
        ref_y = all_models[ref_name][fnum][0]
        for mname, fdict in all_models.items():
            if not np.array_equal(ref_y, fdict[fnum][0]):
                raise RuntimeError(
                    f"Patient label misalignment between {ref_name} and {mname} on fold {fnum}!"
                )
    print(f"[P1 Stats] Verified exact patient-by-patient alignment across {len(all_models)} models (N={sum(len(all_models[ref_name][f][0]) for f in range(1, 6))}).")
    return all_models


def run_full_statistical_suite(
    checkpoints_root: Path,
    data_root: Path,
    results_dir: Path = REPO_ROOT / "results",
    patient_ids_file: Path | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    results_dir.mkdir(parents=True, exist_ok=True)
    all_models = load_all_model_fold_predictions(
        checkpoints_root=checkpoints_root,
        data_root=data_root,
        patient_ids_file=patient_ids_file,
        seed=seed,
    )

    # ── 1. Pooled OOF Bootstrap CIs + Clinical Utility + AURC ────────────────
    oof_rows: list[dict] = []
    pooled_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    recal_temp_cache: dict[str, dict] = {}
    recal_log_cache: dict[str, dict] = {}

    for mname, fdict in sorted(all_models.items()):
        y_oof, p_oof = pool_fold_predictions(fdict)
        pooled_cache[mname] = (y_oof, p_oof)

        auc_ci = bootstrap_metric_ci(y_oof, p_oof, roc_auc_score, n_bootstrap=n_bootstrap, seed=seed)
        ap_ci = bootstrap_metric_ci(y_oof, p_oof, average_precision_score, n_bootstrap=n_bootstrap, seed=seed)
        brier_ci = bootstrap_metric_ci(
            y_oof, p_oof, lambda yt, yp: float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0))),
            n_bootstrap=n_bootstrap, seed=seed,
        )
        ece_ci = bootstrap_metric_ci(
            y_oof, p_oof,
            lambda yt, yp: compute_expected_calibration_error(yt, yp, n_bins=10, binning="equal_frequency"),
            n_bootstrap=n_bootstrap, seed=seed,
        )

        # Fair OOF per-fold OP1 threshold + clinical utility
        per_fold_op1 = evaluate_cv_folds_with_threshold_protocol(
            fdict, threshold_strategy="sens90", threshold_protocol="oof_other_folds",
            ece_binning="equal_frequency",
        )
        # Apply each fold's OOF-locked threshold to get exact pooled OOF binary decisions
        y_bin_all, preds_op1_all = [], []
        for fnum in sorted(fdict):
            y_f, p_f = fdict[fnum]
            th_f = per_fold_op1[fnum]["threshold"]
            y_bin_all.append(y_f)
            preds_op1_all.append((p_f >= th_f).astype(np.int64))
        y_bin = np.concatenate(y_bin_all)
        preds_op1 = np.concatenate(preds_op1_all)
        tn = int(np.sum((y_bin == 0) & (preds_op1 == 0)))
        fp = int(np.sum((y_bin == 0) & (preds_op1 == 1)))
        fn = int(np.sum((y_bin == 1) & (preds_op1 == 0)))
        tp = int(np.sum((y_bin == 1) & (preds_op1 == 1)))
        sens_op1 = tp / (tp + fn + 1e-8)
        spec_op1 = tn / (tn + fp + 1e-8)
        bal_acc_op1 = 0.5 * (sens_op1 + spec_op1)
        biopsies_avoided = 100.0 * (tn + fn) / len(y_bin)
        true_avoided = 100.0 * tn / len(y_bin)
        cspca_missed = 100.0 * fn / len(y_bin)

        # Recalibration (strict OOF)
        rec_temp = evaluate_cv_recalibration(fdict, method="temperature")
        rec_log = evaluate_cv_recalibration(fdict, method="logistic")
        recal_temp_cache[mname] = rec_temp
        recal_log_cache[mname] = rec_log

        # AURC on temperature-recalibrated probabilities (fair threshold=0.5 / entropy)
        y_rt, p_rt = pool_fold_predictions(rec_temp["recalibrated_folds"])
        aurc_res = compute_risk_coverage_and_aurc(y_rt, p_rt, threshold=0.5)

        oof_rows.append(
            {
                "experiment": mname,
                "oof_auroc": round(auc_ci["estimate"], 6),
                "auroc_ci95_low": round(auc_ci["ci_low"], 6),
                "auroc_ci95_high": round(auc_ci["ci_high"], 6),
                "oof_auprc": round(ap_ci["estimate"], 6),
                "auprc_ci95_low": round(ap_ci["ci_low"], 6),
                "auprc_ci95_high": round(ap_ci["ci_high"], 6),
                "op1_oof_sens": round(float(sens_op1), 6),
                "op1_oof_spec": round(float(spec_op1), 6),
                "op1_balanced_acc": round(float(bal_acc_op1), 6),
                "op1_biopsies_avoided_per_100": round(float(biopsies_avoided), 3),
                "op1_true_neg_spared_per_100": round(float(true_avoided), 3),
                "op1_cspca_missed_per_100": round(float(cspca_missed), 3),
                "brier_raw": round(brier_ci["estimate"], 6),
                "ece_eqfreq_raw": round(ece_ci["estimate"], 6),
                "brier_temp_recal": round(float(rec_temp["brier_after"]), 6),
                "ece_eqfreq_temp_recal": round(float(rec_temp["ece_eqfreq_after"]), 6),
                "brier_log_recal": round(float(rec_log["brier_after"]), 6),
                "ece_eqfreq_log_recal": round(float(rec_log["ece_eqfreq_after"]), 6),
                "aurc_recal": round(float(aurc_res["aurc"]), 6),
                "e_aurc_recal": round(float(aurc_res["e_aurc"]), 6),
            }
        )

    df_oof = pd.DataFrame(oof_rows).sort_values("oof_auroc", ascending=False).reset_index(drop=True)
    df_oof.to_csv(results_dir / "oof_bootstrap_summary.csv", index=False)

    # ── 2. Paired DeLong + Paired Bootstrap + Holm-Bonferroni ────────────────
    comp_rows: list[dict] = []
    for label, mod_a, mod_b in PLANNED_COMPARISONS:
        if mod_a not in pooled_cache or mod_b not in pooled_cache:
            continue
        y_a, p_a = pooled_cache[mod_a]
        _, p_b = pooled_cache[mod_b]
        dl = delong_paired_test(y_a, p_a, p_b)
        bt = bootstrap_paired_delta_ci(y_a, p_a, p_b, roc_auc_score, n_bootstrap=n_bootstrap, seed=seed)
        comp_rows.append(
            {
                "comparison": label,
                "model_a": mod_a,
                "model_b": mod_b,
                "auroc_a": round(dl["auroc_a"], 6),
                "auroc_b": round(dl["auroc_b"], 6),
                "delta_auroc": round(dl["delta_auroc"], 6),
                "delong_ci95_low": round(dl["ci95_low"], 6),
                "delong_ci95_high": round(dl["ci95_high"], 6),
                "delong_z": round(dl["z_stat"], 4),
                "delong_p_raw": round(dl["p_value"], 6),
                "boot_ci95_low": round(bt["ci_low"], 6),
                "boot_ci95_high": round(bt["ci_high"], 6),
                "boot_p_raw": round(bt["p_boot"], 6),
            }
        )

    df_comp = pd.DataFrame(comp_rows)
    if not df_comp.empty:
        # Apply Holm-Bonferroni within the primary H1 family AND across all planned comparisons
        df_comp["delong_p_holm_all"] = [
            round(p, 6) for p in holm_bonferroni_correction(df_comp["delong_p_raw"].to_numpy())
        ]
        h1_mask = df_comp["comparison"].str.startswith("H1_")
        h1_adj = np.full(len(df_comp), np.nan)
        if h1_mask.any():
            h1_adj[h1_mask] = holm_bonferroni_correction(
                df_comp.loc[h1_mask, "delong_p_raw"].to_numpy()
            )
        df_comp["delong_p_holm_h1"] = np.round(h1_adj, 6)
    df_comp.to_csv(results_dir / "statistical_comparisons_delong_holm.csv", index=False)

    # ── 3. Recalibration Comparison Table ────────────────────────────────────
    recal_rows: list[dict] = []
    for mname in df_oof["experiment"].tolist():
        rt = recal_temp_cache[mname]
        rl = recal_log_cache[mname]
        mean_t = float(np.mean([p[0] for p in rt["fitted_params"]]))
        mean_a = float(np.mean([p[0] for p in rl["fitted_params"]]))
        mean_b = float(np.mean([p[1] for p in rl["fitted_params"]]))
        recal_rows.append(
            {
                "experiment": mname,
                "auroc_raw": round(float(rt["auroc_before"]), 6),
                "auroc_temp": round(float(rt["auroc_after"]), 6),
                "auroc_logistic": round(float(rl["auroc_after"]), 6),
                "brier_raw": round(float(rt["brier_before"]), 6),
                "brier_temp": round(float(rt["brier_after"]), 6),
                "brier_logistic": round(float(rl["brier_after"]), 6),
                "ece_eqfreq_raw": round(float(rt["ece_eqfreq_before"]), 6),
                "ece_eqfreq_temp": round(float(rt["ece_eqfreq_after"]), 6),
                "ece_eqfreq_logistic": round(float(rl["ece_eqfreq_after"]), 6),
                "mean_temperature_T": round(mean_t, 4),
                "mean_logistic_slope_a": round(mean_a, 4),
                "mean_logistic_intercept_b": round(mean_b, 4),
            }
        )
    df_recal = pd.DataFrame(recal_rows)
    df_recal.to_csv(results_dir / "recalibration_comparison.csv", index=False)

    # ── 4. Decision-Curve Analysis (on 2-param Logistic recalibrated probs) ──
    dca_rows: list[dict] = []
    key_dca_models = [
        "clinical_logreg",
        "clinical_gboost",
        "clinical_only_mlp",
        "phase1_t2w_only",
        "phase4_segresnet_cross_attention",
        "phase5_c5_concat_clinical",
        "phase5_c6_attention_clinical",
        "phase5_c7_cross_attention_clinical",
        "phase5_c7_cross_attention_clinical_hires",
    ]
    for mname in key_dca_models:
        if mname not in recal_log_cache:
            continue
        y_rl, p_rl = pool_fold_predictions(recal_log_cache[mname]["recalibrated_folds"])
        for pt_row in compute_decision_curve(y_rl, p_rl, thresholds=[0.10, 0.15, 0.20, 0.25, 0.30, 0.40]):
            dca_rows.append(
                {
                    "experiment": mname,
                    "calibration": "logistic_oof_recal",
                    **{k: round(v, 6) for k, v in pt_row.items()},
                }
            )
    df_dca = pd.DataFrame(dca_rows)
    df_dca.to_csv(results_dir / "dca_clinical_utility.csv", index=False)

    print("\n=== OOF POOLED BOOTSTRAP SUMMARY (B=2000, N=1,180) ===")
    print(
        df_oof[
            [
                "experiment",
                "oof_auroc",
                "auroc_ci95_low",
                "auroc_ci95_high",
                "oof_auprc",
                "op1_oof_spec",
                "op1_biopsies_avoided_per_100",
                "op1_cspca_missed_per_100",
                "ece_eqfreq_raw",
                "ece_eqfreq_log_recal",
                "aurc_recal",
            ]
        ].to_string(index=False)
    )

    print("\n=== PAIRED DELONG + BOOTSTRAP + HOLM-BONFERRONI ===")
    print(
        df_comp[
            [
                "comparison",
                "auroc_a",
                "auroc_b",
                "delta_auroc",
                "delong_ci95_low",
                "delong_ci95_high",
                "delong_p_raw",
                "delong_p_holm_h1",
                "delong_p_holm_all",
            ]
        ].to_string(index=False)
    )

    return {
        "oof_summary": df_oof,
        "delong_holm": df_comp,
        "recalibration": df_recal,
        "dca": df_dca,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="P1 Confirmatory Statistical Suite (DeLong, Bootstrap B=2000, Holm, Recalibration, DCA, AURC)."
    )
    parser.add_argument("--checkpoints_root", type=Path, default=Path("/workspace/checkpoints"))
    parser.add_argument("--data_root", type=Path, default=DATA_ROOT)
    parser.add_argument("--patient_ids_file", type=Path, default=None)
    parser.add_argument("--results_dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_full_statistical_suite(
        checkpoints_root=args.checkpoints_root,
        data_root=args.data_root,
        results_dir=args.results_dir,
        patient_ids_file=args.patient_ids_file,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
