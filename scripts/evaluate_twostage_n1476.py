"""
Comprehensive Evaluation of Two-Stage Anti-Collapse on Full Public PI-CAI Cohort (N = 1,476):
1. Loads 5-fold OOF predictions for Stage 1 (`phase4_segresnet_cross_attention_hires`) and
   Stage 2 (`phase5_c7_hires_twostage`) from `checkpoints/`.
2. Trains matched clinical baselines (`M0 LogReg`, `M0 GBoost`, `ClinicalOnlyMLP`) on the
   EXACT SAME 1,476 patients and 5-fold splits (`seed=42`).
3. Computes pooled OOF Bootstrap 95% CIs (B=2000), fair `oof_other_folds` OP1/OP2 metrics,
   out-of-fold 2-param logistic recalibration, AURC, and exact paired DeLong + Holm tests.
4. Runs 5-fold Modality Ablation Stress Test (`clean`, `missing_t2w`, `missing_adc`,
   `missing_hbv`, `missing_clinical`) on `phase5_c7_hires_twostage` to measure whether
   Two-Stage broke MRI modality laziness.

Outputs:
  - results/twostage_n1476_summary.csv
  - results/twostage_n1476_delong.csv
  - results/twostage_n1476_ablation_5fold.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from scripts.train_clinical_mlp_diagnostic import train_clinical_mlp_one_fold
from src.config import DATA_ROOT
from src.data.multimodal_dataset import PicaiMultimodalDataset, fit_transform_clinical_features
from src.data.picai_paths import find_complete_patients, load_marksheet
from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.utils.calibration_metrics import (
    compute_expected_calibration_error,
    evaluate_cv_folds_with_threshold_protocol,
)
from src.utils.seed import set_seed
from src.utils.statistical_analysis import (
    bootstrap_metric_ci,
    bootstrap_paired_delta_ci,
    compute_clinical_utility_metrics,
    compute_risk_coverage_and_aurc,
    delong_paired_test,
    evaluate_cv_recalibration,
    holm_bonferroni_correction,
    pool_fold_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_ROOT = REPO_ROOT / "checkpoints"
RESULTS_DIR = REPO_ROOT / "results"
MODALITIES = ["t2w", "adc", "hbv"]


def load_deep_oof(experiment: str, n_folds: int = 5) -> dict[int, tuple[list[int], list[float]]]:
    folds: dict[int, tuple[list[int], list[float]]] = {}
    for fold in range(1, n_folds + 1):
        ckpt_path = CKPT_ROOT / experiment / f"fold_{fold}" / "best.pt"
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        labels = [int(x) for x in state["best_labels"]]
        probs = [float(x) for x in state["best_probs"]]
        folds[fold] = (labels, probs)
    return folds


def run_clinical_baselines_n1476(
    marksheet: pd.DataFrame,
    patient_ids: list[str],
    labels: list[int],
    seed: int = 42,
) -> dict[str, dict[int, tuple[list[int], list[float]]]]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out: dict[str, dict[int, tuple[list[int], list[float]]]] = {
        "clinical_logreg_n1476": {},
        "clinical_gboost_n1476": {},
        "clinical_only_mlp_n1476": {},
    }
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(patient_ids, labels), start=1):
        tr_ids = [patient_ids[i] for i in tr_idx]
        va_ids = [patient_ids[i] for i in va_idx]
        y_tr = np.array([labels[i] for i in tr_idx], dtype=np.int64)
        y_va = np.array([labels[i] for i in va_idx], dtype=np.int64)
        tr_clin, va_clin, _ = fit_transform_clinical_features(marksheet, tr_ids, va_ids)
        X_tr = np.stack([tr_clin[p] for p in tr_ids], axis=0)
        X_va = np.stack([va_clin[p] for p in va_ids], axis=0)

        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
        lr.fit(X_tr, y_tr)
        out["clinical_logreg_n1476"][fold_idx] = (
            y_va.tolist(),
            lr.predict_proba(X_va)[:, 1].tolist(),
        )

        gb = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=seed
        )
        gb.fit(X_tr, y_tr)
        out["clinical_gboost_n1476"][fold_idx] = (
            y_va.tolist(),
            gb.predict_proba(X_va)[:, 1].tolist(),
        )

        set_seed(seed + fold_idx)
        _, mlp_best_probs, _ = train_clinical_mlp_one_fold(
            X_tr, y_tr, X_va, y_va, device=device
        )
        out["clinical_only_mlp_n1476"][fold_idx] = (
            y_va.tolist(),
            [float(x) for x in mlp_best_probs],
        )
    return out


@torch.no_grad()
def evaluate_ablation_5fold(
    experiment: str,
    marksheet: pd.DataFrame,
    patient_ids: list[str],
    labels: list[int],
    seed: int = 42,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    # Token order in MultimodalCrossAttentionNet with use_clinical=True: [t2w, adc, hbv, clin]
    conditions = {
        "clean": [1.0, 1.0, 1.0, 1.0],
        "missing_t2w": [0.0, 1.0, 1.0, 1.0],
        "missing_adc": [1.0, 0.0, 1.0, 1.0],
        "missing_hbv": [1.0, 1.0, 0.0, 1.0],
        "missing_clinical": [1.0, 1.0, 1.0, 0.0],
    }

    rows: list[dict] = []
    pooled_preds: dict[str, list[float]] = {c: [] for c in conditions}
    pooled_labels: list[int] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(patient_ids, labels), start=1):
        tr_ids = [patient_ids[i] for i in tr_idx]
        va_ids = [patient_ids[i] for i in va_idx]
        _, va_clin, _ = fit_transform_clinical_features(marksheet, tr_ids, va_ids)
        va_ds = PicaiMultimodalDataset(
            DATA_ROOT,
            va_ids,
            marksheet,
            modalities=MODALITIES,
            target_shape=(128, 128, 20),
            align_to_t2w=True,
            clinical_features=va_clin,
        )
        va_loader = DataLoader(va_ds, batch_size=8, shuffle=False, num_workers=4)

        model = MultimodalCrossAttentionNet(
            modalities=MODALITIES,
            init_filters=16,
            encoder_dim=256,
            fusion_dim=128,
            num_heads=4,
            num_layers=2,
            ffn_dim=256,
            dropout=0.15,
            shared_weights=False,
            use_clinical=True,
            fusion_mode="cross_attention",
            use_gating=True,
            n_classes=2,
        ).to(device)
        ckpt_path = CKPT_ROOT / experiment / f"fold_{fold_idx}" / "best.pt"
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()

        fold_probs: dict[str, list[float]] = {c: [] for c in conditions}
        fold_labels: list[int] = []
        for batch in va_loader:
            x, clin, y = batch
            x = x.to(device)
            clin = clin.to(device, dtype=torch.float32)
            fold_labels.extend(y.numpy().tolist())
            bsz = x.size(0)
            for cond_name, mask_vals in conditions.items():
                avail = torch.tensor(mask_vals, dtype=torch.float32, device=device).unsqueeze(0).expand(bsz, -1)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(x, clin=clin, availability_mask=avail)
                probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy().tolist()
                fold_probs[cond_name].extend(probs)

        pooled_labels.extend(fold_labels)
        clean_auc = float(roc_auc_score(fold_labels, fold_probs["clean"]))
        for cond_name in conditions:
            pooled_preds[cond_name].extend(fold_probs[cond_name])
            cond_auc = float(roc_auc_score(fold_labels, fold_probs[cond_name]))
            rows.append(
                {
                    "experiment": experiment,
                    "fold": str(fold_idx),
                    "condition": cond_name,
                    "auroc_clean": round(clean_auc, 6),
                    "auroc_condition": round(cond_auc, 6),
                    "delta_drop": round(clean_auc - cond_auc, 6),
                }
            )

    # Pooled OOF summary across all 1,476 patients
    clean_oof = float(roc_auc_score(pooled_labels, pooled_preds["clean"]))
    for cond_name in conditions:
        cond_oof = float(roc_auc_score(pooled_labels, pooled_preds[cond_name]))
        fold_vals = [r["auroc_condition"] for r in rows if r["condition"] == cond_name]
        rows.append(
            {
                "experiment": experiment,
                "fold": "pooled_oof_5fold",
                "condition": cond_name,
                "auroc_clean": round(clean_oof, 6),
                "auroc_condition": round(cond_oof, 6),
                "delta_drop": round(clean_oof - cond_oof, 6),
                "fold_mean_auroc": round(float(np.mean(fold_vals)), 6),
                "fold_sd_ddof1": round(float(np.std(fold_vals, ddof=1)), 6),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    set_seed(42)
    complete_ids, _ = find_complete_patients(DATA_ROOT)
    marksheet = load_marksheet(DATA_ROOT, complete_ids=complete_ids)
    patient_ids = marksheet["patient_id"].tolist()
    labels = marksheet["label"].astype(int).tolist()
    print(f"[Eval N={len(patient_ids)}] pos={sum(labels)}, neg={len(labels)-sum(labels)}", flush=True)

    all_models: dict[str, dict[int, tuple[list[int], list[float]]]] = {}
    all_models["phase4_segresnet_cross_attention_hires"] = load_deep_oof(
        "phase4_segresnet_cross_attention_hires"
    )
    all_models["phase5_c7_hires_twostage"] = load_deep_oof("phase5_c7_hires_twostage")
    all_models.update(run_clinical_baselines_n1476(marksheet, patient_ids, labels, seed=42))

    # 1. Summary metrics per model
    summary_rows: list[dict] = []
    pooled_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mname, fold_dict in all_models.items():
        fold_aucs = [float(roc_auc_score(y, p)) for y, p in fold_dict.values()]
        y_oof, p_oof = pool_fold_predictions(fold_dict)
        pooled_cache[mname] = (y_oof, p_oof)

        ci_auc = bootstrap_metric_ci(y_oof, p_oof, roc_auc_score, n_bootstrap=2000, seed=42)
        ci_ap = bootstrap_metric_ci(y_oof, p_oof, average_precision_score, n_bootstrap=2000, seed=42)

        op1_res = evaluate_cv_folds_with_threshold_protocol(
            fold_dict, threshold_strategy="sens90", threshold_protocol="oof_other_folds"
        )
        op2_res = evaluate_cv_folds_with_threshold_protocol(
            fold_dict, threshold_strategy="youden", threshold_protocol="oof_other_folds"
        )

        # OP1 pooled utility
        y_op1, yhat_op1 = [], []
        for f in sorted(fold_dict.keys()):
            yf, pf = fold_dict[f]
            tau = op1_res[f]["threshold"]
            y_op1.extend(yf)
            yhat_op1.extend((np.asarray(pf) >= tau).astype(int).tolist())
        util = compute_clinical_utility_metrics(np.asarray(y_op1), np.asarray(yhat_op1, dtype=float), threshold=0.5)

        rec_log = evaluate_cv_recalibration(fold_dict, method="logistic")
        y_rl, p_rl = pool_fold_predictions(rec_log["recalibrated_folds"])
        rc = compute_risk_coverage_and_aurc(y_rl, p_rl)

        op1_sens = float(np.mean([op1_res[f]["sensitivity"] for f in fold_dict]))
        op1_spec = float(np.mean([op1_res[f]["specificity"] for f in fold_dict]))
        op1_f1 = float(np.mean([op1_res[f]["f1"] for f in fold_dict]))
        op2_sens = float(np.mean([op2_res[f]["sensitivity"] for f in fold_dict]))
        op2_spec = float(np.mean([op2_res[f]["specificity"] for f in fold_dict]))
        op2_f1 = float(np.mean([op2_res[f]["f1"] for f in fold_dict]))

        summary_rows.append(
            {
                "experiment": mname,
                "n_patients": len(y_oof),
                "fold_mean_auroc": round(float(np.mean(fold_aucs)), 6),
                "fold_sd_ddof1": round(float(np.std(fold_aucs, ddof=1)), 6),
                "oof_auroc": round(ci_auc["estimate"], 6),
                "auroc_ci95_low": round(ci_auc["ci_low"], 6),
                "auroc_ci95_high": round(ci_auc["ci_high"], 6),
                "oof_auprc": round(ci_ap["estimate"], 6),
                "op1_sens": round(op1_sens, 4),
                "op1_spec": round(op1_spec, 4),
                "op1_f1": round(op1_f1, 4),
                "op1_biopsies_avoided_per_100": round(util["biopsies_avoided_per_100"], 2),
                "op1_cspca_missed_per_100": round(util["cspca_missed_per_100"], 2),
                "op2_sens": round(op2_sens, 4),
                "op2_spec": round(op2_spec, 4),
                "op2_f1": round(op2_f1, 4),
                "ece_raw_eqfreq": round(compute_expected_calibration_error(y_oof, p_oof, binning="equal_frequency"), 6),
                "ece_log_eqfreq": round(rec_log["ece_eqfreq_after"], 6),
                "brier_raw": round(float(brier_score_loss(y_oof, p_oof)), 6),
                "brier_log": round(rec_log["brier_after"], 6),
                "aurc_log": round(rc["aurc"], 6),
            }
        )

    df_sum = pd.DataFrame(summary_rows).sort_values("oof_auroc", ascending=False)
    df_sum.to_csv(RESULTS_DIR / "twostage_n1476_summary.csv", index=False)

    # 2. Paired DeLong comparisons on N=1,476
    comparisons = [
        ("TwoStage_vs_Stage1_MRIOnly", "phase5_c7_hires_twostage", "phase4_segresnet_cross_attention_hires"),
        ("TwoStage_vs_M0_LogReg", "phase5_c7_hires_twostage", "clinical_logreg_n1476"),
        ("TwoStage_vs_ClinicalMLP", "phase5_c7_hires_twostage", "clinical_only_mlp_n1476"),
        ("TwoStage_vs_M0_GBoost", "phase5_c7_hires_twostage", "clinical_gboost_n1476"),
        ("ClinicalMLP_vs_M0_LogReg", "clinical_only_mlp_n1476", "clinical_logreg_n1476"),
    ]
    comp_rows = []
    for cname, ma, mb in comparisons:
        y_a, p_a = pooled_cache[ma]
        y_b, p_b = pooled_cache[mb]
        assert np.array_equal(y_a, y_b)
        dl = delong_paired_test(y_a, p_a, p_b)
        bt = bootstrap_paired_delta_ci(y_a, p_a, p_b, roc_auc_score, n_bootstrap=2000, seed=42)
        comp_rows.append(
            {
                "comparison": cname,
                "model_a": ma,
                "model_b": mb,
                "auroc_a": round(dl["auroc_a"], 6),
                "auroc_b": round(dl["auroc_b"], 6),
                "delta_auroc": round(dl["delta_auroc"], 6),
                "delong_ci95_low": round(dl["ci95_low"], 6),
                "delong_ci95_high": round(dl["ci95_high"], 6),
                "delong_z": round(dl["z_stat"], 4),
                "delong_p_raw": round(dl["p_value"], 6),
                "boot_ci95_low": round(bt["ci_low"], 6),
                "boot_ci95_high": round(bt["ci_high"], 6),
            }
        )
    df_comp = pd.DataFrame(comp_rows)
    df_comp["delong_p_holm"] = [round(x, 6) for x in holm_bonferroni_correction(df_comp["delong_p_raw"].tolist())]
    df_comp.to_csv(RESULTS_DIR / "twostage_n1476_delong.csv", index=False)

    # 3. 5-Fold Modality Ablation Stress Test on Stage 2
    df_abl = evaluate_ablation_5fold(
        "phase5_c7_hires_twostage", marksheet, patient_ids, labels, seed=42
    )
    df_abl.to_csv(RESULTS_DIR / "twostage_n1476_ablation_5fold.csv", index=False)

    print("\n=== SUMMARY (N=1,476) ===")
    print(df_sum[["experiment", "fold_mean_auroc", "fold_sd_ddof1", "oof_auroc", "op1_spec", "ece_raw_eqfreq", "ece_log_eqfreq", "aurc_log"]].to_string(index=False))
    print("\n=== PAIRED DELONG (N=1,476) ===")
    print(df_comp[["comparison", "auroc_a", "auroc_b", "delta_auroc", "delong_ci95_low", "delong_ci95_high", "delong_p_raw", "delong_p_holm"]].to_string(index=False))
    print("\n=== 5-FOLD MODALITY ABLATION (phase5_c7_hires_twostage) ===")
    print(df_abl[df_abl["fold"] == "pooled_oof_5fold"].to_string(index=False))


if __name__ == "__main__":
    main()
