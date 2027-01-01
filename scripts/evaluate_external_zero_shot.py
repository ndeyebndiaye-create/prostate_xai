"""
Zero-Shot External Validation Runner (TCIA / Senegalese Cohort).

Loads the strictly frozen PI-CAI package (`results/freeze_package_auxseg_v1.json`)
and the 5-fold frozen `AuxLesionSegHead3D` checkpoints, performs ZERO retraining
and ZERO refitting of standardization/recalibration/thresholds on the external cohort,
and outputs:
  - Per-patient external predictions CSV
  - Summary metrics (AUROC [95% CI], AUPRC, OP1/OP2 Sensitivity/Specificity/PPV/NPV/F1,
    ECE raw & frozen-recalibrated, Brier, AURC, DCA Net Benefit)
  - Exact paired DeLong test (`Fusion AuxSeg 3D + Clinical` vs `M0 LogReg`) on external cohort.

Expected external manifest CSV columns:
  patient_id, t2w_path, adc_path, hbv_path, patient_age, psa, psad, prostate_volume, label
  (where `label` is 0 for ISUP < 2, 1 for ISUP >= 2; `psad` can be blank and will be derived).

Usage:
    python3 -m scripts.evaluate_external_zero_shot \
      --manifest /path/to/tcia_manifest.csv \
      --cohort_name tcia_prostate_mri_us_biopsy \
      --freeze_package results/freeze_package_auxseg_v1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.data.preprocessing import load_and_normalize_volume
from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.utils.calibration_metrics import (
    compute_clinical_and_calibration_metrics,
    compute_expected_calibration_error,
)
from src.utils.statistical_analysis import (
    apply_logistic_recalibration,
    bootstrap_metric_ci,
    compute_clinical_utility_metrics,
    compute_decision_curve,
    compute_risk_coverage_and_aurc,
    delong_paired_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def transform_external_clinical(df: pd.DataFrame, clin_cfg: dict) -> np.ndarray:
    """Apply frozen PI-CAI medians, mean, and std WITHOUT refitting on external data."""
    eps = float(clin_cfg["log_psa_eps"])
    medians = np.asarray(clin_cfg["imputation_medians"], dtype=np.float64)
    mean_v = np.asarray(clin_cfg["mean"], dtype=np.float64)
    std_v = np.asarray(clin_cfg["std"], dtype=np.float64)

    age = pd.to_numeric(df.get("patient_age"), errors="coerce")
    age = age.where((age >= 18.0) & (age <= 110.0), np.nan)
    psa = pd.to_numeric(df.get("psa"), errors="coerce")
    psa = psa.where(psa > 0.0, np.nan)
    vol = pd.to_numeric(df.get("prostate_volume"), errors="coerce")
    vol = vol.where(vol > 0.0, np.nan)
    psad = pd.to_numeric(df.get("psad"), errors="coerce")
    psad = psad.where(psad > 0.0, np.nan).fillna(psa / vol)
    log_psa = np.log(psa + eps)

    raw = np.column_stack(
        [
            age.to_numpy(dtype=np.float64),
            log_psa.to_numpy(dtype=np.float64),
            psad.to_numpy(dtype=np.float64),
            vol.to_numpy(dtype=np.float64),
        ]
    )
    for col_idx in range(4):
        nan_mask = np.isnan(raw[:, col_idx])
        raw[nan_mask, col_idx] = medians[col_idx]
    return ((raw - mean_v) / std_v).astype(np.float32)


@torch.no_grad()
def run_zero_shot_external(
    manifest_csv: Path,
    cohort_name: str,
    freeze_package_path: Path,
    output_dir: Path,
    verify_hashes: bool = True,
) -> None:
    pkg = json.loads(freeze_package_path.read_text(encoding="utf-8"))
    df = pd.read_csv(manifest_csv)
    required_cols = {"patient_id", "t2w_path", "adc_path", "hbv_path", "patient_age", "psa", "prostate_volume", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"External manifest missing columns: {sorted(missing)}")

    y_true = df["label"].astype(int).to_numpy()
    X_clin = transform_external_clinical(df, pkg["clinical_standardization"])

    # 1. Frozen M0 LogReg predictions
    m0_cfg = pkg["m0_logreg_frozen"]
    m0_coef = np.asarray(m0_cfg["coef"], dtype=np.float64)
    m0_int = float(m0_cfg["intercept"])
    p_m0_raw = _sigmoid(X_clin @ m0_coef + m0_int)
    p_m0_rec = apply_logistic_recalibration(
        p_m0_raw,
        m0_cfg["recalibration_logistic"]["slope_a"],
        m0_cfg["recalibration_logistic"]["intercept_b"],
    )

    # 2. Load 5-fold frozen 3D AuxSeg models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch = pkg["model_architecture"]
    prep = pkg["preprocessing"]
    target_shape = tuple(prep["target_shape"])
    align_to_t2w = bool(prep["align_to_t2w"])
    shift_px = int(prep.get("anterior_shift_px", 0))

    models = []
    for rec in pkg["checkpoints_5fold_ensemble"]:
        ckpt_path = REPO_ROOT / rec["relative_path"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Frozen checkpoint missing: {ckpt_path}")
        if verify_hashes:
            actual_hash = _sha256(ckpt_path)
            if actual_hash != rec["sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch on {ckpt_path}: expected {rec['sha256']}, got {actual_hash}"
                )
        m = MultimodalCrossAttentionNet(
            modalities=prep["modalities"],
            init_filters=arch["init_filters"],
            encoder_dim=arch["encoder_dim"],
            fusion_dim=arch["fusion_dim"],
            num_heads=arch["num_heads"],
            num_layers=arch["num_layers"],
            ffn_dim=arch["ffn_dim"],
            dropout=arch["dropout"],
            shared_weights=arch["shared_weights"],
            use_clinical=arch["use_clinical"],
            fusion_mode=arch["fusion_mode"],
            use_gating=arch["use_gating"],
            n_classes=arch["n_classes"],
            use_aux_seg=arch["use_aux_seg"],
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models.append(m)

    # 3. 5-fold ensemble 3D MRI inference (zero-shot)
    cls_scores, max_scores, p995_scores = [], [], []
    for row in df.itertuples(index=False):
        t2w_p = Path(row.t2w_path)
        t2w_arr = load_and_normalize_volume(t2w_p, target_shape, anterior_shift_px=shift_px)
        adc_arr = load_and_normalize_volume(
            Path(row.adc_path),
            target_shape,
            reference_path=(t2w_p if align_to_t2w else None),
            anterior_shift_px=shift_px,
        )
        hbv_arr = load_and_normalize_volume(
            Path(row.hbv_path),
            target_shape,
            reference_path=(t2w_p if align_to_t2w else None),
            anterior_shift_px=shift_px,
        )
        vol = np.stack([t2w_arr, adc_arr, hbv_arr], axis=0)
        x = torch.from_numpy(vol).unsqueeze(0).to(device)

        f_cls, f_max, f_p995 = [], [], []
        for m in models:
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = m(x)
            prob = float(torch.softmax(logits.float(), dim=1)[0, 1].item())
            sp = torch.sigmoid(m.last_seg_logits.float())[0].cpu().numpy()
            f_cls.append(prob)
            f_max.append(float(sp.max()))
            f_p995.append(float(np.percentile(sp, 99.5)))
        cls_scores.append(float(np.mean(f_cls)))
        max_scores.append(float(np.mean(f_max)))
        p995_scores.append(float(np.mean(f_p995)))

    cls_arr = np.asarray(cls_scores, dtype=np.float64)
    max_arr = np.asarray(max_scores, dtype=np.float64)
    p995_arr = np.asarray(p995_scores, dtype=np.float64)

    # 4. Frozen Multimodal Meta-Fusion + Frozen Logistic Recalibration
    fus_cfg = pkg["fusion_auxseg_clinical_frozen"]
    X_meta = np.column_stack([_logit(p_m0_raw), _logit(max_arr), _logit(p995_arr), _logit(cls_arr)])
    p_fus_raw = _sigmoid(X_meta @ np.asarray(fus_cfg["coef"], dtype=np.float64) + float(fus_cfg["intercept"]))
    p_fus_rec = apply_logistic_recalibration(
        p_fus_raw,
        fus_cfg["recalibration_logistic"]["slope_a"],
        fus_cfg["recalibration_logistic"]["intercept_b"],
    )

    # 5. Save per-patient predictions & evaluate strictly at frozen PI-CAI thresholds
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(
        {
            "patient_id": df["patient_id"],
            "label": y_true,
            "m0_prob_recal": np.round(p_m0_rec, 6),
            "auxseg_p995_prob": np.round(p995_arr, 6),
            "fusion_prob_recal": np.round(p_fus_rec, 6),
        }
    )
    pred_df.to_csv(output_dir / f"external_{cohort_name}_predictions.csv", index=False)

    eval_rows = []
    for name, probs, cfg in [
        ("M0_LogReg_Frozen", p_m0_rec, m0_cfg),
        ("Fusion_AuxSeg_Clinical_Frozen", p_fus_rec, fus_cfg),
    ]:
        ci = bootstrap_metric_ci(y_true, probs, roc_auc_score, n_bootstrap=2000, seed=42)
        op1_t = float(cfg["locked_thresholds_recal"]["op1_sens90"])
        op2_t = float(cfg["locked_thresholds_recal"]["op2_youden"])
        op1 = compute_clinical_and_calibration_metrics(y_true, probs, threshold=op1_t)
        op2 = compute_clinical_and_calibration_metrics(y_true, probs, threshold=op2_t)
        util = compute_clinical_utility_metrics(y_true, probs, threshold=op1_t)
        rc = compute_risk_coverage_and_aurc(y_true, probs)
        eval_rows.append(
            {
                "cohort": cohort_name,
                "model": name,
                "n_patients": int(len(y_true)),
                "n_pos": int(y_true.sum()),
                "auroc": round(ci["estimate"], 6),
                "ci95_low": round(ci["ci_low"], 6),
                "ci95_high": round(ci["ci_high"], 6),
                "auprc": round(float(average_precision_score(y_true, probs)), 6),
                "op1_thresh_frozen": round(op1_t, 4),
                "op1_sens": round(op1["sensitivity"], 4),
                "op1_spec": round(op1["specificity"], 4),
                "op1_npv": round(op1["npv"], 4),
                "op1_biopsies_avoided_per_100": round(util["biopsies_avoided_per_100"], 2),
                "op2_sens": round(op2["sensitivity"], 4),
                "op2_spec": round(op2["specificity"], 4),
                "ece_eqfreq": round(compute_expected_calibration_error(y_true, probs, binning="equal_frequency"), 6),
                "brier": round(float(brier_score_loss(y_true, probs)), 6),
                "aurc": round(rc["aurc"], 6),
            }
        )
    summary_df = pd.DataFrame(eval_rows)
    summary_df.to_csv(output_dir / f"external_{cohort_name}_summary.csv", index=False)

    dl = delong_paired_test(y_true, p_fus_rec, p_m0_rec)
    pd.DataFrame([{"cohort": cohort_name, "comparison": "Fusion_vs_M0_LogReg", **dl}]).to_csv(
        output_dir / f"external_{cohort_name}_delong.csv", index=False
    )
    dca_rows = []
    for name, probs in [("M0_LogReg_Frozen", p_m0_rec), ("Fusion_AuxSeg_Clinical_Frozen", p_fus_rec)]:
        for r in compute_decision_curve(y_true, probs):
            dca_rows.append({"cohort": cohort_name, "model": name, **r})
    pd.DataFrame(dca_rows).to_csv(output_dir / f"external_{cohort_name}_dca.csv", index=False)

    print(f"\n=== ZERO-SHOT EXTERNAL VALIDATION: {cohort_name} (N={len(y_true)}) ===")
    print(summary_df.to_string(index=False))
    print(
        f"\nPaired DeLong (Fusion vs M0): delta={dl['delta_auroc']:+.4f} "
        f"95% CI [{dl['ci95_low']:+.4f}, {dl['ci95_high']:+.4f}], p={dl['p_value']:.5f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-shot external validation (TCIA / Senegal).")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cohort_name", type=str, required=True)
    parser.add_argument(
        "--freeze_package",
        type=Path,
        default=REPO_ROOT / "results" / "freeze_package_auxseg_v1.json",
    )
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--skip_hash_check", action="store_true", default=False)
    args = parser.parse_args()
    run_zero_shot_external(
        manifest_csv=args.manifest,
        cohort_name=args.cohort_name,
        freeze_package_path=args.freeze_package,
        output_dir=args.output_dir,
        verify_hashes=not args.skip_hash_check,
    )
