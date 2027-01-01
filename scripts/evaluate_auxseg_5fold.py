"""
Evaluate 5-Fold Stage 1 AuxSeg (`phase4_segresnet_hires_auxseg`, N = 1,476):
1. Per-fold & pooled OOF AUROC for:
   - Global classification head (`cls_prob`)
   - Focal 3D lesion detection score (`max_seg_prob` & `p995_seg_prob`)
2. 3D Lesion Dice (@0.5) on all positive cases with masks across all 5 folds.
3. Leak-free OOF Multimodal Fusion (`AuxSeg focal MRI score + 4 clinical vars`)
   versus `M0 LogReg` alone via exact paired DeLong test + Holm-Bonferroni!

Outputs:
  - results/auxseg_n1476_5fold_summary.csv
  - results/auxseg_n1476_delong.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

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


def _logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


@torch.no_grad()
def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    complete_ids, _ = find_complete_patients(DATA_ROOT)
    marksheet = load_marksheet(DATA_ROOT, complete_ids=complete_ids)
    pids = marksheet["patient_id"].tolist()
    labels = marksheet["label"].astype(int).tolist()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    folds_cls: dict[int, tuple[list[int], list[float]]] = {}
    folds_maxseg: dict[int, tuple[list[int], list[float]]] = {}
    folds_p995seg: dict[int, tuple[list[int], list[float]]] = {}
    folds_stage1_no_seg: dict[int, tuple[list[int], list[float]]] = {}
    folds_m0_logreg: dict[int, tuple[list[int], list[float]]] = {}
    folds_clin_X: dict[int, np.ndarray] = {}

    fold_dices: list[dict] = []
    all_pos_dices: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(pids, labels), start=1):
        tr_ids = [pids[i] for i in tr_idx]
        va_ids = [pids[i] for i in va_idx]
        y_tr = np.array([labels[i] for i in tr_idx], dtype=np.int64)
        y_va = np.array([labels[i] for i in va_idx], dtype=np.int64)

        tr_clin, va_clin, _ = fit_transform_clinical_features(marksheet, tr_ids, va_ids)
        X_tr = np.stack([tr_clin[p] for p in tr_ids], axis=0)
        X_va = np.stack([va_clin[p] for p in va_ids], axis=0)
        folds_clin_X[fold_idx] = X_va

        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        lr.fit(X_tr, y_tr)
        folds_m0_logreg[fold_idx] = (y_va.tolist(), lr.predict_proba(X_va)[:, 1].tolist())

        # Load baseline Stage 1 (no aux_seg) OOF from checkpoint
        ckpt_noseg = torch.load(
            CKPT_ROOT / "phase4_segresnet_cross_attention_hires" / f"fold_{fold_idx}" / "best.pt",
            map_location="cpu",
            weights_only=False,
        )
        folds_stage1_no_seg[fold_idx] = (
            [int(x) for x in ckpt_noseg["best_labels"]],
            [float(x) for x in ckpt_noseg["best_probs"]],
        )

        # Evaluate Stage 1 AuxSeg
        ds = PicaiMultimodalDataset(
            DATA_ROOT,
            va_ids,
            marksheet,
            modalities=MODALITIES,
            target_shape=(128, 128, 20),
            align_to_t2w=True,
            return_lesion_mask=True,
        )
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)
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
            use_clinical=False,
            fusion_mode="cross_attention",
            use_gating=True,
            n_classes=2,
            use_aux_seg=True,
        ).to(device)
        ckpt_path = CKPT_ROOT / "phase4_segresnet_hires_auxseg" / f"fold_{fold_idx}" / "best.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        y_f, cls_p, max_p, p995_p, dices_f = [], [], [], [], []
        for x, y, m in loader:
            x = x.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            seg_probs = torch.sigmoid(model.last_seg_logits.float()).cpu().numpy()
            y_f.extend(y.numpy().tolist())
            cls_p.extend(probs.tolist())
            for i in range(len(y)):
                sp = seg_probs[i]
                max_p.append(float(sp.max()))
                p995_p.append(float(np.percentile(sp, 99.5)))
                if int(y[i]) == 1 and m[i].sum() > 0:
                    pred_bin = (sp >= 0.5).astype(np.float32)
                    gt = m[i].numpy()
                    inter = (pred_bin * gt).sum()
                    dice = float((2.0 * inter) / (pred_bin.sum() + gt.sum() + 1e-8))
                    dices_f.append(dice)
                    all_pos_dices.append(dice)

        folds_cls[fold_idx] = (y_f, cls_p)
        folds_maxseg[fold_idx] = (y_f, max_p)
        folds_p995seg[fold_idx] = (y_f, p995_p)
        fold_dices.append(
            {
                "fold": fold_idx,
                "cls_auroc": round(float(roc_auc_score(y_f, cls_p)), 4),
                "maxseg_auroc": round(float(roc_auc_score(y_f, max_p)), 4),
                "p995seg_auroc": round(float(roc_auc_score(y_f, p995_p)), 4),
                "pos_lesion_dice": round(float(np.mean(dices_f)), 4),
                "n_pos_masks": len(dices_f),
            }
        )
        print(
            f"[Fold {fold_idx}] cls_AUROC={fold_dices[-1]['cls_auroc']:.4f} | "
            f"maxseg_AUROC={fold_dices[-1]['maxseg_auroc']:.4f} | "
            f"p995_AUROC={fold_dices[-1]['p995seg_auroc']:.4f} | "
            f"3D_Dice={fold_dices[-1]['pos_lesion_dice']:.4f} (n={len(dices_f)})",
            flush=True,
        )

    # Leak-free OOF Multimodal Late Fusion: fit LogisticRegression on [M0_logit, maxseg_logit, cls_logit]
    # STRICTLY on the 4 other folds j != k, predict on fold k!
    folds_fusion_auxseg_clin: dict[int, tuple[list[int], list[float]]] = {}
    for k in range(1, 6):
        X_tr_list, y_tr_list = [], []
        for j in range(1, 6):
            if j == k:
                continue
            yj, m0j = folds_m0_logreg[j]
            _, msj = folds_maxseg[j]
            _, p99j = folds_p995seg[j]
            _, csj = folds_cls[j]
            Xj = np.column_stack(
                [_logit(np.array(m0j)), _logit(np.array(msj)), _logit(np.array(p99j)), _logit(np.array(csj))]
            )
            X_tr_list.append(Xj)
            y_tr_list.append(np.array(yj))
        X_tr_stack = np.vstack(X_tr_list)
        y_tr_stack = np.concatenate(y_tr_list)

        yk, m0k = folds_m0_logreg[k]
        _, msk = folds_maxseg[k]
        _, p99k = folds_p995seg[k]
        _, csk = folds_cls[k]
        X_k = np.column_stack(
            [_logit(np.array(m0k)), _logit(np.array(msk)), _logit(np.array(p99k)), _logit(np.array(csk))]
        )
        meta = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=42)
        meta.fit(X_tr_stack, y_tr_stack)
        folds_fusion_auxseg_clin[k] = (yk, meta.predict_proba(X_k)[:, 1].tolist())

    models = {
        "stage1_no_auxseg_mri": folds_stage1_no_seg,
        "stage1_auxseg_cls_mri": folds_cls,
        "stage1_auxseg_maxseg_mri": folds_maxseg,
        "stage1_auxseg_p995seg_mri": folds_p995seg,
        "clinical_logreg_n1476": folds_m0_logreg,
        "fusion_auxseg_mri_plus_clinical": folds_fusion_auxseg_clin,
    }

    sum_rows = []
    pooled = {}
    for mname, fd in models.items():
        f_aucs = [float(roc_auc_score(y, p)) for y, p in fd.values()]
        y_oof, p_oof = pool_fold_predictions(fd)
        pooled[mname] = (y_oof, p_oof)
        ci = bootstrap_metric_ci(y_oof, p_oof, roc_auc_score, n_bootstrap=2000, seed=42)
        ap = float(average_precision_score(y_oof, p_oof))
        op1 = evaluate_cv_folds_with_threshold_protocol(fd, threshold_strategy="sens90", threshold_protocol="oof_other_folds")
        rec = evaluate_cv_recalibration(fd, method="logistic")
        y_rl, p_rl = pool_fold_predictions(rec["recalibrated_folds"])
        rc = compute_risk_coverage_and_aurc(y_rl, p_rl)
        sum_rows.append(
            {
                "experiment": mname,
                "fold_mean_auroc": round(float(np.mean(f_aucs)), 6),
                "fold_sd_ddof1": round(float(np.std(f_aucs, ddof=1)), 6),
                "oof_auroc": round(ci["estimate"], 6),
                "ci95_low": round(ci["ci_low"], 6),
                "ci95_high": round(ci["ci_high"], 6),
                "oof_auprc": round(ap, 6),
                "op1_sens": round(float(np.mean([op1[f]["sensitivity"] for f in fd])), 4),
                "op1_spec": round(float(np.mean([op1[f]["specificity"] for f in fd])), 4),
                "ece_log_eqfreq": round(rec["ece_eqfreq_after"], 6),
                "brier_log": round(rec["brier_after"], 6),
                "aurc_log": round(rc["aurc"], 6),
                "mean_3d_lesion_dice": round(float(np.mean(all_pos_dices)), 4) if "auxseg" in mname else None,
            }
        )
    df_sum = pd.DataFrame(sum_rows).sort_values("oof_auroc", ascending=False)
    df_sum.to_csv(RESULTS_DIR / "auxseg_n1476_5fold_summary.csv", index=False)

    comps = [
        ("AuxSeg_MaxSeg_vs_Stage1_NoSeg", "stage1_auxseg_maxseg_mri", "stage1_no_auxseg_mri"),
        ("AuxSeg_P995_vs_Stage1_NoSeg", "stage1_auxseg_p995seg_mri", "stage1_no_auxseg_mri"),
        ("AuxSeg_Cls_vs_Stage1_NoSeg", "stage1_auxseg_cls_mri", "stage1_no_auxseg_mri"),
        ("Fusion_AuxSeg_Clin_vs_M0_LogReg", "fusion_auxseg_mri_plus_clinical", "clinical_logreg_n1476"),
        ("Fusion_AuxSeg_Clin_vs_AuxSeg_MaxSeg", "fusion_auxseg_mri_plus_clinical", "stage1_auxseg_maxseg_mri"),
    ]
    c_rows = []
    for cname, ma, mb in comps:
        ya, pa = pooled[ma]
        yb, pb = pooled[mb]
        assert np.array_equal(ya, yb)
        dl = delong_paired_test(ya, pa, pb)
        bt = bootstrap_paired_delta_ci(ya, pa, pb, roc_auc_score, n_bootstrap=2000, seed=42)
        c_rows.append(
            {
                "comparison": cname,
                "auroc_a": round(dl["auroc_a"], 6),
                "auroc_b": round(dl["auroc_b"], 6),
                "delta_auroc": round(dl["delta_auroc"], 6),
                "delong_ci95_low": round(dl["ci95_low"], 6),
                "delong_ci95_high": round(dl["ci95_high"], 6),
                "delong_p_raw": round(dl["p_value"], 6),
                "boot_ci95_low": round(bt["ci_low"], 6),
                "boot_ci95_high": round(bt["ci_high"], 6),
            }
        )
    df_c = pd.DataFrame(c_rows)
    df_c["delong_p_holm"] = [round(x, 6) for x in holm_bonferroni_correction(df_c["delong_p_raw"].tolist())]
    df_c.to_csv(RESULTS_DIR / "auxseg_n1476_delong.csv", index=False)

    print(f"\n=== 5-FOLD 3D LESION DICE (@0.5): {np.mean(all_pos_dices):.4f} ± {np.std(all_pos_dices):.4f} (n={len(all_pos_dices)} pos masks) ===")
    print("\n=== 5-FOLD SUMMARY (N=1,476) ===")
    print(df_sum[["experiment", "fold_mean_auroc", "fold_sd_ddof1", "oof_auroc", "ci95_low", "ci95_high", "op1_spec", "ece_log_eqfreq", "aurc_log"]].to_string(index=False))
    print("\n=== PAIRED DELONG + HOLM (N=1,476) ===")
    print(df_c[["comparison", "auroc_a", "auroc_b", "delta_auroc", "delong_ci95_low", "delong_ci95_high", "delong_p_raw", "delong_p_holm"]].to_string(index=False))


if __name__ == "__main__":
    main()
