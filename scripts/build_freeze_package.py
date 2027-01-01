"""
Build the Strictly Frozen Inference Package (`results/freeze_package_auxseg_v1.json`)
from PI-CAI (N = 1,476) BEFORE touching any external dataset (TCIA or Senegal cohort).

Freezes:
1. Exact 5-fold 3D AuxSeg checkpoint paths & SHA-256 hashes
   (`checkpoints/phase4_segresnet_hires_auxseg/fold_{1..5}/best.pt`)
2. Clinical feature imputation medians & z-score (mean, std) fitted on PI-CAI (N = 1,476)
3. Frozen `M0 LogReg` weights (coef, intercept) fitted on PI-CAI (N = 1,476)
4. Frozen Multimodal Meta-Fusion weights (`[M0_logit, maxseg_logit, p995_logit, cls_logit]`)
   fitted on PI-CAI OOF predictions (N = 1,476)
5. Frozen 2-parameter Logistic Recalibration `(slope_a, intercept_b)` fitted on PI-CAI OOF
   for both `M0 LogReg` and `Fusion AuxSeg 3D + Clinical`
6. Frozen OP1 (`sens90`) and OP2 (`youden`) thresholds on recalibrated PI-CAI OOF probs.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from src.config import DATA_ROOT
from src.data.multimodal_dataset import (
    CLINICAL_FEATURE_NAMES,
    PicaiMultimodalDataset,
    fit_transform_clinical_features,
)
from src.data.picai_paths import find_complete_patients, load_marksheet
from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.utils.calibration_metrics import find_decision_threshold
from src.utils.config_loader import get_git_hash
from src.utils.seed import set_seed
from src.utils.statistical_analysis import (
    apply_logistic_recalibration,
    fit_logistic_recalibration,
    pool_fold_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_ROOT = REPO_ROOT / "checkpoints" / "phase4_segresnet_hires_auxseg"
OUT_JSON = REPO_ROOT / "results" / "freeze_package_auxseg_v1.json"
MODALITIES = ["t2w", "adc", "hbv"]


def _logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_raw_clinical_medians(marksheet: pd.DataFrame, pids: list[str], eps: float = 1e-3) -> list[float]:
    df = marksheet.drop_duplicates(subset=["patient_id"], keep="first").set_index("patient_id")
    sub = df.reindex(pids)
    age = pd.to_numeric(sub.get("patient_age"), errors="coerce")
    age = age.where((age >= 18.0) & (age <= 110.0), np.nan)
    psa = pd.to_numeric(sub.get("psa"), errors="coerce")
    psa = psa.where(psa > 0.0, np.nan)
    vol = pd.to_numeric(sub.get("prostate_volume"), errors="coerce")
    vol = vol.where(vol > 0.0, np.nan)
    psad = pd.to_numeric(sub.get("psad"), errors="coerce")
    psad = psad.where(psad > 0.0, np.nan).fillna(psa / vol)
    log_psa = np.log(psa + eps)
    raw = pd.DataFrame(
        {"patient_age": age, "log_psa": log_psa, "psad": psad, "prostate_volume": vol},
        index=pids,
    )
    return [float(x) for x in raw.median(axis=0).fillna(0.0).tolist()]


@torch.no_grad()
def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    complete_ids, _ = find_complete_patients(DATA_ROOT)
    marksheet = load_marksheet(DATA_ROOT, complete_ids=complete_ids)
    pids = marksheet["patient_id"].tolist()
    labels = marksheet["label"].astype(int).tolist()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Fit full-cohort clinical standardization & M0 LogReg (for external zero-shot use)
    clin_medians = _extract_raw_clinical_medians(marksheet, pids)
    full_clin_dict, _, clin_stats = fit_transform_clinical_features(marksheet, pids, pids[:1])
    X_full = np.stack([full_clin_dict[p] for p in pids], axis=0)
    y_full = np.array(labels, dtype=np.int64)
    m0_full = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    m0_full.fit(X_full, y_full)

    # 2. Gather 5-fold OOF predictions & checkpoint hashes
    ckpt_records = []
    folds_m0: dict[int, tuple[list[int], list[float]]] = {}
    folds_cls: dict[int, tuple[list[int], list[float]]] = {}
    folds_maxseg: dict[int, tuple[list[int], list[float]]] = {}
    folds_p995seg: dict[int, tuple[list[int], list[float]]] = {}

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(pids, labels), start=1):
        tr_ids = [pids[i] for i in tr_idx]
        va_ids = [pids[i] for i in va_idx]
        y_tr = np.array([labels[i] for i in tr_idx], dtype=np.int64)
        y_va = np.array([labels[i] for i in va_idx], dtype=np.int64)

        tr_c, va_c, _ = fit_transform_clinical_features(marksheet, tr_ids, va_ids)
        X_tr = np.stack([tr_c[p] for p in tr_ids], axis=0)
        X_va = np.stack([va_c[p] for p in va_ids], axis=0)
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        lr.fit(X_tr, y_tr)
        folds_m0[fold_idx] = (y_va.tolist(), lr.predict_proba(X_va)[:, 1].tolist())

        ckpt_path = CKPT_ROOT / f"fold_{fold_idx}" / "best.pt"
        ckpt_records.append(
            {
                "fold": fold_idx,
                "relative_path": str(ckpt_path.relative_to(REPO_ROOT)),
                "sha256": _sha256(ckpt_path),
            }
        )

        ds = PicaiMultimodalDataset(
            DATA_ROOT,
            va_ids,
            marksheet,
            modalities=MODALITIES,
            target_shape=(128, 128, 20),
            align_to_t2w=True,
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
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        yf, cp, mp, pp = [], [], [], []
        for x, y in loader:
            x = x.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            seg_probs = torch.sigmoid(model.last_seg_logits.float()).cpu().numpy()
            yf.extend(y.numpy().tolist())
            cp.extend(probs.tolist())
            for i in range(len(y)):
                mp.append(float(seg_probs[i].max()))
                pp.append(float(np.percentile(seg_probs[i], 99.5)))
        folds_cls[fold_idx] = (yf, cp)
        folds_maxseg[fold_idx] = (yf, mp)
        folds_p995seg[fold_idx] = (yf, pp)

    # 3. Fit frozen Meta-Fusion on pooled OOF features (N=1,476) + compute OOF fusion preds
    y_m0, p_m0 = pool_fold_predictions(folds_m0)
    _, p_max = pool_fold_predictions(folds_maxseg)
    _, p_p995 = pool_fold_predictions(folds_p995seg)
    _, p_cls = pool_fold_predictions(folds_cls)

    X_meta_all = np.column_stack([_logit(p_m0), _logit(p_max), _logit(p_p995), _logit(p_cls)])
    meta_full = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    meta_full.fit(X_meta_all, y_m0)

    # Compute strictly out-of-fold fusion probs to fit frozen recalibration & OP1/OP2 thresholds
    oof_fusion_folds: dict[int, tuple[list[int], list[float]]] = {}
    for k in range(1, 6):
        X_tr_l, y_tr_l = [], []
        for j in range(1, 6):
            if j == k:
                continue
            yj, m0j = folds_m0[j]
            X_tr_l.append(
                np.column_stack(
                    [
                        _logit(np.array(m0j)),
                        _logit(np.array(folds_maxseg[j][1])),
                        _logit(np.array(folds_p995seg[j][1])),
                        _logit(np.array(folds_cls[j][1])),
                    ]
                )
            )
            y_tr_l.append(np.array(yj))
        yk, m0k = folds_m0[k]
        Xk = np.column_stack(
            [
                _logit(np.array(m0k)),
                _logit(np.array(folds_maxseg[k][1])),
                _logit(np.array(folds_p995seg[k][1])),
                _logit(np.array(folds_cls[k][1])),
            ]
        )
        mk = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        mk.fit(np.vstack(X_tr_l), np.concatenate(y_tr_l))
        oof_fusion_folds[k] = (yk, mk.predict_proba(Xk)[:, 1].tolist())

    y_fus, p_fus = pool_fold_predictions(oof_fusion_folds)

    # 4. Fit frozen 2-param Logistic Recalibration & locked OP1 / OP2 thresholds
    a_m0, b_m0 = fit_logistic_recalibration(y_m0, p_m0)
    p_m0_rec = apply_logistic_recalibration(p_m0, a_m0, b_m0)
    tau_op1_m0 = float(find_decision_threshold(y_m0, p_m0_rec, threshold_strategy="sens90"))
    tau_op2_m0 = float(find_decision_threshold(y_m0, p_m0_rec, threshold_strategy="youden"))

    a_fus, b_fus = fit_logistic_recalibration(y_fus, p_fus)
    p_fus_rec = apply_logistic_recalibration(p_fus, a_fus, b_fus)
    tau_op1_fus = float(find_decision_threshold(y_fus, p_fus_rec, threshold_strategy="sens90"))
    tau_op2_fus = float(find_decision_threshold(y_fus, p_fus_rec, threshold_strategy="youden"))

    package = {
        "package_version": "auxseg_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": get_git_hash(),
        "source_cohort": "PI-CAI public (N=1,476 complete patients, ISUP>=2)",
        "n_patients": int(len(y_m0)),
        "prevalence": round(float(np.mean(y_m0)), 6),
        "preprocessing": {
            "modalities": MODALITIES,
            "target_shape": [128, 128, 20],
            "align_to_t2w": True,
            "anterior_shift_px": 0,
            "intensity_norm": "masked_zscore_clip_pm3",
        },
        "model_architecture": {
            "class": "MultimodalCrossAttentionNet",
            "init_filters": 16,
            "encoder_dim": 256,
            "fusion_dim": 128,
            "num_heads": 4,
            "num_layers": 2,
            "ffn_dim": 256,
            "dropout": 0.15,
            "shared_weights": False,
            "use_clinical": False,
            "fusion_mode": "cross_attention",
            "use_gating": True,
            "n_classes": 2,
            "use_aux_seg": True,
        },
        "checkpoints_5fold_ensemble": ckpt_records,
        "clinical_standardization": {
            "feature_names": CLINICAL_FEATURE_NAMES,
            "log_psa_eps": 1e-3,
            "imputation_medians": [round(x, 6) for x in clin_medians],
            "mean": [round(float(x), 6) for x in clin_stats["mean"]],
            "std": [round(float(x), 6) for x in clin_stats["std"]],
        },
        "m0_logreg_frozen": {
            "coef": [round(float(x), 6) for x in m0_full.coef_[0]],
            "intercept": round(float(m0_full.intercept_[0]), 6),
            "recalibration_logistic": {"slope_a": round(a_m0, 6), "intercept_b": round(b_m0, 6)},
            "locked_thresholds_recal": {"op1_sens90": round(tau_op1_m0, 6), "op2_youden": round(tau_op2_m0, 6)},
            "picai_oof_auroc": round(float(roc_auc_score(y_m0, p_m0)), 6),
        },
        "fusion_auxseg_clinical_frozen": {
            "meta_feature_names": ["logit_m0_logreg", "logit_auxseg_max", "logit_auxseg_p995", "logit_auxseg_cls"],
            "coef": [round(float(x), 6) for x in meta_full.coef_[0]],
            "intercept": round(float(meta_full.intercept_[0]), 6),
            "recalibration_logistic": {"slope_a": round(a_fus, 6), "intercept_b": round(b_fus, 6)},
            "locked_thresholds_recal": {"op1_sens90": round(tau_op1_fus, 6), "op2_youden": round(tau_op2_fus, 6)},
            "picai_oof_auroc": round(float(roc_auc_score(y_fus, p_fus)), 6),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(package, indent=2), encoding="utf-8")
    print(f"[Freeze Package] Saved -> {OUT_JSON}")
    print(f"  M0 LogReg   : OOF AUROC={package['m0_logreg_frozen']['picai_oof_auroc']} | recal=({a_m0:.3f}, {b_m0:.3f}) | OP1={tau_op1_m0:.3f} | OP2={tau_op2_m0:.3f}")
    print(f"  AuxSeg+Clin : OOF AUROC={package['fusion_auxseg_clinical_frozen']['picai_oof_auroc']} | recal=({a_fus:.3f}, {b_fus:.3f}) | OP1={tau_op1_fus:.3f} | OP2={tau_op2_fus:.3f}")
    print(f"  Meta coefs  : {package['fusion_auxseg_clinical_frozen']['coef']}")


if __name__ == "__main__":
    main()
