"""
P0.3 Diagnostic — Clinical-Only MLP Baseline (`ClinicalOnlyMLPNet`) vs `M0` & `M8`:

Isolates the exact clinical branch + projection + classification head of `M8`
(`MultimodalCrossAttentionNet`) with identical optimization (`CrossEntropyLoss(weight=[1, 2.5])`,
`AdamW(lr=1e-4, weight_decay=1e-5)`, `dropout=0.15`, `batch_size=8`, `n_epochs=30`,
5-fold patient-level `StratifiedKFold(seed=42)`).

Purpose:
  Test whether the +0.013 AUROC gain of `M8` (0.7748) over `M0 LogReg` (0.7620) comes
  from 3D MRI fusion or from the non-linear `ClinicalEncoderMLP` + regularization alone.
  Also evaluates `clinical_logreg`, `clinical_gboost`, and `clinical_only_mlp` under the
  EXACT SAME leak-free threshold protocol (`oof_other_folds` & `inner_oof`) and
  equal-frequency ECE (Thesis Eq. 3.3.2).

Usage:
    # Run diagnostic on PI-CAI marksheet (dry run without modifying results/*.csv)
    python3 -m scripts.train_clinical_mlp_diagnostic --no_save

    # Run on the exact 1,180 complete-image cohort and persist to results/*.csv
    python3 -m scripts.train_clinical_mlp_diagnostic --data_root $DATA_ROOT
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from src.config import DATA_ROOT
from src.data.multimodal_dataset import (
    CLINICAL_FEATURE_NAMES,
    fit_transform_clinical_features,
)
from src.data.picai_paths import find_complete_patients, load_marksheet
from src.models.segresnet_encoder import ClinicalOnlyMLPNet
from src.utils.calibration_metrics import (
    ECEBinning,
    evaluate_cv_folds_with_threshold_protocol,
)
from src.utils.config_loader import get_git_hash
from src.utils.fold_guard import assert_no_patient_overlap
from src.utils.results_logger import save_results
from src.utils.seed import set_seed


def _load_patient_ids_file(path: Path) -> list[str]:
    text = path.read_text().strip()
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        col = "patient_id" if "patient_id" in df.columns else df.columns[0]
        return sorted(df[col].astype(str).unique().tolist())
    return sorted({line.strip() for line in text.splitlines() if line.strip()})


def train_clinical_mlp_one_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    n_epochs: int = 30,
    batch_size: int = 8,
    class_weight_pos: float = 2.5,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-5,
    hidden_dim: int = 64,
    fusion_dim: int = 128,
    dropout: float = 0.15,
    select_best_on_val: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Train `ClinicalOnlyMLPNet` on one fold using the exact same loss/optimizer
    as `train_cross_attention.py`.

    Returns
    -------
    (auroc, val_probs, last_epoch_val_probs)
    so we can compare both best-epoch (matching `train_cross_attention.py`) and
    final-epoch validation performance (checking for best-epoch selection optimism).
    """
    model = ClinicalOnlyMLPNet(
        in_features=X_train.shape[1],
        hidden_dim=hidden_dim,
        fusion_dim=fusion_dim,
        dropout=dropout,
        n_classes=2,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, class_weight_pos], device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    x_val_t = torch.from_numpy(X_val.astype(np.float32)).to(device)

    best_auroc = -1.0
    best_probs = np.zeros(len(y_val), dtype=np.float64)
    last_probs = np.zeros(len(y_val), dtype=np.float64)

    for _ in range(n_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t)
            val_probs = torch.softmax(val_logits, dim=1)[:, 1].cpu().numpy()

        auroc = (
            float(roc_auc_score(y_val, val_probs))
            if len(np.unique(y_val)) >= 2
            else 0.5
        )
        last_probs = val_probs
        if auroc > best_auroc:
            best_auroc = auroc
            best_probs = val_probs.copy()

    chosen_probs = best_probs if select_best_on_val else last_probs
    chosen_auroc = (
        float(roc_auc_score(y_val, chosen_probs))
        if len(np.unique(y_val)) >= 2
        else 0.5
    )
    return chosen_auroc, best_probs, last_probs


def run_clinical_mlp_diagnostic(
    data_root: Path = DATA_ROOT,
    patient_ids_file: Path | None = None,
    n_folds: int = 5,
    n_epochs: int = 30,
    batch_size: int = 8,
    class_weight_pos: float = 2.5,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-5,
    dropout: float = 0.15,
    seed: int = 42,
    ece_binning: ECEBinning = "equal_frequency",
    save_to_csv: bool = False,
) -> dict[str, dict[str, float]]:
    set_seed(seed)
    git_hash = get_git_hash()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    csv_path = (
        Path(data_root) / "picai" / "picai_labels" / "clinical_information" / "marksheet.csv"
    )
    if not csv_path.exists():
        import urllib.request

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/DIAGNijmegen/picai_labels/main/clinical_information/marksheet.csv"
        print(f"[diagnostic] Téléchargement de marksheet.csv depuis {url} -> {csv_path}")
        urllib.request.urlretrieve(url, csv_path)

    if patient_ids_file is not None:
        complete_ids = _load_patient_ids_file(patient_ids_file)
    else:
        complete_ids, _ = find_complete_patients(data_root)

    cohort_is_complete_1180 = bool(complete_ids)
    marksheet = load_marksheet(data_root, complete_ids=complete_ids if complete_ids else None)
    patient_ids = marksheet["patient_id"].tolist()
    labels = marksheet["label"].tolist()

    cohort_tag = "complete_images_cohort" if cohort_is_complete_1180 else "full_marksheet_FALLBACK"
    print(
        f"\n=== P0.3 Diagnostic IRM vs Branche Clinique ({cohort_tag}, N={len(patient_ids)}) ===\n"
        f"Device: {device} | features={CLINICAL_FEATURE_NAMES} | epochs={n_epochs} | "
        f"lr={learning_rate} | weight_pos={class_weight_pos} | dropout={dropout} | seed={seed}"
    )
    if not cohort_is_complete_1180:
        print(
            "[WARNING] Aucun volume local ni --patient_ids_file trouvé : évaluation sur la "
            "marksheet complète (non filtrée aux 1 180 patients IRM). Sauvegarde CSV désactivée par sécurité."
        )
        save_to_csv = False

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_preds: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {
        "clinical_logreg": {},
        "clinical_gboost": {},
        "clinical_mlp_best_epoch": {},
        "clinical_mlp_last_epoch": {},
    }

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

        # M0 LogReg
        lr_clf = LogisticRegression(
            class_weight="balanced", C=1.0, max_iter=1000, random_state=seed
        )
        lr_clf.fit(X_train, y_train)
        fold_preds["clinical_logreg"][fold_num] = (y_val, lr_clf.predict_proba(X_val)[:, 1])

        # M0 GBoost
        gb_clf = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        )
        gb_clf.fit(X_train, y_train)
        fold_preds["clinical_gboost"][fold_num] = (y_val, gb_clf.predict_proba(X_val)[:, 1])

        # Clinical-only MLP (identical branch + head to M8)
        set_seed(seed + fold_num)
        _, best_p, last_p = train_clinical_mlp_one_fold(
            X_train,
            y_train,
            X_val,
            y_val,
            device=device,
            n_epochs=n_epochs,
            batch_size=batch_size,
            class_weight_pos=class_weight_pos,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            dropout=dropout,
        )
        fold_preds["clinical_mlp_best_epoch"][fold_num] = (y_val, best_p)
        fold_preds["clinical_mlp_last_epoch"][fold_num] = (y_val, last_p)

    summary: dict[str, dict[str, float]] = {}
    print(
        f"\n{'Model':<26} {'AUROC (mean ± sd_ddof1)':<24} {'Sens@90 (OOF)':<15} "
        f"{'Spec@90 (OOF)':<15} {'ECE(eq-freq)':<14} {'Brier':<10}"
    )
    print("-" * 106)

    for model_name, preds_dict in fold_preds.items():
        per_fold = evaluate_cv_folds_with_threshold_protocol(
            preds_dict,
            threshold_strategy="sens90",
            threshold_protocol="oof_other_folds",
            ece_binning=ece_binning,
        )
        aurocs = [per_fold[f]["auroc"] for f in sorted(per_fold)]
        sens = [per_fold[f]["sensitivity"] for f in sorted(per_fold)]
        spec = [per_fold[f]["specificity"] for f in sorted(per_fold)]
        ece_ef = [per_fold[f]["ece_equal_freq"] for f in sorted(per_fold)]
        brier = [per_fold[f]["brier"] for f in sorted(per_fold)]

        mean_auc = float(np.mean(aurocs))
        sd_auc = float(np.std(aurocs, ddof=1))
        summary[model_name] = {
            "mean_auroc": mean_auc,
            "std_auroc_ddof1": sd_auc,
            "sens90_oof": float(np.mean(sens)),
            "spec90_oof": float(np.mean(spec)),
            "ece_equal_freq": float(np.mean(ece_ef)),
            "brier": float(np.mean(brier)),
        }
        print(
            f"{model_name:<26} {mean_auc:.4f} ± {sd_auc:.4f}        "
            f"{np.mean(sens):.3f}           {np.mean(spec):.3f}           "
            f"{np.mean(ece_ef):.4f}         {np.mean(brier):.4f}"
        )

    delta_best_vs_lr = (
        summary["clinical_mlp_best_epoch"]["mean_auroc"]
        - summary["clinical_logreg"]["mean_auroc"]
    )
    delta_last_vs_lr = (
        summary["clinical_mlp_last_epoch"]["mean_auroc"]
        - summary["clinical_logreg"]["mean_auroc"]
    )
    print(
        f"\n[Diagnostic P0.3] Δ AUROC Clinical-Only MLP vs LogReg : "
        f"best_epoch = {delta_best_vs_lr:+.4f} | last_epoch = {delta_last_vs_lr:+.4f}\n"
        f"  -> Si clinical_mlp_best_epoch ≈ 0.774–0.778 (au niveau de M6–M8), le gain de M8 "
        f"provient majoritairement du MLP clinique + sélection best_epoch sur val plutôt que de l'IRM 3D."
    )

    if save_to_csv:
        from scripts.train_clinical_baselines import _save_detailed_metrics

        mlp_aurocs = [
            float(roc_auc_score(y, p))
            for _, (y, p) in sorted(fold_preds["clinical_mlp_best_epoch"].items())
        ]
        save_results(
            "clinical_only_mlp",
            "clin_4vars",
            mlp_aurocs,
            {
                "seed": seed,
                "git_hash": git_hash,
                "config_file": "scripts/train_clinical_mlp_diagnostic.py",
            },
        )
        detailed_rows: list[dict] = []
        for strat in ("sens90", "youden"):
            pf = evaluate_cv_folds_with_threshold_protocol(
                fold_preds["clinical_mlp_best_epoch"],
                threshold_strategy=strat,
                threshold_protocol="oof_other_folds",
                ece_binning=ece_binning,
            )
            for fnum in sorted(pf):
                detailed_rows.append(
                    {
                        "experiment": "clinical_only_mlp",
                        "modality": "clin_4vars",
                        "threshold_strategy": strat,
                        "fold": fnum,
                        **{k: round(v, 6) for k, v in pf[fnum].items()},
                        "seed": seed,
                        "git_hash": git_hash,
                        "threshold_source": "oof_other_folds",
                    }
                )
            mean_row = {
                k: round(float(np.mean([pf[f][k] for f in pf])), 6) for k in pf[1]
            }
            detailed_rows.append(
                {
                    "experiment": "clinical_only_mlp",
                    "modality": "clin_4vars",
                    "threshold_strategy": strat,
                    "fold": "summary_mean",
                    **mean_row,
                    "seed": seed,
                    "git_hash": git_hash,
                    "threshold_source": "oof_other_folds",
                }
            )
        repo_root = Path(__file__).resolve().parents[1]
        out_root = Path(os.environ.get("RUN_OUTPUT_ROOT", str(repo_root)))
        _save_detailed_metrics(
            detailed_rows, out_root / "results" / "clinical_and_calibration_metrics.csv"
        )

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="P0.3 Diagnostic: Clinical-Only MLP vs M0 LogReg/GBoost under fair OOF thresholds."
    )
    parser.add_argument("--data_root", type=Path, default=DATA_ROOT)
    parser.add_argument("--patient_ids_file", type=Path, default=None)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--n_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--class_weight_pos", type=float, default=2.5)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ece_binning",
        choices=["equal_frequency", "equal_width"],
        default="equal_frequency",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save clinical_only_mlp rows to results/*.csv (only when complete-image cohort is available).",
    )
    args = parser.parse_args()

    run_clinical_mlp_diagnostic(
        data_root=args.data_root,
        patient_ids_file=args.patient_ids_file,
        n_folds=args.n_folds,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        class_weight_pos=args.class_weight_pos,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        seed=args.seed,
        ece_binning=args.ece_binning,
        save_to_csv=args.save,
    )
