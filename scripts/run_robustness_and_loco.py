"""
Step 8 — Missing-Modality Evaluation & Inter-Center Generalization
(Leave-One-Center-Out — LOCO across PI-CAI centers: RUMC, ZGT, PCNN).

Artificial image degradations (Rician noise, Gaussian blur, axial downsampling)
have been removed from this codebase.

Saves results to `results/robustness_and_loco_table5_2.csv`.

Usage:
    python3 -m scripts.run_robustness_and_loco --experiment phase5_c7_cross_attention_clinical --use_clinical
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import DATA_ROOT
from src.data.multimodal_dataset import (
    PicaiMultimodalDataset,
    fit_transform_clinical_features,
)
from src.data.picai_paths import find_complete_patients, load_marksheet
from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.utils.seed import set_seed


def evaluate_clean_or_missing_modality(
    model: torch.nn.Module,
    val_ds: PicaiMultimodalDataset,
    device: torch.device,
    dropped_modality_idx: int | None = None,
) -> float:
    """Evaluate `model` on clean `val_ds` with an optional dropped modality."""
    model.eval()
    probs: list[float] = []
    labels: list[int] = []

    n_mod = len(val_ds.modalities)
    n_tok = n_mod + (1 if val_ds.clinical_features is not None else 0)

    with torch.no_grad():
        for idx in range(len(val_ds)):
            item = val_ds[idx]
            if len(item) == 3:
                vol_t, clin_t, lbl_t = item
                clin_b = clin_t.unsqueeze(0).to(device)
            else:
                vol_t, lbl_t = item
                clin_b = None

            vol_b = vol_t.unsqueeze(0).to(device)

            avail_mask = None
            if dropped_modality_idx is not None:
                avail_mask = torch.ones((1, n_tok), dtype=torch.float32, device=device)
                avail_mask[0, dropped_modality_idx] = 0.0

            logits = model(vol_b, clin=clin_b, availability_mask=avail_mask)
            prob = float(torch.softmax(logits, dim=1)[0, 1].item())
            probs.append(prob)
            labels.append(int(lbl_t.item()))

    return float(roc_auc_score(labels, probs)) if len(set(labels)) >= 2 else 0.5


def run_stress_tests(
    experiment: str = "phase4_segresnet_cross_attention",
    fold: int = 1,
    use_clinical: bool = False,
    fusion_mode: str = "cross_attention",
    shared_weights: bool = False,
    seed: int = 42,
    target_shape: tuple[int, int, int] | None = None,
) -> list[dict]:
    set_seed(seed)
    modalities = ["t2w", "adc", "hbv"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if target_shape is None:
        target_shape = (128, 128, 20) if "hires" in experiment.lower() else (96, 96, 16)
    print(f"[Robustness] Résolution spatiale d'entrée (target_shape) : {target_shape}")

    out_root = Path(os.environ.get("RUN_OUTPUT_ROOT", "/root/prostate_xai"))
    ckpt_path = out_root / "checkpoints" / experiment / f"fold_{fold}" / "best.pt"
    if not ckpt_path.exists():
        alt = Path("/workspace/checkpoints") / experiment / f"fold_{fold}" / "best.pt"
        if alt.exists():
            ckpt_path = alt

    complete_ids, _ = find_complete_patients(DATA_ROOT)
    marksheet = load_marksheet(DATA_ROOT, complete_ids=complete_ids)
    patient_ids = marksheet["patient_id"].tolist()
    labels = marksheet["label"].tolist()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, val_idx = list(skf.split(patient_ids, labels))[fold - 1]
    train_ids = [patient_ids[i] for i in train_idx]
    val_ids = [patient_ids[i] for i in val_idx]

    train_clin, val_clin = None, None
    if use_clinical:
        train_clin, val_clin, _ = fit_transform_clinical_features(
            marksheet, train_ids, val_ids
        )

    val_ds = PicaiMultimodalDataset(
        DATA_ROOT,
        val_ids,
        marksheet,
        modalities=modalities,
        target_shape=target_shape,
        align_to_t2w=True,
        clinical_features=val_clin,
    )

    model = MultimodalCrossAttentionNet(
        modalities=modalities,
        shared_weights=shared_weights,
        use_clinical=use_clinical,
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
    ).to(device)

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model_key = "model_state_dict" if "model_state_dict" in state else "model"
        model.load_state_dict(state[model_key])
        print(f"[Robustness] Checkpoint chargé : {ckpt_path}")

    auroc_clean = evaluate_clean_or_missing_modality(model, val_ds, device)
    print(f"  [Référence propre] AUROC = {auroc_clean:.4f}")

    rows: list[dict] = []
    # Missing-modality evaluation (Modality Dropout via availability_mask)
    drop_targets: list[tuple[int, str]] = [
        (m_idx, mod_name) for m_idx, mod_name in enumerate(modalities)
    ]
    if use_clinical:
        drop_targets.append((len(modalities), "clinical"))

    for m_idx, mod_name in drop_targets:
        auroc_drop = evaluate_clean_or_missing_modality(
            model, val_ds, device, dropped_modality_idx=m_idx
        )
        delta_drop = auroc_clean - auroc_drop
        print(
            f"  [Séquence manquante (sans {mod_name.upper()})] "
            f"AUROC = {auroc_drop:.4f} (Δ = {delta_drop:+.4f})"
        )
        rows.append(
            {
                "experiment": experiment,
                "fold": fold,
                "condition": f"missing_{mod_name}",
                "auroc_clean": round(auroc_clean, 6),
                "auroc_condition": round(auroc_drop, 6),
                "delta_stress": round(delta_drop, 6),
            }
        )

    out_csv = out_root / "results" / "robustness_and_loco_table5_2.csv"
    _append_rows_to_table5_2(out_csv, rows)
    return rows


def _append_rows_to_table5_2(out_csv: Path, rows: list[dict]) -> None:
    """Upsert evaluation rows to Table 5.2 CSV without duplicate (experiment, fold, condition)."""
    if not rows:
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if out_csv.exists():
        old_df = pd.read_csv(out_csv)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df
    combined["fold"] = combined["fold"].astype(str)
    combined = combined.drop_duplicates(
        subset=["experiment", "fold", "condition"], keep="last"
    )
    combined.to_csv(out_csv, index=False)
    print(f"[Robustness] Tableau 5.2 sauvegardé -> {out_csv}")


def build_loco_splits(
    marksheet: pd.DataFrame,
    centers: tuple[str, ...] = ("RUMC", "ZGT", "PCNN"),
) -> list[tuple[str, list[str], list[str]]]:
    """
    Build Leave-One-Center-Out (LOCO) patient splits from `marksheet['center']`.
    Returns a list of `(held_out_center, train_ids, test_ids)` tuples.
    """
    if "center" not in marksheet.columns:
        raise ValueError("marksheet must contain a 'center' column for LOCO splits.")
    df = marksheet.drop_duplicates(subset=["patient_id"], keep="first")
    splits: list[tuple[str, list[str], list[str]]] = []
    for center in centers:
        test_mask = df["center"].astype(str) == center
        test_ids = df.loc[test_mask, "patient_id"].astype(str).tolist()
        train_ids = df.loc[~test_mask, "patient_id"].astype(str).tolist()
        if test_ids and train_ids:
            splits.append((center, train_ids, test_ids))
    return splits


def run_loco_evaluation(
    experiment: str = "phase5_c7_cross_attention_clinical_hires",
    use_clinical: bool = True,
    fusion_mode: str = "cross_attention",
    shared_weights: bool = False,
    n_epochs: int = 30,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    class_weight_pos: float = 2.5,
    modality_dropout_prob: float = 0.0,
    clinical_dropout_prob: float = 0.0,
    inner_val_ratio: float = 0.15,
    early_stopping_patience: int = 8,
    seed: int = 42,
    target_shape: tuple[int, int, int] | None = None,
) -> list[dict]:
    """
    Experiment 4 — Leave-One-Center-Out (LOCO) inter-center generalization across
    PI-CAI clinical centers (`RUMC`, `ZGT`, `PCNN`).
    Uses a leak-free stratified inner validation split (15% of the 2 training centers)
    for early stopping & model selection, then evaluates strictly once on the unseen center.
    """
    import copy
    from sklearn.model_selection import StratifiedShuffleSplit
    from src.utils.training_utils import evaluate

    set_seed(seed)
    modalities = ["t2w", "adc", "hbv"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if target_shape is None:
        target_shape = (128, 128, 20) if "hires" in experiment.lower() else (96, 96, 16)

    out_root = Path(os.environ.get("RUN_OUTPUT_ROOT", "/root/prostate_xai"))
    complete_ids, _ = find_complete_patients(DATA_ROOT)
    marksheet = load_marksheet(DATA_ROOT, complete_ids=complete_ids)
    label_map = marksheet.set_index("patient_id")["label"].to_dict()
    loco_splits = build_loco_splits(marksheet)

    rows: list[dict] = []
    for center, pool_train_ids, test_ids in loco_splits:
        print(
            f"\n[LOCO] Centre exclu (test) : {center} | pool_train={len(pool_train_ids)} | "
            f"test={len(test_ids)} | mod_drop={modality_dropout_prob} | clin_drop={clinical_dropout_prob}"
        )
        # Leak-free stratified inner validation split from the 2 training centers
        if inner_val_ratio > 0.0:
            pool_labels = [int(label_map[p]) for p in pool_train_ids]
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=inner_val_ratio, random_state=seed
            )
            tr_idx, iv_idx = next(sss.split(pool_train_ids, pool_labels))
            train_ids = [pool_train_ids[i] for i in tr_idx]
            inner_val_ids = [pool_train_ids[i] for i in iv_idx]
        else:
            train_ids = pool_train_ids
            inner_val_ids = []

        train_clin, inner_val_clin, test_clin = None, None, None
        if use_clinical:
            train_clin, eval_clin_all, _ = fit_transform_clinical_features(
                marksheet, train_ids, inner_val_ids + test_ids
            )
            if inner_val_ids:
                inner_val_clin = {pid: eval_clin_all[pid] for pid in inner_val_ids}
            test_clin = {pid: eval_clin_all[pid] for pid in test_ids}

        train_ds = PicaiMultimodalDataset(
            DATA_ROOT, train_ids, marksheet, modalities=modalities,
            target_shape=target_shape, align_to_t2w=True, clinical_features=train_clin,
        )
        test_ds = PicaiMultimodalDataset(
            DATA_ROOT, test_ids, marksheet, modalities=modalities,
            target_shape=target_shape, align_to_t2w=True, clinical_features=test_clin,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=4,
            persistent_workers=True, pin_memory=use_amp,
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=4,
            persistent_workers=True, pin_memory=use_amp,
        )
        inner_val_loader = None
        if inner_val_ids:
            inner_val_ds = PicaiMultimodalDataset(
                DATA_ROOT, inner_val_ids, marksheet, modalities=modalities,
                target_shape=target_shape, align_to_t2w=True, clinical_features=inner_val_clin,
            )
            inner_val_loader = DataLoader(
                inner_val_ds, batch_size=batch_size, shuffle=False, num_workers=4,
                persistent_workers=True, pin_memory=use_amp,
            )

        model = MultimodalCrossAttentionNet(
            modalities=modalities,
            shared_weights=shared_weights,
            use_clinical=use_clinical,
            fusion_mode=fusion_mode,  # type: ignore[arg-type]
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(n_epochs, 1), eta_min=1e-6
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, class_weight_pos], dtype=torch.float32, device=device)
        )

        best_inner_auroc = -1.0
        best_weights = None
        no_improve = 0

        for epoch in range(1, n_epochs + 1):
            model.train()
            for batch in train_loader:
                if use_clinical:
                    imgs, clins, lbls = batch
                    clins = clins.to(device)
                else:
                    imgs, lbls = batch
                    clins = None
                imgs, lbls = imgs.to(device), lbls.to(device)

                avail_mask = None
                if modality_dropout_prob > 0.0 or (clinical_dropout_prob > 0.0 and clins is not None):
                    b_sz, n_mod = imgs.shape[0], imgs.shape[1]
                    n_tok = n_mod + (1 if clins is not None else 0)
                    keep = torch.ones((b_sz, n_tok), device=device, dtype=torch.float32)
                    if modality_dropout_prob > 0.0:
                        keep = (torch.rand((b_sz, n_tok), device=device) >= modality_dropout_prob).float()
                    if clinical_dropout_prob > 0.0 and clins is not None:
                        keep[:, n_mod] = keep[:, n_mod] * (
                            torch.rand((b_sz,), device=device) >= clinical_dropout_prob
                        ).float()
                    all_dropped = keep.sum(dim=1) == 0
                    if all_dropped.any():
                        keep[all_dropped, 0] = 1.0
                    avail_mask = keep

                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs, clin=clins, availability_mask=avail_mask)
                    loss = criterion(logits, lbls)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()
            if inner_val_loader is not None:
                iv_auroc, _, _ = evaluate(model, inner_val_loader, device)
                if iv_auroc > best_inner_auroc:
                    best_inner_auroc = iv_auroc
                    best_weights = copy.deepcopy(model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                if epoch % 5 == 0 or epoch == n_epochs:
                    print(
                        f"  [LOCO {center}] Epoch {epoch}/{n_epochs} | "
                        f"inner_val AUROC={iv_auroc:.4f} (best={best_inner_auroc:.4f})"
                    )
                if early_stopping_patience > 0 and no_improve >= early_stopping_patience:
                    print(f"  [LOCO {center}] Early stopping at epoch {epoch}.")
                    break

        if best_weights is not None:
            model.load_state_dict(best_weights)
        test_auroc, _, _ = evaluate(model, test_loader, device)
        print(f"  >>> [LOCO {center}] Unseen Center Test AUROC = {test_auroc:.4f} <<<")

        rows.append(
            {
                "experiment": experiment,
                "fold": f"LOCO_{center}",
                "condition": f"loco_test_{center}",
                "auroc_clean": round(best_inner_auroc, 6) if best_inner_auroc >= 0 else "",
                "auroc_condition": round(test_auroc, 6),
                "delta_stress": "",
            }
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_csv = out_root / "results" / "robustness_and_loco_table5_2.csv"
    _append_rows_to_table5_2(out_csv, rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Step 8: Missing-Modality & Leave-One-Center-Out (LOCO) Evaluation."
    )
    parser.add_argument(
        "--experiment", type=str, default="phase4_segresnet_cross_attention"
    )
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--use_clinical", action="store_true", default=False)
    parser.add_argument(
        "--fusion_mode",
        choices=["cross_attention", "attention", "concat"],
        default="cross_attention",
    )
    parser.add_argument("--shared_weights", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target_shape",
        nargs=3,
        type=int,
        default=None,
        help="Target 3D shape (H, W, D). Auto-inferred if omitted.",
    )
    parser.add_argument(
        "--run_loco",
        action="store_true",
        default=False,
        help="Run Leave-One-Center-Out (LOCO) evaluation across RUMC, ZGT, PCNN.",
    )
    parser.add_argument("--loco_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--modality_dropout_prob", type=float, default=0.0)
    parser.add_argument("--clinical_dropout_prob", type=float, default=0.0)
    parser.add_argument("--inner_val_ratio", type=float, default=0.15)
    parser.add_argument("--early_stopping_patience", type=int, default=8)
    args = parser.parse_args()

    target_shape = tuple(args.target_shape) if args.target_shape is not None else None

    if args.run_loco:
        run_loco_evaluation(
            experiment=args.experiment,
            use_clinical=args.use_clinical,
            fusion_mode=args.fusion_mode,
            shared_weights=args.shared_weights,
            n_epochs=args.loco_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            modality_dropout_prob=args.modality_dropout_prob,
            clinical_dropout_prob=args.clinical_dropout_prob,
            inner_val_ratio=args.inner_val_ratio,
            early_stopping_patience=args.early_stopping_patience,
            seed=args.seed,
            target_shape=target_shape,
        )
    else:
        run_stress_tests(
            experiment=args.experiment,
            fold=args.fold,
            use_clinical=args.use_clinical,
            fusion_mode=args.fusion_mode,
            shared_weights=args.shared_weights,
            seed=args.seed,
            target_shape=target_shape,
        )
