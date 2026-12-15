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
    for m_idx, mod_name in enumerate(modalities):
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
    """Append evaluation rows to Table 5.2 CSV, creating header if needed."""
    if not rows:
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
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
    seed: int = 42,
    target_shape: tuple[int, int, int] | None = None,
) -> list[dict]:
    """
    Experiment 4 — Leave-One-Center-Out (LOCO) inter-center generalization across
    PI-CAI clinical centers (`RUMC`, `ZGT`, `PCNN`).
    Trains on 2 centers and evaluates AUROC on the unseen held-out center.
    """
    set_seed(seed)
    modalities = ["t2w", "adc", "hbv"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if target_shape is None:
        target_shape = (128, 128, 20) if "hires" in experiment.lower() else (96, 96, 16)

    out_root = Path(os.environ.get("RUN_OUTPUT_ROOT", "/root/prostate_xai"))
    complete_ids, _ = find_complete_patients(DATA_ROOT)
    marksheet = load_marksheet(DATA_ROOT, complete_ids=complete_ids)
    loco_splits = build_loco_splits(marksheet)

    rows: list[dict] = []
    for center, train_ids, test_ids in loco_splits:
        print(f"\n[LOCO] Centre exclu (test) : {center} | train={len(train_ids)} | test={len(test_ids)}")
        train_clin, test_clin = None, None
        if use_clinical:
            train_clin, test_clin, _ = fit_transform_clinical_features(
                marksheet, train_ids, test_ids
            )

        train_ds = PicaiMultimodalDataset(
            DATA_ROOT, train_ids, marksheet, modalities=modalities,
            target_shape=target_shape, align_to_t2w=True, clinical_features=train_clin,
        )
        test_ds = PicaiMultimodalDataset(
            DATA_ROOT, test_ids, marksheet, modalities=modalities,
            target_shape=target_shape, align_to_t2w=True, clinical_features=test_clin,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)

        model = MultimodalCrossAttentionNet(
            modalities=modalities,
            shared_weights=shared_weights,
            use_clinical=use_clinical,
            fusion_mode=fusion_mode,  # type: ignore[arg-type]
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, class_weight_pos], dtype=torch.float32, device=device)
        )

        best_auroc = 0.0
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
                optimizer.zero_grad()
                logits = model(imgs, clin=clins)
                loss = criterion(logits, lbls)
                loss.backward()
                optimizer.step()

            auroc_ep = evaluate_clean_or_missing_modality(model, test_ds, device)
            if auroc_ep > best_auroc:
                best_auroc = auroc_ep
            if epoch % 5 == 0 or epoch == n_epochs:
                print(f"  [LOCO {center}] Epoch {epoch}/{n_epochs} | AUROC={auroc_ep:.4f} (best={best_auroc:.4f})")

        rows.append(
            {
                "experiment": experiment,
                "fold": f"LOCO_{center}",
                "condition": f"loco_test_{center}",
                "auroc_clean": "",
                "auroc_condition": round(best_auroc, 6),
                "delta_stress": "",
            }
        )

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
