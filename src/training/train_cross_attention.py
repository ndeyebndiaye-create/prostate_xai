"""
Training script for Step 4, Step 5, and Confirmatory Protocol (Chapter 3 & Chapter 4):
Per-modality 3D SegResNet Encoders + Clinical MLP + Bidirectional Cross-Attention & Gating.

Supports both exploratory configs (legacy 5-fold CV) and the Chapter 3 confirmatory protocol:
- Stratification by `label × center` (`--stratify_by_center`)
- Locked internal held-out test split (`--held_out_ratio 0.20`, ~236 patients)
- Stratified inner validation split (`--inner_val_ratio 0.15`) for leak-free early stopping,
  checkpoint selection, temperature recalibration, and OP1/OP2 threshold locking
- Cosine Annealing LR scheduler (`--lr_scheduler cosine`)
- Configurable loss (`cross_entropy` or `bce_with_logits`)
- Training-time Modality Dropout (`--modality_dropout_prob`) & Clinical Branch Dropout
  (`--clinical_dropout_prob`) to prevent MRI modality collapse
- Multi-seed execution (`--seeds 42 123 2026`)

Priority: explicit CLI args > YAML config > argparse defaults.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

from src.config import DATA_ROOT
from src.data.multimodal_dataset import (
    PicaiMultimodalDataset,
    fit_transform_clinical_features,
)
from src.data.picai_paths import find_complete_patients, load_marksheet
from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.utils.calibration_metrics import find_decision_threshold
from src.utils.checkpointing import load_training_state, save_training_state
from src.utils.config_loader import apply_yaml_to_parser, get_git_hash
from src.utils.epoch_logger import log_epoch
from src.utils.fold_guard import assert_no_patient_overlap, log_fold_class_distribution
from src.utils.results_logger import save_results
from src.utils.seed import set_seed
from src.utils.statistical_analysis import (
    apply_temperature_scaling,
    fit_temperature_scaling,
)
from src.utils.training_utils import evaluate, log_fold_confusion_matrix


def _resolve_experiment_name(
    experiment_name: str | None,
    use_clinical: bool,
    fusion_mode: str,
    shared_weights: bool,
) -> str:
    if experiment_name:
        return experiment_name
    weight_tag = "shared" if shared_weights else "unshared"
    clin_tag = "_clin" if use_clinical else "_imgonly"
    return f"phase4_{fusion_mode}_{weight_tag}{clin_tag}"


def build_stratification_keys(
    marksheet: pd.DataFrame,
    patient_ids: list[str],
    stratify_by_center: bool = True,
    min_count: int = 5,
) -> list[str]:
    """
    Build `label × center` stratification keys when `stratify_by_center=True`
    and `center` is present in `marksheet`, falling back to `label` alone if any
    composite stratum has fewer than `min_count` patients.
    """
    df = marksheet.drop_duplicates(subset=["patient_id"], keep="first").set_index("patient_id")
    sub = df.reindex(patient_ids)
    labels = sub["label"].astype(int).astype(str).tolist()
    if not stratify_by_center or "center" not in sub.columns:
        return labels

    centers = sub["center"].fillna("UNKNOWN").astype(str).tolist()
    composite = [f"{lbl}__{ctr}" for lbl, ctr in zip(labels, centers)]
    counts = pd.Series(composite).value_counts()
    if int(counts.min()) < min_count:
        return labels
    return composite


def split_held_out_patients(
    patient_ids: list[str],
    strat_keys: list[str],
    held_out_ratio: float,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Carve a strictly locked, stratified internal held-out test set (e.g. 20%)."""
    if held_out_ratio <= 0.0:
        return list(patient_ids), []
    sss = StratifiedShuffleSplit(n_splits=1, test_size=held_out_ratio, random_state=seed)
    dev_idx, test_idx = next(sss.split(patient_ids, strat_keys))
    dev_ids = [patient_ids[i] for i in dev_idx]
    test_ids = [patient_ids[i] for i in test_idx]
    assert_no_patient_overlap(dev_ids, test_ids)
    return dev_ids, test_ids


def _compute_loss(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
    loss_type: str,
) -> torch.Tensor:
    if loss_type == "bce_with_logits":
        # Binary logit = logit_pos - logit_neg (preserves 2-logit head & softmax compatibility)
        binary_logit = outputs[:, 1] - outputs[:, 0]
        return criterion(binary_logit, labels.float())
    return criterion(outputs, labels)


def _compute_aux_seg_loss(
    seg_logits: torch.Tensor,
    lesion_masks: torch.Tensor,
    pos_weight: float = 10.0,
) -> torch.Tensor:
    """
    Combined weighted-BCE + Soft-Dice loss in float32 for sparse 3D prostate
    lesion masks (`[B, 1, D, H, W]`).
    """
    logits_f = seg_logits.float()
    targets_f = lesion_masks.float()
    pw = torch.tensor(pos_weight, device=logits_f.device, dtype=torch.float32)
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits_f, targets_f, pos_weight=pw
    )
    probs = torch.sigmoid(logits_f)
    dims = (1, 2, 3, 4)
    inter = (probs * targets_f).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
    dice_loss = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice_loss


def load_pretrained_image_encoders(
    model: nn.Module,
    ckpt_path: str | Path,
    device: torch.device,
) -> int:
    """
    Load pretrained 3D image encoder weights (and image projections) from a
    Stage 1 MRI-only checkpoint into a Stage 2 multimodal model.
    Returns the number of tensors successfully loaded.
    """
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    src_state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    dst_state = model.state_dict()

    prefixes = ("encoders.", "shared_encoder.", "img_projections.")
    loaded = 0
    for name, tensor in src_state.items():
        if name.startswith(prefixes) and name in dst_state:
            if dst_state[name].shape == tensor.shape:
                dst_state[name] = tensor.to(device=dst_state[name].device, dtype=dst_state[name].dtype)
                loaded += 1
    model.load_state_dict(dst_state, strict=True)
    return loaded


def set_image_encoders_trainable(model: nn.Module, trainable: bool) -> int:
    """Enable or disable gradient updates on image encoder parameters."""
    prefixes = ("encoders.", "shared_encoder.")
    n_params = 0
    for name, param in model.named_parameters():
        if name.startswith(prefixes):
            param.requires_grad = trainable
            n_params += 1
    return n_params


def build_differential_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    lr_encoders: float | None = None,
    lr_clinical: float | None = None,
) -> torch.optim.AdamW:
    """
    Build an AdamW optimizer with optional differential learning rates across
    three non-overlapping parameter groups:
      - encoders (`encoders.`, `shared_encoder.`, `img_projections.`)
      - clinical (`clinical_encoder.`, `clinical_proj.`)
      - fusion & classification head (remaining parameters)
    """
    enc_lr = learning_rate if lr_encoders is None else lr_encoders
    clin_lr = learning_rate if lr_clinical is None else lr_clinical

    enc_params, clin_params, fusion_params = [], [], []
    for name, param in model.named_parameters():
        if name.startswith(("encoders.", "shared_encoder.", "img_projections.")):
            enc_params.append(param)
        elif name.startswith(("clinical_encoder.", "clinical_proj.")):
            clin_params.append(param)
        else:
            fusion_params.append(param)

    param_groups = []
    if enc_params:
        param_groups.append({"params": enc_params, "lr": enc_lr, "name": "encoders"})
    if clin_params:
        param_groups.append({"params": clin_params, "lr": clin_lr, "name": "clinical"})
    if fusion_params:
        param_groups.append({"params": fusion_params, "lr": learning_rate, "name": "fusion"})

    return torch.optim.AdamW(param_groups, lr=learning_rate, weight_decay=weight_decay)


def train_one_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    n_epochs: int,
    class_weight_pos: float,
    learning_rate: float,
    weight_decay: float,
    experiment: str = "",
    fold: int = 0,
    modality_dropout_prob: float = 0.0,
    clinical_dropout_prob: float = 0.0,
    inner_val_loader: DataLoader | None = None,
    lr_scheduler_type: str = "none",
    early_stopping_patience: int = 0,
    loss_type: str = "cross_entropy",
    lr_encoders: float | None = None,
    lr_clinical: float | None = None,
    aux_img_loss_weight: float = 0.0,
    aux_clin_loss_weight: float = 0.0,
    aux_seg_loss_weight: float = 0.0,
    freeze_encoders_epochs: int = 0,
) -> tuple[float, list[float], list[int]]:
    """
    Train one fold for up to `n_epochs`, track best model, and persist atomic
    checkpoints (`last.pt` and `best.pt`).

    When `inner_val_loader` is provided (confirmatory protocol, Chapter 3):
    - Model selection (`is_best`) and early stopping monitor `inner_val_loader` ONLY
      (zero peeking at outer `val_loader`!).
    - At the end of training, the best inner-val weights are reloaded to:
      (1) fit post-hoc Temperature Scaling `T` and lock OP1/OP2 thresholds on `inner_val_loader`,
      (2) evaluate strictly once on outer `val_loader`.
    """
    if loss_type == "bce_with_logits":
        criterion: nn.Module = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([class_weight_pos], device=device)
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([1.0, class_weight_pos], device=device)
        )

    optimizer = build_differential_optimizer(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        lr_encoders=lr_encoders,
        lr_clinical=lr_clinical,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(n_epochs, 1), eta_min=1e-6
        )
        if lr_scheduler_type == "cosine"
        else None
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state = load_training_state(model, optimizer, scaler, experiment, fold, device)
    start_epoch = 0
    best_selection_auroc = -1.0
    best_probs: list[float] = []
    best_labels: list[int] = []
    best_inner_probs: list[float] = []
    best_inner_labels: list[int] = []
    best_model_weights: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    if state is not None:
        start_epoch = int(state["epoch"])
        best_selection_auroc = float(state["best_metric"])
        best_probs = state["best_probs"]
        best_labels = state["best_labels"]
        best_inner_probs = state.get("inner_val_probs", [])
        best_inner_labels = state.get("inner_val_labels", [])
        print(f"  Reprise fold {fold} à l'epoch {start_epoch + 1}")
        if scheduler is not None:
            for _ in range(start_epoch):
                scheduler.step()

    selection_loader = inner_val_loader if inner_val_loader is not None else val_loader
    using_inner_val = inner_val_loader is not None

    for epoch in range(start_epoch, n_epochs):
        if freeze_encoders_epochs > 0:
            should_train_enc = epoch >= freeze_encoders_epochs
            set_image_encoders_trainable(model, should_train_enc)
            if epoch == start_epoch and not should_train_enc:
                print(
                    f"  [Stage 2 Warmup] Encodeurs IRM gelés pour les {freeze_encoders_epochs} premières epochs."
                )
            elif epoch == freeze_encoders_epochs:
                print(f"  [Stage 2 Unfreeze] Dégel des encodeurs IRM à l'epoch {epoch + 1}.")

        epoch_start = time.time()
        model.train()
        total_loss = 0.0
        batch_count = 0

        n_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader, start=1):
            lesion_masks = None
            if len(batch) == 4:
                images, clin, labels, lesion_masks = batch
                images = images.to(device)
                clin = clin.to(device)
                labels = labels.to(device)
                lesion_masks = lesion_masks.to(device)
            elif len(batch) == 3 and not getattr(model, "use_clinical", False):
                images, labels, lesion_masks = batch
                images = images.to(device)
                clin = None
                labels = labels.to(device)
                lesion_masks = lesion_masks.to(device)
            elif len(batch) == 3:
                images, clin, labels = batch
                images = images.to(device)
                clin = clin.to(device)
                labels = labels.to(device)
            else:
                images, labels = batch
                images = images.to(device)
                clin = None
                labels = labels.to(device)

            # Optional training-time Modality Dropout (Section 3.4.4) and
            # targeted Clinical Branch Dropout (P0.3 anti-collapse regularizer)
            avail_mask = None
            if modality_dropout_prob > 0.0 or (clinical_dropout_prob > 0.0 and clin is not None):
                b_sz, n_mod = images.shape[0], images.shape[1]
                n_tok = n_mod + (1 if clin is not None else 0)
                keep = torch.ones((b_sz, n_tok), device=device, dtype=torch.float32)
                if modality_dropout_prob > 0.0:
                    keep = (
                        torch.rand((b_sz, n_tok), device=device) >= modality_dropout_prob
                    ).float()
                if clinical_dropout_prob > 0.0 and clin is not None:
                    keep_clin = (
                        torch.rand((b_sz,), device=device) >= clinical_dropout_prob
                    ).float()
                    keep[:, n_mod] = keep[:, n_mod] * keep_clin
                all_dropped = keep.sum(dim=1) == 0
                if all_dropped.any():
                    keep[all_dropped, 0] = 1.0
                avail_mask = keep

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images, clin=clin, availability_mask=avail_mask)
                loss = _compute_loss(outputs, labels, criterion, loss_type)
                if (
                    aux_seg_loss_weight > 0.0
                    and lesion_masks is not None
                    and getattr(model, "last_seg_logits", None) is not None
                ):
                    loss = loss + aux_seg_loss_weight * _compute_aux_seg_loss(
                        model.last_seg_logits, lesion_masks
                    )
                # Auxiliary unimodal losses to prevent modality laziness (Step 1 two-stage)
                if clin is not None and aux_img_loss_weight > 0.0:
                    b_sz, n_mod = images.shape[0], images.shape[1]
                    img_only_mask = torch.zeros(
                        (b_sz, n_mod + 1), device=device, dtype=torch.float32
                    )
                    img_only_mask[:, :n_mod] = 1.0
                    out_img = model(images, clin=clin, availability_mask=img_only_mask)
                    loss = loss + aux_img_loss_weight * _compute_loss(
                        out_img, labels, criterion, loss_type
                    )
                if clin is not None and aux_clin_loss_weight > 0.0:
                    b_sz, n_mod = images.shape[0], images.shape[1]
                    clin_only_mask = torch.zeros(
                        (b_sz, n_mod + 1), device=device, dtype=torch.float32
                    )
                    clin_only_mask[:, n_mod] = 1.0
                    out_clin = model(images, clin=clin, availability_mask=clin_only_mask)
                    loss = loss + aux_clin_loss_weight * _compute_loss(
                        out_clin, labels, criterion, loss_type
                    )
            total_loss += loss.item()
            batch_count += 1
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if epoch == start_epoch and (
                batch_idx == 1 or batch_idx % 20 == 0 or batch_idx == n_batches
            ):
                print(
                    f"    [epoch {epoch + 1} | batch {batch_idx}/{n_batches}] "
                    f"loss={loss.item():.4f} ({time.time() - epoch_start:.1f}s)",
                    flush=True,
                )

        if scheduler is not None:
            scheduler.step()

        sel_auroc, sel_probs, sel_labels = evaluate(model, selection_loader, device)
        epoch_time = time.time() - epoch_start
        tag = "inner_val" if using_inner_val else "val"
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"  epoch {epoch + 1}/{n_epochs} — {tag} AUROC: {sel_auroc:.3f} "
            f"| lr={lr_now:.2e} ({epoch_time:.1f}s)"
        )

        is_best = sel_auroc > best_selection_auroc
        if is_best:
            best_selection_auroc = sel_auroc
            epochs_no_improve = 0
            best_model_weights = copy.deepcopy(model.state_dict())
            if using_inner_val:
                best_inner_probs = sel_probs
                best_inner_labels = sel_labels
            else:
                best_probs = sel_probs
                best_labels = sel_labels
        else:
            epochs_no_improve += 1

        completed_epoch = epoch + 1
        mean_train_loss = total_loss / max(batch_count, 1)
        if experiment:
            log_epoch(
                experiment, fold, completed_epoch, mean_train_loss, sel_auroc, best_selection_auroc
            )
            save_training_state(
                model,
                optimizer,
                scaler,
                experiment,
                fold,
                completed_epoch,
                best_selection_auroc,
                best_probs if not using_inner_val else best_inner_probs,
                best_labels if not using_inner_val else best_inner_labels,
                is_best,
                extra_state={
                    "inner_val_probs": best_inner_probs,
                    "inner_val_labels": best_inner_labels,
                }
                if using_inner_val
                else None,
            )

        if early_stopping_patience > 0 and epochs_no_improve >= early_stopping_patience:
            print(
                f"  [Early Stopping] Arrêt à l'epoch {completed_epoch} "
                f"(aucune amélioration sur {tag} depuis {early_stopping_patience} epochs)."
            )
            break

    # Final leak-free evaluation on outer `val_loader` when `inner_val_loader` was used
    if using_inner_val:
        if best_model_weights is not None:
            model.load_state_dict(best_model_weights)
        outer_auroc, outer_probs, outer_labels = evaluate(model, val_loader, device)

        # Fit post-hoc temperature scaling & lock OP1/OP2 thresholds STRICTLY on inner_val
        temperature = fit_temperature_scaling(best_inner_labels, best_inner_probs)
        inner_recal_probs = apply_temperature_scaling(best_inner_probs, temperature)
        outer_recal_probs = apply_temperature_scaling(outer_probs, temperature).tolist()
        locked_sens90 = find_decision_threshold(best_inner_labels, inner_recal_probs, "sens90")
        locked_youden = find_decision_threshold(best_inner_labels, inner_recal_probs, "youden")
        print(
            f"  [Confirmatory Outer Eval] outer val AUROC={outer_auroc:.4f} "
            f"(selected at inner_val AUROC={best_selection_auroc:.4f}, T={temperature:.3f}, "
            f"tau_sens90={locked_sens90:.3f}, tau_youden={locked_youden:.3f})"
        )

        best_probs = outer_probs
        best_labels = outer_labels
        if experiment:
            save_training_state(
                model,
                optimizer,
                scaler,
                experiment,
                fold,
                n_epochs,
                outer_auroc,
                outer_probs,
                outer_labels,
                is_best=True,
                extra_state={
                    "inner_val_probs": best_inner_probs,
                    "inner_val_labels": best_inner_labels,
                    "inner_val_best_auroc": best_selection_auroc,
                    "temperature": temperature,
                    "outer_recal_probs": outer_recal_probs,
                    "locked_thresh_sens90": locked_sens90,
                    "locked_thresh_youden": locked_youden,
                },
            )
        return outer_auroc, best_probs, best_labels

    return best_selection_auroc, best_probs, best_labels


def run_cross_attention_cv(
    modalities: list[str],
    experiment_name: str | None = None,
    n_folds: int = 5,
    batch_size: int = 8,
    n_epochs: int = 30,
    class_weight_pos: float = 2.5,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-5,
    init_filters: int = 16,
    encoder_dim: int = 256,
    fusion_dim: int = 128,
    num_heads: int = 4,
    num_layers: int = 2,
    ffn_dim: int = 256,
    dropout: float = 0.15,
    shared_weights: bool = False,
    use_clinical: bool = False,
    fusion_mode: str = "cross_attention",
    use_gating: bool = True,
    align_to_t2w: bool = True,
    target_shape: tuple[int, int, int] = (96, 96, 16),
    modality_dropout_prob: float = 0.0,
    clinical_dropout_prob: float = 0.0,
    stratify_by_center: bool = False,
    held_out_ratio: float = 0.0,
    inner_val_ratio: float = 0.0,
    early_stopping_patience: int = 0,
    lr_scheduler: str = "none",
    loss_type: str = "cross_entropy",
    lr_encoders: float | None = None,
    lr_clinical: float | None = None,
    aux_img_loss_weight: float = 0.0,
    aux_clin_loss_weight: float = 0.0,
    aux_seg_loss_weight: float = 0.0,
    freeze_encoders_epochs: int = 0,
    pretrained_encoder_ckpt: str | None = None,
    sync_to_drive: bool = False,
    folds: list[int] | None = None,
    seed: int = 42,
    config_file: str = "argparse",
) -> list[float]:
    """
    5-fold patient-level stratified cross-validation for the proposed
    3D SegResNet + Cross-Attention & Gating architecture (Steps 4, 5 & Confirmatory P1).
    """
    set_seed(seed)
    git_hash = get_git_hash()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_name = _resolve_experiment_name(
        experiment_name, use_clinical, fusion_mode, shared_weights
    )
    modality_str = "+".join(modalities) + ("+clin" if use_clinical else "")
    print(
        f"Device: {device} | exp: {exp_name} | modalités: {modality_str} | "
        f"fusion: {fusion_mode} | shared_weights: {shared_weights} | "
        f"align_to_t2w: {align_to_t2w} | shape: {target_shape} | "
        f"mod_drop={modality_dropout_prob} | clin_drop={clinical_dropout_prob} | "
        f"strat_center={stratify_by_center} | held_out={held_out_ratio} | "
        f"inner_val={inner_val_ratio} | sched={lr_scheduler} | loss={loss_type} | "
        f"seed: {seed} | git: {git_hash}"
    )

    complete_ids, incomplete = find_complete_patients(DATA_ROOT)
    print(
        f"Patients complets (3 canaux): {len(complete_ids)} | "
        f"incomplets: {len(incomplete)}"
    )

    marksheet = load_marksheet(DATA_ROOT, complete_ids=complete_ids)
    all_patient_ids = marksheet["patient_id"].tolist()
    all_strat_keys = build_stratification_keys(
        marksheet, all_patient_ids, stratify_by_center=stratify_by_center, min_count=max(2, n_folds)
    )

    # Optional locked internal held-out split (Chapter 3, Table 3.1: 20% ~ 236 patients)
    dev_ids, held_out_ids = split_held_out_patients(
        all_patient_ids, all_strat_keys, held_out_ratio=held_out_ratio, seed=seed
    )
    if held_out_ids:
        print(
            f"[Confirmatory Split] Development CV pool: {len(dev_ids)} patients | "
            f"Locked internal held-out test set: {len(held_out_ids)} patients"
        )

    dev_df = marksheet.set_index("patient_id").reindex(dev_ids).reset_index()
    patient_ids = dev_df["patient_id"].tolist()
    labels = dev_df["label"].astype(int).tolist()
    cv_strat_keys = build_stratification_keys(
        dev_df, patient_ids, stratify_by_center=stratify_by_center, min_count=n_folds
    )

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_aurocs: list[float] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(patient_ids, cv_strat_keys)):
        fold_num = fold_idx + 1
        if folds is not None and fold_num not in folds:
            continue
        print(
            f"\n=== Fold {fold_num}/{n_folds} — {exp_name} ({modality_str}) ==="
        )

        outer_train_ids = [patient_ids[i] for i in train_idx]
        val_ids = [patient_ids[i] for i in val_idx]
        assert_no_patient_overlap(outer_train_ids, val_ids)
        if held_out_ids:
            assert_no_patient_overlap(outer_train_ids, held_out_ids)
            assert_no_patient_overlap(val_ids, held_out_ids)

        inner_val_ids: list[str] = []
        if inner_val_ratio > 0.0:
            outer_train_strat = [cv_strat_keys[i] for i in train_idx]
            # Fallback to label-only stratification if any inner stratum has < 2 samples
            if int(pd.Series(outer_train_strat).value_counts().min()) < 2:
                outer_train_strat = [str(labels[i]) for i in train_idx]
            sss_inner = StratifiedShuffleSplit(
                n_splits=1, test_size=inner_val_ratio, random_state=seed + fold_num
            )
            tr_in_idx, val_in_idx = next(sss_inner.split(outer_train_ids, outer_train_strat))
            train_ids = [outer_train_ids[i] for i in tr_in_idx]
            inner_val_ids = [outer_train_ids[i] for i in val_in_idx]
            assert_no_patient_overlap(train_ids, inner_val_ids)
            assert_no_patient_overlap(inner_val_ids, val_ids)
            print(
                f"  [Inner Split] train={len(train_ids)} | inner_val={len(inner_val_ids)} | outer_val={len(val_ids)}"
            )
        else:
            train_ids = outer_train_ids

        label_map = dev_df.set_index("patient_id")["label"].to_dict()
        log_fold_class_distribution([int(label_map[p]) for p in train_ids], fold_num, "train")
        if inner_val_ids:
            log_fold_class_distribution(
                [int(label_map[p]) for p in inner_val_ids], fold_num, "inner_val"
            )
        log_fold_class_distribution([int(label_map[p]) for p in val_ids], fold_num, "val")

        train_clin, inner_val_clin, val_clin = None, None, None
        if use_clinical:
            eval_pool_ids = inner_val_ids + val_ids
            train_clin, eval_clin_all, _ = fit_transform_clinical_features(
                marksheet, train_ids, eval_pool_ids
            )
            if inner_val_ids:
                inner_val_clin = {pid: eval_clin_all[pid] for pid in inner_val_ids}
            val_clin = {pid: eval_clin_all[pid] for pid in val_ids}

        train_ds = PicaiMultimodalDataset(
            DATA_ROOT,
            train_ids,
            marksheet,
            modalities=modalities,
            target_shape=target_shape,
            align_to_t2w=align_to_t2w,
            clinical_features=train_clin,
            return_lesion_mask=(aux_seg_loss_weight > 0.0),
        )
        val_ds = PicaiMultimodalDataset(
            DATA_ROOT,
            val_ids,
            marksheet,
            modalities=modalities,
            target_shape=target_shape,
            align_to_t2w=align_to_t2w,
            clinical_features=val_clin,
        )
        inner_val_loader = None
        if inner_val_ids:
            inner_val_ds = PicaiMultimodalDataset(
                DATA_ROOT,
                inner_val_ids,
                marksheet,
                modalities=modalities,
                target_shape=target_shape,
                align_to_t2w=align_to_t2w,
                clinical_features=inner_val_clin,
            )
            inner_val_loader = DataLoader(
                inner_val_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=2,
                persistent_workers=False,
                pin_memory=(device.type == "cuda"),
            )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            persistent_workers=False,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            persistent_workers=False,
            pin_memory=(device.type == "cuda"),
        )

        model = MultimodalCrossAttentionNet(
            modalities=modalities,
            init_filters=init_filters,
            encoder_dim=encoder_dim,
            fusion_dim=fusion_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            ffn_dim=ffn_dim,
            dropout=dropout,
            shared_weights=shared_weights,
            use_clinical=use_clinical,
            fusion_mode=fusion_mode,  # type: ignore[arg-type]
            use_gating=use_gating,
            n_classes=2,
            use_aux_seg=(aux_seg_loss_weight > 0.0),
        ).to(device)

        if pretrained_encoder_ckpt:
            resolved_ckpt = pretrained_encoder_ckpt.format(fold=fold_num, seed=seed)
            ckpt_file = Path(resolved_ckpt)
            if not ckpt_file.exists():
                from src.utils.checkpointing import OUTPUT_ROOT

                alt_ckpt = OUTPUT_ROOT / resolved_ckpt
                if alt_ckpt.exists():
                    ckpt_file = alt_ckpt
            if not ckpt_file.exists():
                raise FileNotFoundError(
                    f"Pretrained Stage 1 encoder checkpoint not found: {ckpt_file}"
                )
            n_loaded = load_pretrained_image_encoders(model, ckpt_file, device)
            print(
                f"  [Two-Stage Init] {n_loaded} tenseurs encodeurs chargés depuis {ckpt_file}"
            )

        best_auroc, best_probs, best_labels = train_one_fold(
            model,
            train_loader,
            val_loader,
            device,
            n_epochs,
            class_weight_pos,
            learning_rate,
            weight_decay,
            experiment=exp_name,
            fold=fold_num,
            modality_dropout_prob=modality_dropout_prob,
            clinical_dropout_prob=clinical_dropout_prob,
            inner_val_loader=inner_val_loader,
            lr_scheduler_type=lr_scheduler,
            early_stopping_patience=early_stopping_patience,
            loss_type=loss_type,
            lr_encoders=lr_encoders,
            lr_clinical=lr_clinical,
            aux_img_loss_weight=aux_img_loss_weight,
            aux_clin_loss_weight=aux_clin_loss_weight,
            aux_seg_loss_weight=aux_seg_loss_weight,
            freeze_encoders_epochs=freeze_encoders_epochs,
        )
        fold_aurocs.append(best_auroc)

        log_fold_confusion_matrix(best_labels, best_probs, fold=fold_num)

        if sync_to_drive:
            import subprocess
            sync_script = Path(__file__).resolve().parents[2] / "scripts" / "sync_to_drive.sh"
            if sync_script.exists():
                print(f"  [Drive Sync] Sauvegarde post-fold {fold_num} vers Google Drive...", flush=True)
                subprocess.run(["bash", str(sync_script)], check=False)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    mean_auroc = float(np.mean(fold_aurocs))
    std_auroc = float(np.std(fold_aurocs, ddof=1)) if len(fold_aurocs) > 1 else 0.0
    print(f"\n=== Résumé — {exp_name} ({modality_str}) ===")
    print(f"AUROC: {mean_auroc:.4f} ± {std_auroc:.4f} (ddof=1)")

    config = {
        "n_folds": n_folds,
        "batch_size": batch_size,
        "n_epochs": n_epochs,
        "class_weight_pos": class_weight_pos,
        "model": "MultimodalCrossAttentionNet",
        "fusion_mode": fusion_mode,
        "shared_weights": shared_weights,
        "use_clinical": use_clinical,
        "align_to_t2w": align_to_t2w,
        "stratify_by_center": stratify_by_center,
        "held_out_ratio": held_out_ratio,
        "inner_val_ratio": inner_val_ratio,
        "lr_scheduler": lr_scheduler,
        "loss_type": loss_type,
        "seed": seed,
        "git_hash": git_hash,
        "config_file": config_file,
    }
    if folds is None or len(fold_aurocs) == n_folds:
        save_results(exp_name, modality_str, fold_aurocs, config)
    return fold_aurocs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Step 4, 5 & Confirmatory P1: 3D SegResNet + Cross-Attention & Clinical Fusion."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=["t2w", "adc", "hbv"],
        default=["t2w", "adc", "hbv"],
    )
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_epochs", type=int, default=30)
    parser.add_argument("--class_weight_pos", type=float, default=2.5)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--init_filters", type=int, default=16)
    parser.add_argument("--encoder_dim", type=int, default=256)
    parser.add_argument("--fusion_dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--ffn_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--shared_weights", action="store_true", default=False)
    parser.add_argument("--use_clinical", action="store_true", default=False)
    parser.add_argument(
        "--fusion_mode",
        choices=["cross_attention", "attention", "concat"],
        default="cross_attention",
    )
    parser.add_argument("--use_gating", type=bool, default=True)
    parser.add_argument("--align_to_t2w", type=bool, default=True)
    parser.add_argument(
        "--target_shape", nargs=3, type=int, default=[96, 96, 16]
    )
    parser.add_argument("--modality_dropout_prob", type=float, default=0.0)
    parser.add_argument(
        "--clinical_dropout_prob",
        type=float,
        default=0.0,
        help="Probability of dropping ONLY the clinical token during training "
        "to prevent MRI modality collapse (P0.3).",
    )
    parser.add_argument("--stratify_by_center", action="store_true", default=False)
    parser.add_argument("--held_out_ratio", type=float, default=0.0)
    parser.add_argument("--inner_val_ratio", type=float, default=0.0)
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument(
        "--lr_scheduler", choices=["none", "cosine"], default="none"
    )
    parser.add_argument(
        "--loss_type",
        choices=["cross_entropy", "bce_with_logits"],
        default="cross_entropy",
    )
    parser.add_argument("--lr_encoders", type=float, default=None)
    parser.add_argument("--lr_clinical", type=float, default=None)
    parser.add_argument("--aux_img_loss_weight", type=float, default=0.0)
    parser.add_argument("--aux_clin_loss_weight", type=float, default=0.0)
    parser.add_argument("--aux_seg_loss_weight", type=float, default=0.0)
    parser.add_argument("--freeze_encoders_epochs", type=int, default=0)
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of 1-based folds to run (e.g. --folds 1 for a pilot).",
    )
    parser.add_argument(
        "--pretrained_encoder_ckpt",
        type=str,
        default=None,
        help="Optional Stage 1 checkpoint template (supports {fold} and {seed}).",
    )
    parser.add_argument(
        "--sync_to_drive",
        action="store_true",
        default=False,
        help="Automatically run scripts/sync_to_drive.sh after each completed fold.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional list of random seeds for multi-seed confirmatory runs (e.g. 42 123 2026).",
    )

    pre_args, _ = parser.parse_known_args()
    apply_yaml_to_parser(parser, pre_args.config)
    args = parser.parse_args()

    seed_list = args.seeds if args.seeds else [args.seed]
    for s in seed_list:
        exp_for_seed = (
            f"{args.experiment_name}_seed{s}"
            if (args.experiment_name and len(seed_list) > 1)
            else args.experiment_name
        )
        run_cross_attention_cv(
            modalities=args.modalities,
            experiment_name=exp_for_seed,
            n_folds=args.n_folds,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            class_weight_pos=args.class_weight_pos,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            init_filters=args.init_filters,
            encoder_dim=args.encoder_dim,
            fusion_dim=args.fusion_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            ffn_dim=args.ffn_dim,
            dropout=args.dropout,
            shared_weights=bool(args.shared_weights),
            use_clinical=bool(args.use_clinical),
            fusion_mode=args.fusion_mode,
            use_gating=bool(args.use_gating),
            align_to_t2w=bool(args.align_to_t2w),
            target_shape=tuple(args.target_shape),
            modality_dropout_prob=args.modality_dropout_prob,
            clinical_dropout_prob=args.clinical_dropout_prob,
            stratify_by_center=bool(args.stratify_by_center),
            held_out_ratio=args.held_out_ratio,
            inner_val_ratio=args.inner_val_ratio,
            early_stopping_patience=args.early_stopping_patience,
            lr_scheduler=args.lr_scheduler,
            loss_type=args.loss_type,
            lr_encoders=args.lr_encoders,
            lr_clinical=args.lr_clinical,
            aux_img_loss_weight=args.aux_img_loss_weight,
            aux_clin_loss_weight=args.aux_clin_loss_weight,
            aux_seg_loss_weight=args.aux_seg_loss_weight,
            freeze_encoders_epochs=args.freeze_encoders_epochs,
            pretrained_encoder_ckpt=args.pretrained_encoder_ckpt,
            sync_to_drive=bool(args.sync_to_drive),
            folds=args.folds,
            seed=s,
            config_file=str(args.config) if args.config else "argparse",
        )
