"""Unit tests for Step 1 two-stage anti-collapse training utilities."""

from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.training.train_cross_attention import (
    build_differential_optimizer,
    load_pretrained_image_encoders,
    set_image_encoders_trainable,
    train_one_fold,
)


def _tiny_model(use_clinical: bool) -> MultimodalCrossAttentionNet:
    return MultimodalCrossAttentionNet(
        modalities=["t2w", "adc", "hbv"],
        init_filters=8,
        encoder_dim=16,
        fusion_dim=16,
        num_heads=2,
        num_layers=1,
        ffn_dim=32,
        dropout=0.1,
        shared_weights=False,
        use_clinical=use_clinical,
        fusion_mode="cross_attention",
        use_gating=True,
        n_classes=2,
    )


def test_differential_optimizer_groups_and_coverage():
    model = _tiny_model(use_clinical=True)
    opt = build_differential_optimizer(
        model,
        learning_rate=1e-4,
        weight_decay=1e-5,
        lr_encoders=5e-5,
        lr_clinical=1e-5,
    )
    groups = {g["name"]: g for g in opt.param_groups}
    assert set(groups.keys()) == {"encoders", "clinical", "fusion"}
    assert groups["encoders"]["lr"] == 5e-5
    assert groups["clinical"]["lr"] == 1e-5
    assert groups["fusion"]["lr"] == 1e-4

    grouped_params = [id(p) for g in opt.param_groups for p in g["params"]]
    model_params = [id(p) for p in model.parameters()]
    assert len(grouped_params) == len(set(grouped_params))
    assert set(grouped_params) == set(model_params)


def test_set_image_encoders_trainable():
    model = _tiny_model(use_clinical=True)
    n_frozen = set_image_encoders_trainable(model, trainable=False)
    assert n_frozen > 0
    for name, p in model.named_parameters():
        if name.startswith("encoders."):
            assert not p.requires_grad
        elif name.startswith("clinical_encoder."):
            assert p.requires_grad

    n_unfrozen = set_image_encoders_trainable(model, trainable=True)
    assert n_unfrozen == n_frozen
    for name, p in model.named_parameters():
        if name.startswith("encoders."):
            assert p.requires_grad


def test_load_pretrained_image_encoders_from_stage1(tmp_path: Path):
    stage1 = _tiny_model(use_clinical=False)
    with torch.no_grad():
        for p in stage1.encoders["t2w"].parameters():
            p.fill_(0.1234)
    ckpt = tmp_path / "stage1_best.pt"
    torch.save({"model_state_dict": stage1.state_dict()}, ckpt)

    stage2 = _tiny_model(use_clinical=True)
    n_loaded = load_pretrained_image_encoders(stage2, ckpt, torch.device("cpu"))
    assert n_loaded > 0
    for p1, p2 in zip(stage1.encoders["t2w"].parameters(), stage2.encoders["t2w"].parameters()):
        assert torch.allclose(p1, p2)


def test_train_one_fold_with_aux_loss_and_warmup_freeze():
    torch.manual_seed(0)
    images = torch.randn(4, 3, 16, 16, 8)
    clin = torch.randn(4, 4)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    loader = DataLoader(TensorDataset(images, clin, labels), batch_size=2)

    model = _tiny_model(use_clinical=True)
    auroc, probs, ys = train_one_fold(
        model=model,
        train_loader=loader,
        val_loader=loader,
        device=torch.device("cpu"),
        n_epochs=2,
        class_weight_pos=2.5,
        learning_rate=1e-4,
        weight_decay=1e-5,
        lr_encoders=5e-5,
        lr_clinical=1e-5,
        aux_img_loss_weight=0.3,
        freeze_encoders_epochs=1,
    )
    assert 0.0 <= auroc <= 1.0
    assert len(probs) == 4
    assert len(ys) == 4


def test_two_stage_yaml_configs_valid():
    for rel in (
        "configs/phase4_cross_attention_hires.yaml",
        "configs/phase5_c7_hires_twostage.yaml",
    ):
        cfg = yaml.safe_load(Path(rel).read_text())
        assert cfg["target_shape"] == [128, 128, 20]
        assert cfg["held_out_ratio"] == 0.0
        assert cfg["inner_val_ratio"] == 0.15
        assert cfg["stratify_by_center"] is False
