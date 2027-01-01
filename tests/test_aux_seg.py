"""Unit tests for Auxiliary 3D Lesion Segmentation Supervision (Option A)."""

from __future__ import annotations

from pathlib import Path

import torch

from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.training.train_cross_attention import (
    _compute_aux_seg_loss,
    load_pretrained_image_encoders,
)


def test_aux_seg_head_forward_and_gradients_all_encoders() -> None:
    model = MultimodalCrossAttentionNet(
        modalities=["t2w", "adc", "hbv"],
        init_filters=8,
        encoder_dim=64,
        fusion_dim=32,
        num_heads=2,
        num_layers=1,
        ffn_dim=64,
        use_clinical=False,
        use_aux_seg=True,
    )
    x = torch.randn(2, 3, 16, 32, 32)
    masks = torch.zeros(2, 1, 16, 32, 32)
    masks[1, 0, 6:10, 12:18, 12:18] = 1.0

    logits = model(x)
    assert logits.shape == (2, 2)
    assert model.last_seg_logits is not None
    assert model.last_seg_logits.shape == (2, 1, 16, 32, 32)

    loss = _compute_aux_seg_loss(model.last_seg_logits, masks)
    assert torch.isfinite(loss)
    loss.backward()

    # Dense voxel supervision must reach ALL THREE modality encoders
    for mod in ("t2w", "adc", "hbv"):
        grads = [
            p.grad.abs().sum().item()
            for p in model.encoders[mod].parameters()
            if p.grad is not None
        ]
        assert len(grads) > 0 and sum(grads) > 0.0


def test_aux_seg_stage1_ckpt_loads_into_stage2_multimodal(tmp_path: Path) -> None:
    stage1 = MultimodalCrossAttentionNet(
        modalities=["t2w", "adc", "hbv"],
        init_filters=8,
        encoder_dim=64,
        fusion_dim=32,
        num_heads=2,
        num_layers=1,
        ffn_dim=64,
        use_clinical=False,
        use_aux_seg=True,
    )
    ckpt = tmp_path / "stage1_auxseg.pt"
    torch.save({"model_state_dict": stage1.state_dict()}, ckpt)

    stage2 = MultimodalCrossAttentionNet(
        modalities=["t2w", "adc", "hbv"],
        init_filters=8,
        encoder_dim=64,
        fusion_dim=32,
        num_heads=2,
        num_layers=1,
        ffn_dim=64,
        use_clinical=True,
        use_aux_seg=False,
    )
    n_loaded = load_pretrained_image_encoders(stage2, ckpt, torch.device("cpu"))
    assert n_loaded > 0
