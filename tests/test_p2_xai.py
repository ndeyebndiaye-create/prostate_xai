"""
Unit tests for Priority P2 — Quantitative XAI Metrics (Thesis Appendix A.1, Table A.1):
- Top-k overlap Precision / Recall / Dice (`compute_topk_overlap_metrics`)
- Map-vs-Mask Voxel ROC-AUC (`compute_map_vs_mask_auc`)
- Deletion & Insertion Faithfulness AUCs (`compute_deletion_insertion_auc`)
- Weight-Randomization Sanity Check (`compute_sanity_check_weight_randomization`)
- Spatial Heatmap Stability (`compute_heatmap_stability`)
- Exact Clinical SHAP vs M0 LogReg Rank Correlation (`compute_shap_vs_m0_rank_correlation`)
- MC Dropout Risk-Coverage AURC / E-AURC (`evaluate_mc_dropout_aurc`)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.xai.gradcam3d import (
    compute_deletion_insertion_auc,
    compute_heatmap_stability,
    compute_map_vs_mask_auc,
    compute_per_modality_gradcam_pp_3d,
    compute_sanity_check_weight_randomization,
    compute_topk_overlap_metrics,
)
from src.xai.mc_dropout import evaluate_mc_dropout_aurc
from src.xai.shap_clinical import compute_shap_vs_m0_rank_correlation


def test_topk_overlap_and_map_vs_mask_auc():
    mask = np.zeros((8, 16, 16), dtype=np.uint8)
    mask[3:5, 6:10, 6:10] = 1  # 32 voxels out of 2048

    # Perfect heatmap concentrated inside the lesion mask
    hmap_perfect = np.zeros((8, 16, 16), dtype=np.float32)
    hmap_perfect[mask > 0] = 1.0
    ov = compute_topk_overlap_metrics(hmap_perfect, mask, top_k_fraction=0.05)
    assert ov["topk_precision"] > 0.99
    assert ov["topk_recall"] > 0.99
    assert ov["topk_dice"] > 0.99

    auc = compute_map_vs_mask_auc(hmap_perfect, mask)
    assert auc == pytest.approx(1.0, abs=1e-6)


def test_deletion_insertion_and_sanity_check_and_stability():
    torch.manual_seed(0)
    model = MultimodalCrossAttentionNet(
        modalities=["t2w", "adc", "hbv"],
        init_filters=8,
        encoder_dim=64,
        fusion_dim=32,
        num_heads=4,
        num_layers=1,
        ffn_dim=64,
        use_clinical=True,
        fusion_mode="cross_attention",
    )
    x = torch.randn(1, 3, 16, 32, 32)
    c = torch.randn(1, 4)

    heatmaps = compute_per_modality_gradcam_pp_3d(model, x, clin=c)

    di = compute_deletion_insertion_auc(model, x, heatmaps, clin=c, n_steps=4)
    assert 0.0 <= float(di["deletion_auc"]) <= 1.0
    assert 0.0 <= float(di["insertion_auc"]) <= 1.0
    assert len(di["deletion_curve"]) == 5

    san = compute_sanity_check_weight_randomization(model, x, heatmaps, clin=c, seed=7)
    assert "sanity_spearman_mean" in san and "sanity_cosine_mean" in san
    assert -1.0 <= san["sanity_spearman_mean"] <= 1.0

    # Self-stability must equal 1.0
    self_stab = compute_heatmap_stability(heatmaps["t2w"], heatmaps["t2w"])
    assert self_stab["cosine_sim"] == pytest.approx(1.0, abs=1e-5)


def test_shap_vs_m0_rank_correlation_and_additivity():
    beta = np.array([0.2, 0.5, 1.2, -0.8])  # |beta| order: psad > vol > log_psa > age
    X = np.array(
        [
            [1.0, 0.5, 2.0, -1.0],
            [-0.5, 1.0, -0.5, 0.5],
            [0.2, -0.3, 1.5, -0.8],
        ]
    )
    shap_rows = []
    for i in range(len(X)):
        contrib = X[i] * beta
        shap_rows.append(
            {
                "patient_age": float(contrib[0]),
                "log_psa": float(contrib[1]),
                "psad": float(contrib[2]),
                "prostate_volume": float(contrib[3]),
                "base_logit": 0.1,
                "full_logit": 0.1 + float(contrib.sum()),
            }
        )

    res = compute_shap_vs_m0_rank_correlation(shap_rows, beta, patient_features=X)
    assert res["global_spearman_rho"] == pytest.approx(1.0, abs=1e-6)
    assert res["mean_patient_spearman_rho"] == pytest.approx(1.0, abs=1e-6)
    assert res["mean_patient_pearson_r"] == pytest.approx(1.0, abs=1e-6)
    assert res["max_additivity_error"] < 1e-8


def test_mc_dropout_aurc_ordering():
    labels = np.array([0, 0, 0, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.6, 0.4, 0.8, 0.9])  # 2 errors at indices 2 & 3
    var_good = np.array([0.01, 0.02, 0.20, 0.25, 0.02, 0.01])  # highest variance on the 2 errors
    var_bad = np.array([0.25, 0.20, 0.01, 0.02, 0.15, 0.10])   # lowest variance on the 2 errors

    out_good = evaluate_mc_dropout_aurc(labels, probs, var_good)
    out_bad = evaluate_mc_dropout_aurc(labels, probs, var_bad)
    assert out_good["aurc_mc_var"] < out_bad["aurc_mc_var"]
    assert out_good["e_aurc_mc_var"] == pytest.approx(0.0, abs=1e-6)
