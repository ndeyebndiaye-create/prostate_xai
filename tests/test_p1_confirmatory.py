"""
Unit tests for Priority P1 — Confirmatory Statistics, Recalibration, DCA, AURC,
and Chapter 3 Confirmatory Training Protocol (`train_cross_attention.py`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.training.train_cross_attention import (
    build_stratification_keys,
    split_held_out_patients,
    train_one_fold,
)
from src.utils.statistical_analysis import (
    apply_logistic_recalibration,
    apply_temperature_scaling,
    bootstrap_metric_ci,
    bootstrap_paired_delta_ci,
    compute_clinical_utility_metrics,
    compute_decision_curve,
    compute_risk_coverage_and_aurc,
    delong_paired_test,
    evaluate_cv_recalibration,
    fit_logistic_recalibration,
    fit_temperature_scaling,
    holm_bonferroni_correction,
    pool_fold_predictions,
)


class TestDeLongAndBootstrapAndHolm:
    def test_delong_identical_models_give_zero_delta_and_p_one(self):
        y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.5, 0.7, 0.8, 0.85, 0.95])
        res = delong_paired_test(y, p, p)
        assert res["auroc_a"] == pytest.approx(roc_auc_score(y, p), abs=1e-6)
        assert res["delta_auroc"] == pytest.approx(0.0, abs=1e-8)
        assert res["p_value"] == pytest.approx(1.0, abs=1e-6)

    def test_delong_detects_clearly_superior_model(self):
        rng = np.random.default_rng(42)
        y = np.array([0] * 200 + [1] * 200)
        p_strong = np.clip(y * 0.6 + rng.normal(0.2, 0.15, size=400), 0.01, 0.99)
        p_weak = np.clip(y * 0.1 + rng.normal(0.45, 0.25, size=400), 0.01, 0.99)
        res = delong_paired_test(y, p_strong, p_weak)
        assert res["delta_auroc"] > 0.20
        assert res["p_value"] < 1e-6
        assert res["ci95_low"] > 0.0

    def test_bootstrap_ci_and_paired_delta(self):
        rng = np.random.default_rng(7)
        y = np.array([0] * 100 + [1] * 50)
        pa = np.clip(y * 0.5 + rng.normal(0.25, 0.2, size=150), 0.01, 0.99)
        pb = np.clip(y * 0.2 + rng.normal(0.35, 0.25, size=150), 0.01, 0.99)

        ci = bootstrap_metric_ci(y, pa, roc_auc_score, n_bootstrap=200, seed=42)
        assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]

        d_ci = bootstrap_paired_delta_ci(y, pa, pb, roc_auc_score, n_bootstrap=200, seed=42)
        assert d_ci["ci_low"] <= d_ci["delta"] <= d_ci["ci_high"]
        assert d_ci["delta"] > 0.0

    def test_holm_bonferroni_exact_step_down(self):
        raw = [0.01, 0.04, 0.03, 0.005]
        # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max=0.06)
        adj = holm_bonferroni_correction(raw)
        assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-8)


class TestRecalibrationDCAAndAURC:
    def test_temperature_and_logistic_recalibration_improve_overconfident_probs(self):
        rng = np.random.default_rng(123)
        n = 500
        z = rng.normal(0.0, 1.5, size=n)
        true_p = 1.0 / (1.0 + np.exp(-z))
        y = (rng.uniform(size=n) < true_p).astype(np.int64)
        # Artificially overconfident & shifted probabilities (weighted CE effect)
        bad_probs = 1.0 / (1.0 + np.exp(-(3.0 * z + 1.0)))

        t = fit_temperature_scaling(y, bad_probs)
        assert t > 1.5
        p_t = apply_temperature_scaling(bad_probs, t)
        assert roc_auc_score(y, p_t) == pytest.approx(roc_auc_score(y, bad_probs), abs=1e-6)

        a, b = fit_logistic_recalibration(y, bad_probs)
        p_l = apply_logistic_recalibration(bad_probs, a, b)
        assert roc_auc_score(y, p_l) == pytest.approx(roc_auc_score(y, bad_probs), abs=1e-6)

        fold_preds = {
            1: (y[:250], bad_probs[:250]),
            2: (y[250:], bad_probs[250:]),
        }
        cv_log = evaluate_cv_recalibration(fold_preds, method="logistic")
        assert cv_log["brier_after"] < cv_log["brier_before"]
        assert cv_log["ece_eqfreq_after"] < cv_log["ece_eqfreq_before"]

    def test_dca_and_clinical_utility_and_aurc(self):
        y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
        p = np.array([0.05, 0.08, 0.12, 0.18, 0.35, 0.45, 0.55, 0.72, 0.88, 0.95])
        util = compute_clinical_utility_metrics(y, p, threshold=0.50)
        assert util["balanced_accuracy"] == pytest.approx(1.0)
        assert util["cspca_missed_per_100"] == pytest.approx(0.0)
        assert util["biopsies_avoided_per_100"] == pytest.approx(60.0)

        dca = compute_decision_curve(y, p, thresholds=[0.20, 0.30])
        assert len(dca) == 2
        assert dca[0]["net_benefit_model"] >= dca[0]["net_benefit_treat_all"]

        aurc_res = compute_risk_coverage_and_aurc(y, p, threshold=0.5)
        assert aurc_res["aurc"] == pytest.approx(0.0)
        assert aurc_res["e_aurc"] == pytest.approx(0.0)

        y_pool, p_pool = pool_fold_predictions({1: (y[:5], p[:5]), 2: (y[5:], p[5:])})
        assert len(y_pool) == 10 and len(p_pool) == 10


class TestConfirmatoryTrainingProtocol:
    def test_stratification_by_label_and_center_and_held_out(self):
        rows = []
        for idx in range(60):
            rows.append(
                {
                    "patient_id": f"P{idx:03d}",
                    "label": idx % 2,
                    "center": ["RUMC", "ZGT", "PCNN"][idx % 3],
                }
            )
        df = pd.DataFrame(rows)
        pids = df["patient_id"].tolist()
        keys = build_stratification_keys(df, pids, stratify_by_center=True, min_count=5)
        assert len(set(keys)) == 6  # 2 labels x 3 centers

        dev_ids, test_ids = split_held_out_patients(pids, keys, held_out_ratio=0.20, seed=42)
        assert len(test_ids) == 12
        assert len(dev_ids) == 48
        assert set(dev_ids).isdisjoint(set(test_ids))

    def test_train_one_fold_with_inner_val_cosine_early_stopping_and_bce(self):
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
        imgs = torch.randn(6, 3, 16, 32, 32)
        clin = torch.randn(6, 4)
        labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        loader = DataLoader(TensorDataset(imgs, clin, labels), batch_size=3)

        outer_auroc, outer_probs, outer_labels = train_one_fold(
            model,
            train_loader=loader,
            val_loader=loader,
            device=torch.device("cpu"),
            n_epochs=2,
            class_weight_pos=2.5,
            learning_rate=1e-3,
            weight_decay=1e-5,
            modality_dropout_prob=0.15,
            clinical_dropout_prob=0.50,
            inner_val_loader=loader,
            lr_scheduler_type="cosine",
            early_stopping_patience=1,
            loss_type="bce_with_logits",
        )
        assert 0.0 <= outer_auroc <= 1.0
        assert len(outer_probs) == 6 and len(outer_labels) == 6
