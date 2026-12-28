"""
Unit tests for Priority P0 scientific rigor & audit fixes:
- P0.1: Results CSV auditing, deduplication, and archiving (`scripts/audit_and_clean_results.py`,
  upsert behavior in `scripts/evaluate_calibration_and_metrics.py`)
- P0.2: Fair leak-free threshold locking (`oof_other_folds` & `inner_oof`) fixing the
  Gradient Boosting threshold collapse and M0 vs M5-M8 asymmetry
- P0.3: Clinical-Only MLP diagnostic (`ClinicalOnlyMLPNet`, `train_clinical_mlp_one_fold`)
  and `clinical_dropout_prob` in `train_cross_attention.py`
- P0.4: Equal-frequency vs equal-width ECE (`compute_expected_calibration_error`)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import GradientBoostingClassifier
from torch.utils.data import DataLoader, TensorDataset

from scripts.audit_and_clean_results import (
    audit_cross_csv_consistency,
    clean_baselines_csv,
    clean_clinical_metrics_csv,
)
from scripts.evaluate_calibration_and_metrics import evaluate_saved_checkpoints
from scripts.train_clinical_baselines import _compute_inner_oof_probs
from scripts.train_clinical_mlp_diagnostic import train_clinical_mlp_one_fold
from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.models.segresnet_encoder import ClinicalOnlyMLPNet
from src.training.train_cross_attention import train_one_fold
from src.utils.calibration_metrics import (
    compute_clinical_and_calibration_metrics,
    compute_expected_calibration_error,
    evaluate_cv_folds_with_threshold_protocol,
    find_decision_threshold,
)


# ---------------------------------------------------------------------------
# P0.4 — Equal-Frequency vs Equal-Width ECE
# ---------------------------------------------------------------------------


class TestECEBinning:
    def test_equal_frequency_exact_value(self):
        # 4 samples split into 2 equal-frequency bins of size 2:
        # Bin 1: probs=[0.1, 0.2], labels=[0, 0] -> conf=0.15, acc=0.0 -> diff=0.15
        # Bin 2: probs=[0.8, 0.9], labels=[1, 1] -> conf=0.85, acc=1.0 -> diff=0.15
        labels = np.array([0, 0, 1, 1])
        probs = np.array([0.1, 0.2, 0.8, 0.9])
        ece = compute_expected_calibration_error(
            labels, probs, n_bins=2, binning="equal_frequency"
        )
        assert np.isclose(ece, 0.15, atol=1e-6)

    def test_equal_frequency_vs_equal_width_distinction(self):
        # Skewed probabilities clustered in [0.05, 0.25]:
        # equal-width puts almost everything in bins 0..2, equal-frequency splits evenly
        labels = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        probs = np.array([0.05, 0.06, 0.07, 0.08, 0.11, 0.12, 0.18, 0.22])
        ece_ef = compute_expected_calibration_error(
            labels, probs, n_bins=4, binning="equal_frequency"
        )
        ece_ew = compute_expected_calibration_error(
            labels, probs, n_bins=4, binning="equal_width"
        )
        assert 0.0 <= ece_ef <= 1.0
        assert 0.0 <= ece_ew <= 1.0
        assert not np.isclose(ece_ef, ece_ew)

    def test_equal_frequency_handles_ties_and_small_n(self):
        labels = np.array([0, 1, 1])
        probs = np.array([0.5, 0.5, 0.5])
        ece = compute_expected_calibration_error(
            labels, probs, n_bins=10, binning="equal_frequency"
        )
        assert 0.0 <= ece <= 1.0
        assert compute_expected_calibration_error([], [], n_bins=10) == 0.0

    def test_invalid_binning_raises(self):
        with pytest.raises(ValueError, match="Unknown binning"):
            compute_expected_calibration_error([0, 1], [0.2, 0.8], binning="bad")  # type: ignore[arg-type]

    def test_metrics_dict_contains_both_ece_variants_and_auprc(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        probs = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
        m_ef = compute_clinical_and_calibration_metrics(
            labels, probs, ece_binning="equal_frequency"
        )
        m_ew = compute_clinical_and_calibration_metrics(
            labels, probs, ece_binning="equal_width"
        )
        assert np.isclose(m_ef["ece"], m_ef["ece_equal_freq"])
        assert np.isclose(m_ew["ece"], m_ew["ece_equal_width"])
        assert m_ef["auprc"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# P0.2 — Fair Leak-Free Threshold Locking
# ---------------------------------------------------------------------------


class TestFairThresholdLocking:
    def test_oof_other_folds_excludes_target_fold(self):
        # Fold 1 has much lower probability scale than Folds 2 & 3.
        # Under `oof_other_folds`, fold 1's threshold MUST come from Folds 2 & 3 only.
        fold_preds = {
            1: (np.array([0, 0, 1, 1]), np.array([0.05, 0.10, 0.15, 0.20])),
            2: (np.array([0, 0, 1, 1]), np.array([0.30, 0.40, 0.80, 0.90])),
            3: (np.array([0, 0, 1, 1]), np.array([0.35, 0.45, 0.85, 0.95])),
        }
        res_oof = evaluate_cv_folds_with_threshold_protocol(
            fold_preds, threshold_strategy="sens90", threshold_protocol="oof_other_folds"
        )
        res_val = evaluate_cv_folds_with_threshold_protocol(
            fold_preds, threshold_strategy="sens90", threshold_protocol="val"
        )
        # Fold 1's own val threshold is <= 0.15, whereas folds 2+3 lock threshold at 0.80
        assert res_val[1]["threshold"] <= 0.20
        assert res_oof[1]["threshold"] >= 0.75

    def test_inner_oof_prevents_gboost_threshold_collapse(self):
        rng = np.random.default_rng(42)
        n = 400
        X = rng.normal(size=(n, 4))
        logits = 0.8 * X[:, 0] + 0.6 * X[:, 1] - 0.5
        probs_true = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.uniform(size=n) < probs_true).astype(np.int64)

        X_tr, y_tr = X[:300], y[:300]
        X_va, y_va = X[300:], y[300:]

        model_fn = lambda: GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42
        )
        oof_tr_probs = _compute_inner_oof_probs(model_fn, X_tr, y_tr, n_inner_folds=5, seed=42)
        clf = model_fn()
        clf.fit(X_tr, y_tr)
        train_probs = clf.predict_proba(X_tr)[:, 1]
        val_probs = clf.predict_proba(X_va)[:, 1]

        t_train = find_decision_threshold(y_tr, train_probs, "sens90", 0.90)
        t_inner = find_decision_threshold(y_tr, oof_tr_probs, "sens90", 0.90)

        m_train = compute_clinical_and_calibration_metrics(y_va, val_probs, threshold=t_train)
        m_inner = compute_clinical_and_calibration_metrics(y_va, val_probs, threshold=t_inner)

        # Inner OOF threshold must be lower (less overconfident) than in-sample train threshold
        assert t_inner <= t_train
        assert m_inner["sensitivity"] >= m_train["sensitivity"]


# ---------------------------------------------------------------------------
# P0.1 — Audit, Deduplication, and Upsert Behavior
# ---------------------------------------------------------------------------


class TestResultsAuditAndCleanup:
    def test_clean_baselines_and_clinical_archives_duplicates(self, tmp_path):
        b_path = tmp_path / "baselines.csv"
        c_path = tmp_path / "clinical_and_calibration_metrics.csv"
        arch_dir = tmp_path / "archive"

        pd.DataFrame(
            [
                {"experiment": "clinical_logreg", "fold": "1", "auroc": 0.75, "mean_auroc": 0.75},
                {"experiment": "clinical_logreg", "fold": "summary", "auroc": 0.75, "mean_auroc": 0.75},
                {"experiment": "clinical_logreg", "fold": "1", "auroc": 0.76, "mean_auroc": 0.76},
                {"experiment": "clinical_logreg", "fold": "summary", "auroc": 0.76, "mean_auroc": 0.76},
                {"experiment": "phase1_t2w_only", "fold": "summary", "auroc": 0.69, "mean_auroc": 0.69},
            ]
        ).to_csv(b_path, index=False)

        pd.DataFrame(
            [
                # Superseded earlier run
                {"experiment": "clinical_logreg", "threshold_strategy": "sens90", "fold": "summary_mean", "auroc": 0.75, "ece": 0.17},
                # Canonical run
                {"experiment": "clinical_logreg", "threshold_strategy": "sens90", "fold": "summary_mean", "auroc": 0.76, "ece": 0.18},
                # Exact duplicate metrics
                {"experiment": "phase5_c6", "threshold_strategy": "sens90", "fold": "summary_mean", "auroc": 0.78, "ece": 0.14},
                {"experiment": "phase5_c6", "threshold_strategy": "sens90", "fold": "summary_mean", "auroc": 0.78, "ece": 0.14},
            ]
        ).to_csv(c_path, index=False)

        b_stats = clean_baselines_csv(b_path, arch_dir, dry_run=False)
        c_stats = clean_clinical_metrics_csv(c_path, arch_dir, dry_run=False)

        assert b_stats["rows_before"] == 5 and b_stats["rows_after"] == 3 and b_stats["rows_archived"] == 2
        assert c_stats["rows_before"] == 4 and c_stats["rows_after"] == 2 and c_stats["rows_archived"] == 2

        arch_c = pd.read_csv(arch_dir / "clinical_and_calibration_archived_runs.csv")
        assert set(arch_c["archive_reason"]) == {"superseded_earlier_run", "exact_duplicate_metrics"}

        consistency = audit_cross_csv_consistency(b_path, c_path)
        assert consistency["missing_in_clinical"] == ["phase1_t2w_only"]
        assert consistency["auroc_mismatches"] == []

    def test_evaluate_saved_checkpoints_upserts_without_duplicates(self, tmp_path):
        ckpt_root = tmp_path / "checkpoints"
        out_csv = tmp_path / "clinical_and_calibration_metrics.csv"

        for fold in (1, 2):
            fdir = ckpt_root / "exp_demo" / f"fold_{fold}"
            fdir.mkdir(parents=True)
            torch.save(
                {
                    "best_labels": [0, 0, 0, 1, 1, 1],
                    "best_probs": [0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
                },
                fdir / "best.pt",
            )

        evaluate_saved_checkpoints(ckpt_root, out_csv, threshold_protocol="oof_other_folds")
        n_first = len(pd.read_csv(out_csv))
        # Calling a second time must upsert, not double the row count
        evaluate_saved_checkpoints(ckpt_root, out_csv, threshold_protocol="oof_other_folds")
        df_second = pd.read_csv(out_csv)
        assert len(df_second) == n_first
        assert set(df_second["threshold_source"]) == {"oof_other_folds"}


# ---------------------------------------------------------------------------
# P0.3 — Clinical-Only MLP & Clinical Dropout Anti-Collapse
# ---------------------------------------------------------------------------


class TestClinicalOnlyMLPAndDropout:
    def test_clinical_only_mlp_forward_and_gradients(self):
        net = ClinicalOnlyMLPNet(in_features=4, hidden_dim=64, fusion_dim=128, dropout=0.15)
        x = torch.randn(5, 4)
        logits = net(x)
        assert logits.shape == (5, 2)
        logits.sum().backward()
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert len(grads) == len(list(net.parameters()))

    def test_train_clinical_mlp_one_fold_learns_separable_data(self):
        rng = np.random.default_rng(0)
        X_tr = rng.normal(size=(120, 4)).astype(np.float32)
        y_tr = (X_tr[:, 0] + 0.8 * X_tr[:, 1] > 0.2).astype(np.int64)
        X_va = rng.normal(size=(40, 4)).astype(np.float32)
        y_va = (X_va[:, 0] + 0.8 * X_va[:, 1] > 0.2).astype(np.int64)

        auroc, best_p, last_p = train_clinical_mlp_one_fold(
            X_tr,
            y_tr,
            X_va,
            y_va,
            device=torch.device("cpu"),
            n_epochs=15,
            batch_size=16,
            learning_rate=5e-3,
        )
        assert auroc > 0.80
        assert best_p.shape == (40,) and last_p.shape == (40,)

    def test_train_one_fold_supports_clinical_dropout_prob(self):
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
        imgs = torch.randn(4, 3, 16, 32, 32)
        clin = torch.randn(4, 4)
        labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        loader = DataLoader(TensorDataset(imgs, clin, labels), batch_size=2)

        auroc, probs, lbls = train_one_fold(
            model,
            loader,
            loader,
            device=torch.device("cpu"),
            n_epochs=1,
            class_weight_pos=2.5,
            learning_rate=1e-3,
            weight_decay=1e-5,
            modality_dropout_prob=0.15,
            clinical_dropout_prob=0.50,
        )
        assert 0.0 <= auroc <= 1.0
        assert len(probs) == 4 and len(lbls) == 4
