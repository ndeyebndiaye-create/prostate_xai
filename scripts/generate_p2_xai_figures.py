"""
Generate publication-grade 300-DPI English static figures for Priority P2
(Quantitative XAI H3/H4, Table A.1 metrics, SHAP vs M0 correlation, and MC Dropout AURC).

Outputs saved to `docs/figures/`:
1. `p2_xai_localization_and_faithfulness.png`
2. `p2_shap_m0_and_mc_aurc.png`

Usage:
    python3 -m scripts.generate_p2_xai_figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SHORT_LABELS = {
    "phase4_segresnet_cross_attention": "M5 (Image Only)",
    "phase5_c7_cross_attention_clinical": "M8 (C7 96×96×16)",
    "phase5_c7_cross_attention_clinical_hires": "M8 Hi-Res (128×128×20)",
    "phase5_c7_cross_attention_clinical_hires_moddrop": "M8 Hi-Res ModDrop",
}

MODEL_COLORS = {
    "phase4_segresnet_cross_attention": "#2b5c8f",
    "phase5_c7_cross_attention_clinical": "#1b9e77",
    "phase5_c7_cross_attention_clinical_hires": "#117864",
    "phase5_c7_cross_attention_clinical_hires_moddrop": "#8e44ad",
}


def _setup_style() -> None:
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
        }
    )


def plot_localization_and_faithfulness() -> None:
    path = RESULTS_DIR / "p2_xai_5fold_quantitative.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    sub = df[df["fold"].astype(str) == "summary_mean"].reset_index(drop=True)
    if sub.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    x = np.arange(len(sub))
    labels = [SHORT_LABELS.get(e, e) for e in sub["experiment"]]

    # Panel A: Pointing Accuracy (Human Expert vs AI masks) & Map-vs-Mask AUC
    w = 0.25
    b1 = axes[0].bar(x - w, sub["pointing_human_t2w"], w, label="Pointing Acc (Human Expert)", color="#1b9e77", edgecolor="black")
    b2 = axes[0].bar(x, sub["pointing_ai_t2w"], w, label="Pointing Acc (AI Bosma22a)", color="#2b5c8f", edgecolor="black")
    b3 = axes[0].bar(x + w, sub["map_mask_auc_human"], w, label="Map-vs-Mask AUC (Human)", color="#e67e22", edgecolor="black")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0].axhline(0.50, color="gray", linestyle=":", linewidth=1.2, label="Random AUC (0.50)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.8, fontweight="bold")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("5-Fold Mean Score")
    axes[0].set_title("A. Spatial Localization (Human vs. AI Masks)")
    axes[0].legend(fontsize=8.0, loc="upper right", frameon=True)

    # Panel B: Deletion vs Insertion AUC (Petsiuk et al. 2018)
    w2 = 0.34
    bd = axes[1].bar(x - w2 / 2, sub["deletion_auc"], w2, label="Deletion AUC (↓ more faithful)", color="#c0392b", edgecolor="black", alpha=0.85)
    bi = axes[1].bar(x + w2 / 2, sub["insertion_auc"], w2, label="Insertion AUC (↑ more faithful)", color="#27ae60", edgecolor="black", alpha=0.85)
    for bars in (bd, bi):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.8, fontweight="bold")
    axes[1].set_ylim(0.0, max(sub["deletion_auc"].max(), sub["insertion_auc"].max()) + 0.14)
    axes[1].set_ylabel("Integrated CsPCa Probability (AUC)")
    axes[1].set_title("B. Faithfulness: Deletion vs. Insertion AUC")
    axes[1].legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel C: Sanity Check (Weight Randomization ρ) & Cross-Fold Stability ρ
    bs1 = axes[2].bar(x - w2 / 2, sub["sanity_rand_spearman"], w2, label="Sanity Check: Weight Rand. ρ (↓ better)", color="#7f8c8d", edgecolor="black")
    bs2 = axes[2].bar(x + w2 / 2, sub["stability_fold_spearman"], w2, label="Cross-Fold Stability ρ (↑ better)", color="#8e44ad", edgecolor="black")
    for bars in (bs1, bs2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                axes[2].text(bar.get_x() + bar.get_width() / 2, h + (0.015 if h >= 0 else -0.045), f"{h:+.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[2].axhline(0.0, color="black", linewidth=1.0)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=20, ha="right", fontsize=8.8, fontweight="bold")
    axes[2].set_ylim(-0.25, 0.85)
    axes[2].set_ylabel("Spearman Rank Correlation (ρ)")
    axes[2].set_title("C. Sanity Check (Adebayo) & Cross-Fold Stability")
    axes[2].legend(fontsize=8.0, loc="upper right", frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "p2_xai_localization_and_faithfulness.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[p2_figures] Saved -> {out}")


def plot_shap_m0_and_mc_aurc() -> None:
    q_path = RESULTS_DIR / "p2_xai_5fold_quantitative.csv"
    s_path = RESULTS_DIR / "p2_shap_vs_m0_correlation.csv"
    if not q_path.exists() or not s_path.exists():
        return

    df_q = pd.read_csv(q_path)
    sub_q = df_q[df_q["fold"].astype(str) == "summary_mean"].reset_index(drop=True)
    df_s = pd.read_csv(s_path)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))

    # Panel A: Exact Clinical SHAP Mean |φ_j| vs M0 LogReg |β_j| (normalized to sum=1 for side-by-side comparison)
    feats = ["patient_age", "log_psa", "psad", "prostate_volume"]
    feat_labels = ["Age", "log(PSA)", "PSAD", "Prostate Vol."]
    x = np.arange(len(feats))
    series = []
    if not df_s.empty:
        m0_vals = np.array([float(df_s.iloc[0][f"m0_abs_beta_{f}"]) for f in feats])
        m0_norm = m0_vals / (m0_vals.sum() + 1e-8)
        series.append(("M0 LogReg |β_j|", m0_norm, "#d35400"))
        for _, r in df_s.iterrows():
            exp = r["experiment"]
            vals = np.array([float(r[f"shap_mean_abs_{f}"]) for f in feats])
            vals_norm = vals / (vals.sum() + 1e-8)
            rho = float(r["global_spearman_rho"])
            pat_rho = float(r["mean_patient_spearman_rho"])
            lbl = f"{SHORT_LABELS.get(exp, exp)} (ρ_g={rho:.2f}, ρ_p={pat_rho:.2f})"
            series.append((lbl, vals_norm, MODEL_COLORS.get(exp, "#2b5c8f")))

    w = 0.78 / max(len(series), 1)
    for j, (lbl, vals, col) in enumerate(series):
        off = (j - (len(series) - 1) / 2) * w
        axes[0].bar(x + off, vals * 100.0, w, label=lbl, color=col, edgecolor="black", alpha=0.88)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(feat_labels, fontsize=9.8, fontweight="bold")
    axes[0].set_ylim(0.0, 56.0)
    axes[0].set_ylabel("Normalized Relative Importance (%)")
    axes[0].set_title("A. Exact Clinical SHAP vs. M0 LogReg Standardized Weights")
    axes[0].legend(fontsize=7.8, loc="upper right", frameon=True)

    # Panel B: MC Dropout Selective Abstention AUROC (0% / 10% / 20%) & AURC annotation
    rates = [0, 10, 20]
    for _, r in sub_q.iterrows():
        exp = r["experiment"]
        vals = [float(r["mc_auroc_abst0"]), float(r["mc_auroc_abst10"]), float(r["mc_auroc_abst20"])]
        aurc_v = float(r["aurc_mc_var"])
        aurc_e = float(r["aurc_entropy"])
        axes[1].plot(
            rates,
            vals,
            marker="o",
            linewidth=2.3,
            markersize=6.5,
            color=MODEL_COLORS.get(exp, "#2b5c8f"),
            label=f"{SHORT_LABELS.get(exp, exp)} | AURC(var)={aurc_v:.3f}, AURC(ent)={aurc_e:.3f}",
        )
    axes[1].set_xticks(rates)
    axes[1].set_xticklabels(["0% Abst.", "10% Abst.", "20% Abst."], fontweight="bold")
    axes[1].set_ylim(0.58, 0.84)
    axes[1].set_xlabel("Selective Abstention Rate (Most Uncertain Cases Referred)")
    axes[1].set_ylabel("5-Fold Mean Retained AUROC (MC Dropout T = 25)")
    axes[1].set_title("B. MC Dropout Selective Abstention & Risk-Coverage AURC")
    axes[1].legend(fontsize=8.0, loc="lower left", frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "p2_shap_m0_and_mc_aurc.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[p2_figures] Saved -> {out}")


def main() -> None:
    _setup_style()
    plot_localization_and_faithfulness()
    plot_shap_m0_and_mc_aurc()


if __name__ == "__main__":
    main()
