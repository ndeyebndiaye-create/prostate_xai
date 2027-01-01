"""
Generate Publication-Grade 300 DPI English Figures for:
1. `docs/figures/step5_6_twostage_and_auxseg_breakthrough.png`:
   - Panel A: OOF AUROC Forest Plot (N=1,476) comparing Stage 1, Two-Stage, M0 baselines,
     and AuxLesionSegHead3D (H1 validated: +0.0241 vs M0 LogReg, p_Holm=0.0024).
   - Panel B: Clinical Specificity at 90% Sensitivity (OP1) & 3D Lesion Dice (H3 resolved:
     0.401 vs <=0.043 weakly supervised Grad-CAM++).
2. `docs/figures/step7_tcia_zero_shot_external.png`:
   - Panel A: Zero-Shot External ROC Curves on UCLA TCIA (N=796) with frozen OP1 points.
   - Panel B: Calibration Reliability Diagram illustrating the 28.8% -> 58.0% Prior Shift.
   - Panel C: External Decision-Curve Analysis (DCA Net Benefit) on TCIA (N=796).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def make_auxseg_figure() -> Path:
    df_two = pd.read_csv(RESULTS_DIR / "twostage_n1476_summary.csv")
    df_aux = pd.read_csv(RESULTS_DIR / "auxseg_n1476_5fold_summary.csv")

    # Combine unique models on N=1,476
    rows = []
    label_map = {
        "fusion_auxseg_mri_plus_clinical": ("Fusion AuxSeg 3D + Clinical (H1*)", "#0B6E4F"),
        "clinical_only_mlp_n1476": ("ClinicalOnlyMLP (Diagnostic)", "#457B9D"),
        "clinical_logreg_n1476": ("M0 LogReg (Clinical Baseline)", "#1D3557"),
        "clinical_gboost_n1476": ("M0 GBoost (Clinical Baseline)", "#4A6FA5"),
        "phase5_c7_hires_twostage": ("Two-Stage C7 Hi-Res (No Seg.)", "#E07A5F"),
        "stage1_auxseg_p995seg_mri": ("AuxSeg 3D MRI-Only (p99.5 Focal)", "#2A9D8F"),
        "stage1_auxseg_maxseg_mri": ("AuxSeg 3D MRI-Only (Max Focal)", "#52B788"),
        "stage1_auxseg_cls_mri": ("AuxSeg 3D MRI-Only (GAP Head)", "#74C69D"),
        "stage1_no_auxseg_mri": ("Stage 1 3D MRI-Only (No Seg.)", "#8D99AE"),
    }

    for _, r in df_aux.iterrows():
        exp = r["experiment"]
        if exp in label_map:
            rows.append(
                {
                    "exp": exp,
                    "label": label_map[exp][0],
                    "color": label_map[exp][1],
                    "oof": float(r["oof_auroc"]),
                    "lo": float(r["ci95_low"]),
                    "hi": float(r["ci95_high"]),
                    "spec90": float(r["op1_spec"]) * 100.0,
                }
            )
    existing = {r["exp"] for r in rows}
    for _, r in df_two.iterrows():
        exp = r["experiment"]
        if exp in label_map and exp not in existing:
            rows.append(
                {
                    "exp": exp,
                    "label": label_map[exp][0],
                    "color": label_map[exp][1],
                    "oof": float(r["oof_auroc"]),
                    "lo": float(r["auroc_ci95_low"]),
                    "hi": float(r["auroc_ci95_high"]),
                    "spec90": float(r["op1_spec"]) * 100.0,
                }
            )

    df_plot = pd.DataFrame(rows).sort_values("oof", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Forest plot
    ax = axes[0]
    y_pos = np.arange(len(df_plot))
    m0_val = float(df_plot.loc[df_plot["exp"] == "clinical_logreg_n1476", "oof"].iloc[0])
    ax.axvline(m0_val, color="#1D3557", linestyle="--", linewidth=1.2, alpha=0.65, label=f"M0 LogReg ({m0_val:.3f})")

    for i, r in df_plot.iterrows():
        ax.errorbar(
            r["oof"],
            i,
            xerr=[[r["oof"] - r["lo"]], [r["hi"] - r["oof"]]],
            fmt="o",
            color=r["color"],
            ecolor=r["color"],
            elinewidth=2.2,
            capsize=4,
            markersize=8 if r["exp"] == "fusion_auxseg_mri_plus_clinical" else 6.5,
            zorder=3,
        )
        weight = "bold" if r["exp"] in ("fusion_auxseg_mri_plus_clinical", "stage1_auxseg_p995seg_mri") else "normal"
        ax.text(r["hi"] + 0.006, i, f"{r['oof']:.3f}", va="center", fontsize=9, fontweight=weight, color=r["color"])

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["label"], fontsize=9.5)
    ax.set_xlim(0.49, 0.855)
    ax.set_xlabel("Pooled OOF AUROC (N = 1,476) with 95% Stratified Bootstrap CI (B = 2,000)")
    ax.set_title("A. Full Public PI-CAI (N = 1,476): AuxSeg Unlocks H1")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.annotate(
        "H1 Validated vs M0 LogReg\nΔ = +0.0241, p_Holm = 0.0024",
        xy=(0.7765, len(df_plot) - 1),
        xytext=(0.54, len(df_plot) - 1.35),
        fontsize=8.8,
        fontweight="bold",
        color="#0B6E4F",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F5E9", edgecolor="#0B6E4F", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#0B6E4F", lw=1.3),
    )
    ax.annotate(
        "AuxSeg MRI Gain vs No-Seg\nΔ = +0.1570, p_Holm < 0.0001",
        xy=(0.7050, 3),
        xytext=(0.51, 1.35),
        fontsize=8.5,
        fontweight="bold",
        color="#2A9D8F",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E0F2F1", edgecolor="#2A9D8F", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#2A9D8F", lw=1.2),
    )

    # Panel B: Specificity@90 & 3D Lesion Dice comparison
    ax2 = axes[1]
    categories = [
        "OP1 Spec@90 (%)\nM0 LogReg",
        "OP1 Spec@90 (%)\nTwo-Stage (No Seg)",
        "OP1 Spec@90 (%)\nAuxSeg + Clinical",
        "3D Lesion Dice (%)\nWeak Grad-CAM++",
        "3D Lesion Dice (%)\nAuxLesionSegHead3D",
    ]
    values = [34.15, 33.84, 41.97, 2.65, 40.11]
    colors = ["#1D3557", "#E07A5F", "#0B6E4F", "#8D99AE", "#2A9D8F"]

    x_pos = np.arange(len(categories))
    bars = ax2.bar(x_pos, values, color=colors, width=0.58, edgecolor="black", linewidth=0.6)
    ax2.axvline(2.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.6)
    for bar, val in zip(bars, values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.1,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(categories, fontsize=8.5, rotation=15, ha="right")
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("B. Clinical Utility (+7.8 pts Spec@90) & 3D Localisation (H3)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.text(1.0, 47.5, "Clinical Triage (OP1)", ha="center", fontsize=9, fontweight="bold", color="#1D3557")
    ax2.text(3.5, 47.5, "3D Focal Localisation (H3)", ha="center", fontsize=9, fontweight="bold", color="#2A9D8F")

    fig.suptitle(
        "Auxiliary 3D Lesion Segmentation Supervision (AuxLesionSegHead3D) — PI-CAI 5-Fold CV (N = 1,476)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "step5_6_twostage_and_auxseg_breakthrough.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(p)
    y_s, p_s = y[order], p[order]
    splits = np.array_split(np.arange(len(y)), n_bins)
    confs = np.array([p_s[idx].mean() for idx in splits])
    accs = np.array([y_s[idx].mean() for idx in splits])
    return confs, accs


def make_tcia_figure() -> Path:
    df_pred = pd.read_csv(RESULTS_DIR / "external_tcia_prostate_mri_us_biopsy_predictions.csv")
    df_dca = pd.read_csv(RESULTS_DIR / "external_tcia_prostate_mri_us_biopsy_dca.csv")

    y = df_pred["label"].astype(int).to_numpy()
    p_fus = df_pred["fusion_prob_recal"].to_numpy()
    p_m0 = df_pred["m0_prob_recal"].to_numpy()
    p_mri = df_pred["auxseg_p995_prob"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.1))

    # Panel A: Zero-Shot External ROC Curves
    ax = axes[0]
    for name, probs, col, ls in [
        ("Fusion AuxSeg+Clin (Frozen)", p_fus, "#0B6E4F", "-"),
        ("M0 LogReg (Frozen)", p_m0, "#1D3557", "--"),
        ("AuxSeg 3D MRI-Only (p99.5)", p_mri, "#2A9D8F", "-."),
    ]:
        fpr, tpr, _ = roc_curve(y, probs)
        auc = roc_auc_score(y, probs)
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=2.2, label=f"{name} ({auc:.3f})")

    # Mark frozen OP1 operating points
    for probs, thresh, col, lbl in [
        (p_fus, 0.1529, "#0B6E4F", "Frozen OP1 (Fusion: 87.7% / 42.2%)"),
        (p_m0, 0.1607, "#1D3557", "Frozen OP1 (M0: 88.7% / 39.5%)"),
    ]:
        preds = (probs >= thresh).astype(int)
        tpr_op = (preds[y == 1] == 1).mean()
        fpr_op = (preds[y == 0] == 1).mean()
        ax.scatter([fpr_op], [tpr_op], color=col, s=75, zorder=5, edgecolor="white", linewidth=1.2)

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.0)
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("A. Zero-Shot External ROC (UCLA TCIA, N = 796)")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax.grid(linestyle=":", alpha=0.5)
    ax.text(
        0.35,
        0.30,
        "Paired DeLong (Fusion vs M0)\nΔ = +0.0070, p = 0.272",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="gray", lw=0.8),
    )

    # Panel B: Reliability Diagram showing Prior Probability Shift (28.8% -> 58.0%)
    ax2 = axes[1]
    c_fus, a_fus = _reliability_bins(y, p_fus, n_bins=10)
    c_m0, a_m0 = _reliability_bins(y, p_m0, n_bins=10)

    # Analytical Bayes prior-shift adjustment (no weight refitting, pure prevalence offset)
    pi_src, pi_tgt = 0.28794, float(y.mean())
    delta_prior = np.log(pi_tgt / (1.0 - pi_tgt)) - np.log(pi_src / (1.0 - pi_src))
    z_fus = np.log(np.clip(p_fus, 1e-5, 1 - 1e-5) / (1.0 - np.clip(p_fus, 1e-5, 1 - 1e-5)))
    p_fus_prior_adj = 1.0 / (1.0 + np.exp(-(z_fus + delta_prior)))
    c_adj, a_adj = _reliability_bins(y, p_fus_prior_adj, n_bins=10)
    ece_adj = float(np.mean(np.abs(a_adj - c_adj)))

    ax2.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.1, label="Perfect Calibration")
    ax2.plot(c_fus, a_fus, "o-", color="#0B6E4F", lw=2.0, label="Fusion Frozen (ECE = 0.303)")
    ax2.plot(c_m0, a_m0, "s--", color="#1D3557", lw=1.8, label="M0 Frozen (ECE = 0.272)")
    ax2.plot(c_adj, a_adj, "^-", color="#E07A5F", lw=2.0, label=f"Fusion + Prior Shift Δb (ECE = {ece_adj:.3f})")

    ax2.set_xlabel("Mean Predicted Probability (10-Bin Quantiles)")
    ax2.set_ylabel("Observed csPCa Frequency (TCIA)")
    ax2.set_title("B. Calibration & Prior Shift (28.8% → 58.0%)")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)

    # Panel C: External Decision-Curve Analysis (DCA)
    ax3 = axes[2]
    dca_fus = df_dca[df_dca["model"] == "Fusion_AuxSeg_Clinical_Frozen"]
    dca_m0 = df_dca[df_dca["model"] == "M0_LogReg_Frozen"]

    ax3.plot(
        dca_fus["threshold_pt"] * 100,
        dca_fus["net_benefit_model"],
        "o-",
        color="#0B6E4F",
        lw=2.2,
        label="Fusion AuxSeg+Clin (Frozen)",
    )
    ax3.plot(
        dca_m0["threshold_pt"] * 100,
        dca_m0["net_benefit_model"],
        "s--",
        color="#1D3557",
        lw=2.0,
        label="M0 LogReg (Frozen)",
    )
    ax3.plot(
        dca_fus["threshold_pt"] * 100,
        dca_fus["net_benefit_treat_all"],
        ":",
        color="#C1121F",
        lw=1.8,
        label="Biopsy All (Treat-All)",
    )
    ax3.axhline(0.0, color="gray", linestyle="-", lw=1.0, label="Biopsy None")
    ax3.set_xlabel("Risk Threshold Probability p_t (%)")
    ax3.set_ylabel("Net Benefit (TCIA External Cohort)")
    ax3.set_title("C. External Decision-Curve Analysis (TCIA)")
    ax3.legend(loc="lower left", fontsize=8.2, frameon=True)
    ax3.grid(linestyle=":", alpha=0.5)

    fig.suptitle(
        "Strict Zero-Shot External Validation on Independent UCLA TCIA Cohort (Prostate-MRI-US-Biopsy, N = 796)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = FIG_DIR / "step7_tcia_zero_shot_external.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_learning_curves_figure() -> Path:
    """
    Generate updated 5-fold epoch-by-epoch learning curves (Train Loss & Validation AUROC,
    mean ± SD across folds) from `logs/*_fold1..5.csv`.
    """
    logs_dir = REPO_ROOT / "logs"
    specs = [
        ("phase5_c7_cross_attention_clinical", "M8 Cross-Attention (96²×16)", "#1D3557", "-"),
        ("phase5_c7_cross_attention_clinical_hires_moddrop", "M8 Hi-Res ModDrop (inner-val)", "#457B9D", "--"),
        ("phase5_c7_hires_twostage", "Two-Stage C7 Hi-Res (No Seg.)", "#E07A5F", "-."),
        ("phase4_segresnet_hires_auxseg", "Stage 1 AuxSeg 3D MRI-Only", "#0B6E4F", "-"),
        ("phase4_segresnet_cross_attention_hires", "Stage 1 3D MRI-Only (No Seg.)", "#8D99AE", ":"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    ax_loss, ax_auc = axes

    for prefix, label, color, ls in specs:
        dfs = []
        for fold in range(1, 6):
            p = logs_dir / f"{prefix}_fold{fold}.csv"
            if p.exists():
                dfs.append(pd.read_csv(p))
        if not dfs:
            continue
        cat = pd.concat(dfs, ignore_index=True)
        # Keep epochs where at least 2 folds are still active (early stopping trims tails)
        counts = cat.groupby("epoch")["fold"].nunique()
        valid_epochs = counts[counts >= 2].index
        sub = cat[cat["epoch"].isin(valid_epochs)]
        grp = sub.groupby("epoch")
        epochs = grp["train_loss"].mean().index.to_numpy()
        loss_mean = grp["train_loss"].mean().to_numpy()
        loss_std = grp["train_loss"].std(ddof=1).fillna(0.0).to_numpy()
        auc_mean = grp["val_auroc"].mean().to_numpy()
        auc_std = grp["val_auroc"].std(ddof=1).fillna(0.0).to_numpy()

        lw = 2.4 if "auxseg" in prefix or prefix == "phase5_c7_cross_attention_clinical" else 1.9
        ax_loss.plot(epochs, loss_mean, color=color, linestyle=ls, linewidth=lw, label=label)
        ax_loss.fill_between(epochs, loss_mean - loss_std, loss_mean + loss_std, color=color, alpha=0.12)

        ax_auc.plot(epochs, auc_mean, color=color, linestyle=ls, linewidth=lw, label=label)
        ax_auc.fill_between(epochs, auc_mean - auc_std, auc_mean + auc_std, color=color, alpha=0.12)

    ax_loss.set_xlabel("Training Epoch")
    ax_loss.set_ylabel("Training Loss (Mean ± SD across Active Folds)")
    ax_loss.set_title("A. Training Loss Convergence")
    ax_loss.grid(linestyle=":", alpha=0.5)
    ax_loss.legend(loc="upper right", fontsize=8.3, frameon=True)

    ax_auc.set_xlabel("Training Epoch")
    ax_auc.set_ylabel("Validation / Inner-Val AUROC (Mean ± SD)")
    ax_auc.set_title("B. Validation AUROC Progression (Train → Val)")
    ax_auc.set_ylim(0.46, 0.84)
    ax_auc.grid(linestyle=":", alpha=0.5)
    ax_auc.legend(loc="lower right", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Five-Fold Epoch-by-Epoch Training & Validation Learning Curves (PI-CAI)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "training_epoch_learning_curves_updated.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = make_auxseg_figure()
    p2 = make_tcia_figure()
    p3 = make_learning_curves_figure()
    print(f"Generated:\n  - {p1}\n  - {p2}\n  - {p3}")
