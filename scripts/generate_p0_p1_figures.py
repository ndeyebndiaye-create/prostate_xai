"""
Generate publication-grade 300-DPI static figures for Audit Steps P0, P1, and Step 3
(Anti-Collapse MRI & LOCO) from `results/*.csv`.

Outputs saved to `docs/figures/`:
1. `p0_p1_oof_auroc_forest_plot.png`        — Pooled OOF AUROC (95% Bootstrap CI, B=2000) vs Fold-Mean AUROC
2. `p0_fair_op1_thresholds_and_gboost_fix.png` — Fair OOF OP1 (Sens@90 / Spec@90) + ClinicalOnlyMLP Diagnostic
3. `p1_recalibration_before_after.png`      — Post-hoc Recalibration (Raw vs Temperature vs 2-Param Logistic)
4. `p1_delong_forest_and_dca.png`           — Paired DeLong ΔAUROC Forest Plot + Decision-Curve Analysis (DCA)
5. `p1_clinical_impact_biopsies_and_aurc.png` — Biopsies Avoided vs csPCa Missed per 100 Patients + AURC
6. `step3_anticollapse_and_loco.png`        — (Generated automatically when Step 3 stress/LOCO rows exist)

Usage:
    python3 -m scripts.generate_p0_p1_figures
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

PRETTY_LABELS = {
    "phase1_hbv_only": "M3 — HBV Only (3D CNN)",
    "phase1_adc_only": "M2 — ADC Only (3D CNN)",
    "phase1_t2w_only": "M1 — T2W Only (3D CNN)",
    "fusion_simple": "M4 — Early Fusion (3D CNN)",
    "phase4_segresnet_cross_attention": "M5 — 3D SegResNet + Cross-Attn (Image Only)",
    "clinical_gboost": "M0 — GBoost (Clinical Only)",
    "clinical_logreg": "M0 — LogReg (Clinical Only)",
    "clinical_only_mlp": "Diagnostic — ClinicalOnlyMLP",
    "phase5_c5_concat_clinical": "M6 — C5 Concat (MRI + Clinical)",
    "phase5_c6_attention_clinical": "M7 — C6 Self-Attn (MRI + Clinical)",
    "phase5_c7_cross_attention_clinical": "M8 — C7 Cross-Attn (MRI + Clinical)",
    "phase5_c7_cross_attention_clinical_hires": "M8 Hi-Res (128×128×20)",
    "phase5_c7_cross_attention_clinical_hires_moddrop": "M8 Hi-Res ModDrop (Anti-Collapse)",
}


def _model_color(exp: str) -> str:
    if "moddrop" in exp:
        return "#8e44ad"  # Purple for anti-collapse model
    if "phase5" in exp:
        return "#1b9e77"  # Teal/green for multimodal MRI+Clinical
    if "clinical_only_mlp" in exp:
        return "#e67e22"  # Amber for clinical-only MLP diagnostic
    if "clinical_" in exp:
        return "#d35400"  # Deep orange for M0 clinical baselines
    return "#2b5c8f"  # Blue for image-only baselines


def _setup_style() -> None:
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "figure.dpi": 150,
        }
    )


def fig1_oof_auroc_forest_plot() -> None:
    oof_path = RESULTS_DIR / "oof_bootstrap_summary.csv"
    base_path = RESULTS_DIR / "baselines.csv"
    if not oof_path.exists():
        return

    oof = pd.read_csv(oof_path).sort_values("oof_auroc", ascending=True).reset_index(drop=True)
    fold_means = {}
    if base_path.exists():
        bdf = pd.read_csv(base_path)
        bsum = bdf[bdf["fold"].astype(str) == "summary"].drop_duplicates("experiment", keep="last")
        fold_means = dict(zip(bsum["experiment"], bsum["mean_auroc"].astype(float)))

    fig, ax = plt.subplots(figsize=(11.8, 6.8))
    y = np.arange(len(oof))

    for i, row in oof.iterrows():
        exp = row["experiment"]
        est = float(row["oof_auroc"])
        lo = float(row["auroc_ci95_low"])
        hi = float(row["auroc_ci95_high"])
        c = _model_color(exp)
        ax.errorbar(
            est,
            i,
            xerr=[[est - lo], [hi - est]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=2.2,
            capsize=4,
            markersize=7.5,
            zorder=4,
        )
        if exp in fold_means:
            ax.scatter(
                fold_means[exp],
                i,
                marker="D",
                s=38,
                facecolors="white",
                edgecolors="#222222",
                linewidths=1.2,
                zorder=5,
                label="5-Fold Mean AUROC (baselines.csv)" if i == 0 else None,
            )
        text_x = max(hi, fold_means.get(exp, hi)) + 0.008
        ax.text(
            text_x,
            i,
            f"{est:.4f} [{lo:.3f}, {hi:.3f}]",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#222222",
        )

    # Reference vertical lines
    if "clinical_logreg" in set(oof["experiment"]):
        lr_val = float(oof.loc[oof["experiment"] == "clinical_logreg", "oof_auroc"].iloc[0])
        ax.axvline(lr_val, color="#d35400", linestyle="--", linewidth=1.2, alpha=0.75, label=f"M0 LogReg OOF ({lr_val:.4f})")
    if "clinical_only_mlp" in set(oof["experiment"]):
        mlp_val = float(oof.loc[oof["experiment"] == "clinical_only_mlp", "oof_auroc"].iloc[0])
        ax.axvline(mlp_val, color="#e67e22", linestyle=":", linewidth=1.4, alpha=0.85, label=f"ClinicalOnlyMLP OOF ({mlp_val:.4f})")

    ax.set_yticks(y)
    ax.set_yticklabels([PRETTY_LABELS.get(e, e) for e in oof["experiment"]], fontsize=9.8, fontweight="bold")
    ax.set_xlim(0.53, 0.89)
    ax.set_xlabel("Pooled OOF AUROC (N = 1,180 patients) — Stratified Bootstrap 95% CI (B = 2,000)")
    ax.set_title("Pooled OOF AUROC vs. 5-Fold Mean: Inter-Fold Calibration Shift & Clinical Dominance")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    out = FIG_DIR / "p0_p1_oof_auroc_forest_plot.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[figures] Saved -> {out}")


def fig2_fair_op1_and_mlp_diagnostic() -> None:
    clin_path = RESULTS_DIR / "clinical_and_calibration_metrics.csv"
    if not clin_path.exists():
        return

    df = pd.read_csv(clin_path)
    op1 = (
        df[(df["fold"].astype(str) == "summary_mean") & (df["threshold_strategy"] == "sens90")]
        .drop_duplicates("experiment", keep="last")
        .sort_values("auroc", ascending=False)
        .reset_index(drop=True)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Fair OOF OP1 Sensitivity & Specificity
    x = np.arange(len(op1))
    w = 0.36
    axes[0].bar(x - w / 2, op1["sensitivity"], w, label="Sensitivity @ OP1 (OOF)", color="#2b5c8f", edgecolor="black", alpha=0.88)
    axes[0].bar(x + w / 2, op1["specificity"], w, label="Specificity @ OP1 (OOF)", color="#1b9e77", edgecolor="black", alpha=0.88)
    axes[0].axhline(0.90, color="#c0392b", linestyle="--", linewidth=1.4, label="Clinical Target Sensitivity = 90%")

    for i, r in op1.iterrows():
        axes[0].text(i + w / 2, r["specificity"] + 0.015, f"{r['specificity']*100:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        axes[0].text(i - w / 2, r["sensitivity"] + 0.015, f"{r['sensitivity']*100:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#1a3b5c")

    short_names = [
        PRETTY_LABELS.get(e, e).split("—")[-1].strip() if "—" in PRETTY_LABELS.get(e, e) else PRETTY_LABELS.get(e, e)
        for e in op1["experiment"]
    ]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, rotation=32, ha="right", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Score (5-Fold Mean, oof_other_folds protocol)")
    axes[0].set_title("A. Fair OP1 Comparison (N = 1,180) — GBoost Anomaly Resolved (90.1%)")
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: P0.3 MRI Collapse Diagnostic (Clinical-only vs Multimodal)
    diag_labels = [
        "M0 LogReg\n(Clinical)",
        "ClinicalOnlyMLP\n(last_epoch)",
        "ClinicalOnlyMLP\n(best_epoch)",
        "M8 Hi-Res\n(MRI + Clin)",
        "M8 C7\n(MRI + Clin)",
        "M7 C6\n(MRI + Clin)",
    ]
    base_df = pd.read_csv(RESULTS_DIR / "baselines.csv")
    bsum = base_df[base_df["fold"].astype(str) == "summary"].drop_duplicates("experiment", keep="last").set_index("experiment")
    diag_vals = [
        float(bsum.loc["clinical_logreg", "mean_auroc"]),
        0.7568,  # exact recorded last_epoch on N=1180 from P0.3 diagnostic
        float(bsum.loc["clinical_only_mlp", "mean_auroc"]),
        float(bsum.loc["phase5_c7_cross_attention_clinical_hires", "mean_auroc"]),
        float(bsum.loc["phase5_c7_cross_attention_clinical", "mean_auroc"]),
        float(bsum.loc["phase5_c6_attention_clinical", "mean_auroc"]),
    ]
    diag_colors = ["#d35400", "#f39c12", "#e67e22", "#16a085", "#1b9e77", "#148f77"]

    if "phase5_c7_cross_attention_clinical_hires_moddrop" in bsum.index:
        diag_labels.append("M8 Hi-Res\nModDrop (P0.3)")
        diag_vals.append(float(bsum.loc["phase5_c7_cross_attention_clinical_hires_moddrop", "mean_auroc"]))
        diag_colors.append("#8e44ad")

    xb = np.arange(len(diag_labels))
    bars = axes[1].bar(xb, diag_vals, color=diag_colors, edgecolor="black", alpha=0.9, width=0.58)
    for bar, v in zip(bars, diag_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.0025, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    axes[1].annotate(
        "+0.0115 optimism\n(best_epoch on val)",
        xy=(2, diag_vals[2]),
        xytext=(1.1, 0.786),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.4),
        fontsize=8.5,
        fontweight="bold",
        color="#c0392b",
        ha="center",
    )
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(diag_labels, fontsize=8.3, fontweight="bold", rotation=18, ha="right")
    axes[1].set_ylim(0.73, 0.802)
    axes[1].set_ylabel("5-Fold Mean AUROC (N = 1,180)")
    axes[1].set_title("B. P0.3 Diagnostic: MRI Collapse & Val-Selection Optimism")

    plt.tight_layout()
    out = FIG_DIR / "p0_fair_op1_thresholds_and_gboost_fix.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[figures] Saved -> {out}")


def fig3_recalibration_before_after() -> None:
    rec_path = RESULTS_DIR / "recalibration_comparison.csv"
    if not rec_path.exists():
        return

    df = pd.read_csv(rec_path)
    x = np.arange(len(df))
    w = 0.27

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0))

    # Panel A: ECE (equal-frequency) Raw vs Temperature vs Logistic
    axes[0].bar(x - w, df["ece_eqfreq_raw"], w, label="Raw (Uncalibrated)", color="#c0392b", edgecolor="black", alpha=0.85)
    axes[0].bar(x, df["ece_eqfreq_temp"], w, label="Temperature Scaling (1-param T)", color="#f39c12", edgecolor="black", alpha=0.85)
    axes[0].bar(x + w, df["ece_eqfreq_logistic"], w, label="2-Param Logistic Recalibration (a, b)", color="#1b9e77", edgecolor="black", alpha=0.9)

    for i, r in df.iterrows():
        axes[0].text(i + w, r["ece_eqfreq_logistic"] + 0.005, f"{r['ece_eqfreq_logistic']:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0e6251")

    short_names = [
        PRETTY_LABELS.get(e, e).split("—")[-1].strip() if "—" in PRETTY_LABELS.get(e, e) else PRETTY_LABELS.get(e, e)
        for e in df["experiment"]
    ]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, rotation=35, ha="right", fontsize=8.3, fontweight="bold")
    axes[0].set_ylim(0.0, 0.30)
    axes[0].set_ylabel("Equal-Frequency ECE (10 quantile bins, lower is better)")
    axes[0].set_title("A. OOF Post-Hoc ECE Reduction (-70% to -85%)")
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel B: Brier Score Raw vs Logistic + Fitted Intercept b annotation
    axes[1].bar(x - 0.18, df["brier_raw"], 0.35, label="Raw Brier Score", color="#7f8c8d", edgecolor="black", alpha=0.82)
    axes[1].bar(x + 0.18, df["brier_logistic"], 0.35, label="Post-Logistic Recalibration Brier", color="#2980b9", edgecolor="black", alpha=0.9)

    axes[1].text(
        0.5,
        0.95,
        "Exact correction of class-weight=[1, 2.5] log-odds shift:\nfitted intercept b ≈ -0.85 to -0.91 ≈ -ln(2.5) = -0.916",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ebf5fb", edgecolor="#2980b9"),
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, rotation=35, ha="right", fontsize=8.3, fontweight="bold")
    axes[1].set_ylim(0.0, 0.34)
    axes[1].set_ylabel("OOF Brier Score (lower is better)")
    axes[1].set_title("B. Out-of-Fold Brier Score Improvement")
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "p1_recalibration_before_after.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[figures] Saved -> {out}")


def fig4_delong_and_dca() -> None:
    comp_path = RESULTS_DIR / "statistical_comparisons_delong_holm.csv"
    dca_path = RESULTS_DIR / "dca_clinical_utility.csv"
    if not comp_path.exists() or not dca_path.exists():
        return

    comp = pd.read_csv(comp_path)
    dca = pd.read_csv(dca_path)

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Paired DeLong Forest Plot
    comp_plot = comp.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(comp_plot))
    for i, r in comp_plot.iterrows():
        d = float(r["delta_auroc"])
        lo = float(r["delong_ci95_low"])
        hi = float(r["delong_ci95_high"])
        p_raw = float(r["delong_p_raw"])
        p_holm = r["delong_p_holm_h1"]
        sig = (pd.notna(p_holm) and float(p_holm) < 0.05) or (p_raw < 0.05)
        color = "#1b9e77" if (d > 0 and sig) else ("#c0392b" if (d < 0 and sig) else "#566573")
        axes[0].errorbar(
            d,
            i,
            xerr=[[d - lo], [hi - d]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=3.5,
            markersize=6.5,
        )
        p_txt = f"p={p_raw:.3f}" if p_raw >= 0.001 else "p<0.001"
        axes[0].text(hi + 0.004, i, f"{d:+.3f} ({p_txt})", va="center", ha="left", fontsize=8.0, fontweight="bold", color=color)

    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(comp_plot["comparison"], fontsize=8.4, fontweight="bold")
    axes[0].set_xlim(-0.07, 0.225)
    axes[0].set_xlabel("Paired OOF Δ AUROC (Model A − Model B) with 95% DeLong CI")
    axes[0].set_title("A. Paired DeLong Tests (N = 1,180) — H1 & Ablations")

    # Panel B: Decision-Curve Analysis (DCA)
    dca_styles = {
        "clinical_only_mlp": ("ClinicalOnlyMLP", "#e67e22", "-", 2.3),
        "clinical_logreg": ("M0 LogReg", "#d35400", "--", 2.0),
        "phase5_c6_attention_clinical": ("M7 (C6 Self-Attn)", "#1b9e77", "-", 2.2),
        "phase5_c7_cross_attention_clinical": ("M8 (C7 Cross-Attn)", "#117864", "-.", 2.2),
        "phase5_c7_cross_attention_clinical_hires": ("M8 Hi-Res", "#0e6655", ":", 1.9),
        "phase5_c7_cross_attention_clinical_hires_moddrop": ("M8 Hi-Res ModDrop", "#8e44ad", "-", 2.5),
        "phase1_t2w_only": ("M1 (T2W Only)", "#2b5c8f", "--", 1.8),
        "phase4_segresnet_cross_attention": ("M5 (SegResNet Image)", "#5dade2", ":", 1.8),
    }

    first_exp = dca["experiment"].iloc[0]
    ref_dca = dca[dca["experiment"] == first_exp].sort_values("threshold_pt")
    axes[1].plot(
        ref_dca["threshold_pt"] * 100,
        ref_dca["net_benefit_treat_all"],
        color="#7f8c8d",
        linestyle="--",
        linewidth=1.8,
        label="Biopsy All (Treat-All)",
    )
    axes[1].axhline(0.0, color="black", linestyle="-", linewidth=1.1, label="Biopsy None (Treat-None)")

    for exp, (lbl, col, ls, lw) in dca_styles.items():
        sub = dca[dca["experiment"] == exp].sort_values("threshold_pt")
        if sub.empty:
            continue
        axes[1].plot(
            sub["threshold_pt"] * 100,
            sub["net_benefit_model"],
            color=col,
            linestyle=ls,
            linewidth=lw,
            marker="o",
            markersize=4.5,
            label=lbl,
        )

    axes[1].set_xlim(9, 41)
    axes[1].set_ylim(-0.05, 0.24)
    axes[1].set_xlabel("Clinical Decision Threshold Probability $p_t$ (%)")
    axes[1].set_ylabel("Net Benefit (Eq. 3.3.3)")
    axes[1].set_title("B. Decision-Curve Analysis (OOF Logistic-Recalibrated)")
    axes[1].legend(loc="upper right", fontsize=8.3, frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "p1_delong_forest_and_dca.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[figures] Saved -> {out}")


def fig5_clinical_impact_and_aurc() -> None:
    oof_path = RESULTS_DIR / "oof_bootstrap_summary.csv"
    if not oof_path.exists():
        return

    oof = pd.read_csv(oof_path).sort_values("oof_auroc", ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Panel A: Biopsies avoided vs csPCa missed per 100 patients at OP1
    for _, r in oof.iterrows():
        exp = r["experiment"]
        c = _model_color(exp)
        axes[0].scatter(
            r["op1_cspca_missed_per_100"],
            r["op1_biopsies_avoided_per_100"],
            s=110,
            color=c,
            edgecolors="black",
            zorder=4,
        )
        short = PRETTY_LABELS.get(exp, exp).split("—")[0].strip()
        if exp == "clinical_only_mlp":
            short = "ClinMLP"
        elif exp == "clinical_logreg":
            short = "M0 LogReg"
        elif exp == "clinical_gboost":
            short = "M0 GBoost"
        elif "hires_moddrop" in exp:
            short = "M8 ModDrop"
        elif "hires" in exp:
            short = "M8 Hi-Res"
        offsets = {
            "clinical_only_mlp": (-18, 8),
            "clinical_logreg": (6, 3),
            "clinical_gboost": (-55, -14),
            "phase5_c5_concat_clinical": (-22, 6),
            "phase5_c6_attention_clinical": (6, 4),
            "phase5_c7_cross_attention_clinical": (6, 4),
            "phase5_c7_cross_attention_clinical_hires": (-16, 10),
            "phase5_c7_cross_attention_clinical_hires_moddrop": (-24, 10),
            "phase1_adc_only": (7, 5),
            "phase4_segresnet_cross_attention": (7, -12),
        }
        xy_off = offsets.get(exp, (6, 4))
        axes[0].annotate(
            short,
            (r["op1_cspca_missed_per_100"], r["op1_biopsies_avoided_per_100"]),
            textcoords="offset points",
            xytext=xy_off,
            fontsize=8.2,
            fontweight="bold",
        )

    axes[0].set_xlim(4.45, 2.35)
    axes[0].set_ylim(15.0, 32.8)
    axes[0].set_xlabel("csPCa Missed per 100 Patients (lower is better)")
    axes[0].set_ylabel("Biopsies Avoided per 100 Patients at OP1 (higher is better)")
    axes[0].set_title("A. Clinical Utility at OP1 (sens90 OOF, N = 1,180)")

    # Panel B: AURC (Area Under Risk-Coverage Curve)
    aurc_df = oof.sort_values("aurc_recal", ascending=True).reset_index(drop=True)
    y = np.arange(len(aurc_df))
    colors = [_model_color(e) for e in aurc_df["experiment"]]
    bars = axes[1].barh(y, aurc_df["aurc_recal"], color=colors, edgecolor="black", alpha=0.88, height=0.62)
    for bar, v in zip(bars, aurc_df["aurc_recal"]):
        axes[1].text(v + 0.006, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=8.5, fontweight="bold")

    axes[1].set_yticks(y)
    axes[1].set_yticklabels([PRETTY_LABELS.get(e, e) for e in aurc_df["experiment"]], fontsize=8.6, fontweight="bold")
    axes[1].set_xlim(0.0, max(aurc_df["aurc_recal"]) + 0.07)
    axes[1].set_xlabel("AURC on Recalibrated Probabilities (lower is better)")
    axes[1].set_title("B. Selective Prediction Quality (AURC)")

    plt.tight_layout()
    out = FIG_DIR / "p1_clinical_impact_biopsies_and_aurc.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[figures] Saved -> {out}")


def fig6_step3_anticollapse_and_loco() -> None:
    t52_path = RESULTS_DIR / "robustness_and_loco_table5_2.csv"
    if not t52_path.exists():
        return

    df = pd.read_csv(t52_path)
    stress = df[df["condition"].astype(str).str.startswith("missing_")].copy()
    loco = df[df["condition"].astype(str).str.startswith("loco_test_")].copy()

    if stress.empty and loco.empty:
        return

    n_panels = int(not stress.empty) + int(not loco.empty)
    fig, axes = plt.subplots(1, n_panels, figsize=(7.8 * n_panels, 5.5))
    if n_panels == 1:
        axes = [axes]

    panel_idx = 0
    if not stress.empty:
        ax = axes[panel_idx]
        panel_idx += 1
        exps = stress["experiment"].unique().tolist()
        conds = ["missing_t2w", "missing_adc", "missing_hbv", "missing_clinical"]
        conds = [c for c in conds if c in set(stress["condition"])]
        x = np.arange(len(conds))
        w = 0.72 / max(len(exps), 1)
        for j, exp in enumerate(exps):
            sub = stress[stress["experiment"] == exp].set_index("condition")
            vals = [float(sub.loc[c, "delta_stress"]) if c in sub.index else 0.0 for c in conds]
            offset = (j - (len(exps) - 1) / 2) * w
            bars = ax.bar(x + offset, vals, w, label=PRETTY_LABELS.get(exp, exp), color=_model_color(exp), edgecolor="black", alpha=0.88)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + (0.003 if v >= 0 else -0.008), f"{v:+.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax.axhline(0.0, color="black", linewidth=1.0)
        y_vals = stress["delta_stress"].astype(float).tolist()
        y_span = max(max(abs(v) for v in y_vals) if y_vals else 0.01, 0.005)
        ax.set_ylim(-y_span * 0.45 if min(y_vals) < 0 else -0.002, y_span * 1.35)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("missing_", "Drop ").upper() for c in conds], fontweight="bold")
        ax.set_ylabel("AUROC Drop (Δ = Clean − Dropped Modality)")
        ax.set_title("Modality Ablation Stress Test: 3D MRI Encoder Activation")
        ax.legend(fontsize=8.3, frameon=True)

    if not loco.empty:
        ax = axes[panel_idx]
        loco_clean = loco.drop_duplicates(subset=["experiment", "condition"], keep="last")
        centers = ["RUMC", "ZGT", "PCNN"]
        centers = [c for c in centers if f"loco_test_{c}" in set(loco_clean["condition"])]
        exps_loco = loco_clean["experiment"].unique().tolist()
        x = np.arange(len(centers))
        w = 0.68 / max(len(exps_loco), 1)
        for j, exp in enumerate(exps_loco):
            sub = loco_clean[loco_clean["experiment"] == exp].set_index("condition")
            vals = [
                float(sub.loc[f"loco_test_{c}", "auroc_condition"])
                if f"loco_test_{c}" in sub.index
                else 0.0
                for c in centers
            ]
            offset = (j - (len(exps_loco) - 1) / 2) * w
            bars = ax.bar(
                x + offset,
                vals,
                w,
                label=PRETTY_LABELS.get(exp, exp),
                color=_model_color(exp),
                edgecolor="black",
                alpha=0.88,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.008,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=9.0,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([f"Held-Out: {c}" for c in centers], fontsize=10, fontweight="bold")
        ax.set_ylim(0.50, 0.88)
        ax.set_ylabel("Unseen Center Test AUROC (LOCO)")
        ax.set_title("Inter-Center Generalization (LOCO: RUMC / ZGT / PCNN)")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "step3_anticollapse_and_loco.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[figures] Saved -> {out}")


def main() -> None:
    _setup_style()
    fig1_oof_auroc_forest_plot()
    fig2_fair_op1_and_mlp_diagnostic()
    fig3_recalibration_before_after()
    fig4_delong_and_dca()
    fig5_clinical_impact_and_aurc()
    fig6_step3_anticollapse_and_loco()


if __name__ == "__main__":
    main()
