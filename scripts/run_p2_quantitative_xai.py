"""
Priority P2 — Comprehensive 5-Fold Quantitative XAI & Uncertainty Benchmark (H3 & H4,
Thesis Appendix A.1, Table A.1):

Evaluates 4 key 3D models across ALL 5 folds (`N = 1,180` complete PI-CAI patients):
  1. `phase4_segresnet_cross_attention`                 (M5 — Image-only 3D SegResNet)
  2. `phase5_c7_cross_attention_clinical`               (M8 — 96x96x16 Multimodal)
  3. `phase5_c7_cross_attention_clinical_hires`         (M8 Hi-Res — 128x128x20)
  4. `phase5_c7_cross_attention_clinical_hires_moddrop` (M8 Hi-Res ModDrop — Anti-Collapse)

For each model and fold (1..5):
- Spatial Localization vs PI-CAI lesion masks (reported SEPARATELY for `human_expert` vs `AI`):
  * Pointing Accuracy (T2W, ADC, HBV)
  * Top-10% Overlap Precision & Dice
  * Map-vs-Mask Voxel ROC-AUC
- Faithfulness & Sanity Checks:
  * Occlusion Faithfulness Drop (`Delta_prob`)
  * Deletion AUC (↓) & Insertion AUC (↑) (Petsiuk et al. 2018)
  * Model-Parameter Randomization Sanity Check (Spearman ρ, Adebayo et al. 2018)
- Cross-Fold Spatial Stability:
  * Pairwise Spearman ρ & Cosine similarity across the 5 fold models on shared cases
- Clinical Attribution Fidelity (H3):
  * Exact 16-coalition Clinical SHAP + Additivity error + Spearman rank correlation vs M0 LogReg
- Uncertainty & Selective Prediction (H4):
  * MC Dropout (T = 25) AUROC at 0% / 10% / 20% abstention + AURC / E-AURC (MC variance vs entropy)

Saves clean CSV tables:
  - `results/p2_xai_5fold_quantitative.csv`
  - `results/p2_shap_vs_m0_correlation.csv`
  - Updates `results/xai_and_uncertainty_summary.csv`

Usage:
    python3 -m scripts.run_p2_quantitative_xai --data_root /workspace/data --checkpoints_root /workspace/checkpoints
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import torch
from torch.utils.data import DataLoader

from scripts.run_xai_and_uncertainty import load_lesion_mask_resampled
from src.config import DATA_ROOT
from src.data.multimodal_dataset import (
    CLINICAL_FEATURE_NAMES,
    PicaiMultimodalDataset,
    fit_transform_clinical_features,
)
from src.data.picai_paths import find_complete_patients, load_marksheet, picai_image_path
from src.models.cross_attention_fusion import MultimodalCrossAttentionNet
from src.utils.seed import set_seed
from src.xai.gradcam3d import (
    compute_deletion_insertion_auc,
    compute_heatmap_stability,
    compute_map_vs_mask_auc,
    compute_occlusion_fidelity_drop,
    compute_per_modality_gradcam_pp_3d,
    compute_pointing_accuracy,
    compute_sanity_check_weight_randomization,
    compute_topk_overlap_metrics,
)
from src.xai.mc_dropout import (
    evaluate_mc_dropout_aurc,
    evaluate_selective_abstention,
    mc_dropout_predict,
)
from src.xai.shap_clinical import (
    compute_exact_clinical_shap_on_logit,
    compute_shap_vs_m0_rank_correlation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODELS: list[dict] = [
    {
        "experiment": "phase4_segresnet_cross_attention",
        "use_clinical": False,
        "fusion_mode": "cross_attention",
        "target_shape": (96, 96, 16),
    },
    {
        "experiment": "phase5_c7_cross_attention_clinical",
        "use_clinical": True,
        "fusion_mode": "cross_attention",
        "target_shape": (96, 96, 16),
    },
    {
        "experiment": "phase5_c7_cross_attention_clinical_hires",
        "use_clinical": True,
        "fusion_mode": "cross_attention",
        "target_shape": (128, 128, 20),
    },
    {
        "experiment": "phase5_c7_cross_attention_clinical_hires_moddrop",
        "use_clinical": True,
        "fusion_mode": "cross_attention",
        "target_shape": (128, 128, 20),
    },
]


def _load_model_for_fold(
    ckpt_path: Path,
    use_clinical: bool,
    fusion_mode: str,
    device: torch.device,
) -> MultimodalCrossAttentionNet:
    model = MultimodalCrossAttentionNet(
        modalities=["t2w", "adc", "hbv"],
        use_clinical=use_clinical,
        fusion_mode=fusion_mode,  # type: ignore[arg-type]
    ).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    key = "model_state_dict" if "model_state_dict" in state else "model"
    model.load_state_dict(state[key])
    model.eval()
    return model


def run_p2_benchmark(
    data_root: Path = DATA_ROOT,
    checkpoints_root: Path = Path("/workspace/checkpoints"),
    results_dir: Path = REPO_ROOT / "results",
    max_pos_per_fold: int = 30,
    n_stability_cases: int = 10,
    mc_passes: int = 25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir.mkdir(parents=True, exist_ok=True)

    complete_ids, _ = find_complete_patients(data_root)
    marksheet = load_marksheet(data_root, complete_ids=complete_ids)
    patient_ids = marksheet["patient_id"].tolist()
    labels = marksheet["label"].tolist()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(skf.split(patient_ids, labels))

    # Pick shared positive reference patients (from Fold 1 val) for cross-fold stability
    _, val1_idx = splits[0]
    stability_pids = [patient_ids[i] for i in val1_idx if labels[i] == 1][:n_stability_cases]

    all_quant_rows: list[dict] = []
    all_shap_rows: list[dict] = []
    legacy_summary_rows: list[dict] = []

    for spec in DEFAULT_MODELS:
        exp = spec["experiment"]
        use_clin = bool(spec["use_clinical"])
        fusion_mode = str(spec["fusion_mode"])
        target_shape = tuple(spec["target_shape"])
        exp_dir = checkpoints_root / exp
        if not exp_dir.exists():
            print(f"[P2 XAI] Skipping {exp} (no checkpoints under {exp_dir})")
            continue

        print(f"\n================ P2 5-Fold XAI: {exp} ({target_shape}) ================", flush=True)
        fold_rows: list[dict] = []
        stability_maps_by_fold: dict[int, dict[str, dict[str, np.ndarray]]] = {}

        exp_shap_all: list[dict[str, float]] = []
        exp_x_all: list[np.ndarray] = []
        m0_coefs_folds: list[np.ndarray] = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            ckpt_path = exp_dir / f"fold_{fold_num}" / "best.pt"
            if not ckpt_path.exists():
                continue

            train_ids = [patient_ids[i] for i in train_idx]
            val_ids = [patient_ids[i] for i in val_idx]

            train_clin, val_clin = None, None
            m0_coef = None
            if use_clin:
                train_clin, val_clin, _ = fit_transform_clinical_features(
                    marksheet, train_ids, val_ids
                )
                X_tr = np.stack([train_clin[p] for p in train_ids], axis=0)
                y_tr = np.array([labels[i] for i in train_idx], dtype=np.int64)
                lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
                lr.fit(X_tr, y_tr)
                m0_coef = lr.coef_[0].astype(np.float64)
                m0_coefs_folds.append(m0_coef)

            val_ds = PicaiMultimodalDataset(
                data_root,
                val_ids,
                marksheet,
                modalities=["t2w", "adc", "hbv"],
                target_shape=target_shape,
                align_to_t2w=True,
                clinical_features=val_clin,
            )
            model = _load_model_for_fold(ckpt_path, use_clin, fusion_mode, device)

            # Metrics accumulators
            pt_human = {m: [] for m in ("t2w", "adc", "hbv")}
            pt_ai = {m: [] for m in ("t2w", "adc", "hbv")}
            dice_human, prec_human, auc_human = [], [], []
            dice_ai, prec_ai, auc_ai = [], [], []
            occ_drops, del_aucs, ins_aucs, sanity_rhos = [], [], [], []
            fold_shap_rows: list[dict[str, float]] = []
            fold_x_clin: list[np.ndarray] = []

            n_pos_eval = 0
            for idx in range(len(val_ds)):
                if n_pos_eval >= max_pos_per_fold:
                    break
                item = val_ds[idx]
                if use_clin:
                    vol_t, clin_t, lbl_t = item
                    clin_b = clin_t.unsqueeze(0).to(device)
                else:
                    vol_t, lbl_t = item
                    clin_b = None

                if int(lbl_t.item()) != 1:
                    continue

                vol_b = vol_t.unsqueeze(0).to(device)
                pid = val_ids[idx]
                heatmaps = compute_per_modality_gradcam_pp_3d(
                    model, vol_b, clin=clin_b, percentile_threshold=0.0
                )

                # Occlusion & Deletion/Insertion faithfulness
                drops = compute_occlusion_fidelity_drop(model, vol_b, heatmaps, clin=clin_b)
                occ_drops.append(drops["drop_joint"])
                if n_pos_eval < 12:  # Deletion/Insertion & Sanity check on 12 positives/fold (60 total/model)
                    di = compute_deletion_insertion_auc(model, vol_b, heatmaps, clin=clin_b, n_steps=8)
                    del_aucs.append(float(di["deletion_auc"]))
                    ins_aucs.append(float(di["insertion_auc"]))
                    san = compute_sanity_check_weight_randomization(
                        model, vol_b, heatmaps, clin=clin_b, seed=seed + fold_num * 100 + n_pos_eval
                    )
                    sanity_rhos.append(float(san["sanity_spearman_mean"]))

                # Spatial localization against human_expert and AI masks separately
                t2w_ref = picai_image_path(data_root, pid, "t2w")
                h_mask = load_lesion_mask_resampled(data_root, pid, "human_expert", t2w_ref, target_shape)
                if h_mask is not None:
                    for m in ("t2w", "adc", "hbv"):
                        pt_human[m].append(float(compute_pointing_accuracy(heatmaps[m], h_mask, tolerance_voxels=1)))
                    ov = compute_topk_overlap_metrics(heatmaps["t2w"], h_mask, top_k_fraction=0.10)
                    prec_human.append(ov["topk_precision"])
                    dice_human.append(ov["topk_dice"])
                    m_auc = compute_map_vs_mask_auc(heatmaps["t2w"], h_mask)
                    if np.isfinite(m_auc):
                        auc_human.append(m_auc)

                ai_mask = load_lesion_mask_resampled(data_root, pid, "AI", t2w_ref, target_shape)
                if ai_mask is not None:
                    for m in ("t2w", "adc", "hbv"):
                        pt_ai[m].append(float(compute_pointing_accuracy(heatmaps[m], ai_mask, tolerance_voxels=1)))
                    ov_ai = compute_topk_overlap_metrics(heatmaps["t2w"], ai_mask, top_k_fraction=0.10)
                    prec_ai.append(ov_ai["topk_precision"])
                    dice_ai.append(ov_ai["topk_dice"])
                    m_auc_ai = compute_map_vs_mask_auc(heatmaps["t2w"], ai_mask)
                    if np.isfinite(m_auc_ai):
                        auc_ai.append(m_auc_ai)

                if use_clin and clin_b is not None:
                    sv = compute_exact_clinical_shap_on_logit(model, vol_b, clin_b)
                    fold_shap_rows.append(sv)
                    fold_x_clin.append(clin_t.numpy().astype(np.float64))
                    exp_shap_all.append(sv)
                    exp_x_all.append(clin_t.numpy().astype(np.float64))

                n_pos_eval += 1

            # Cross-fold stability heatmaps on shared reference cases
            stab_clin = None
            if use_clin:
                _, stab_clin, _ = fit_transform_clinical_features(marksheet, train_ids, stability_pids)
            stab_ds = PicaiMultimodalDataset(
                data_root, stability_pids, marksheet, modalities=["t2w", "adc", "hbv"],
                target_shape=target_shape, align_to_t2w=True, clinical_features=stab_clin,
            )
            stability_maps_by_fold[fold_num] = {}
            for s_idx, spid in enumerate(stability_pids):
                item = stab_ds[s_idx]
                if use_clin:
                    svol, sclin, _ = item
                    sclin_b = sclin.unsqueeze(0).to(device)
                else:
                    svol, _ = item
                    sclin_b = None
                stability_maps_by_fold[fold_num][spid] = compute_per_modality_gradcam_pp_3d(
                    model, svol.unsqueeze(0).to(device), clin=sclin_b, percentile_threshold=0.0
                )

            # MC Dropout (T = 25) + AURC over full validation fold
            val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))
            mc_mean_p, mc_var_p, mc_ent, mc_lbls = [], [], [], []
            for batch in val_loader:
                if use_clin:
                    b_img, b_clin, b_lbl = batch
                else:
                    b_img, b_lbl = batch
                    b_clin = None
                mc_out = mc_dropout_predict(model, b_img, clin=b_clin, n_passes=mc_passes)
                mc_mean_p.extend(mc_out["mean_prob"].tolist())
                mc_var_p.extend(mc_out["var_prob"].tolist())
                mc_ent.extend(mc_out["entropy"].tolist())
                mc_lbls.extend(b_lbl.tolist())

            abst_curve = evaluate_selective_abstention(mc_lbls, mc_mean_p, mc_var_p)
            aurc_out = evaluate_mc_dropout_aurc(mc_lbls, mc_mean_p, mc_var_p, mc_ent, threshold=0.5)

            # SHAP vs M0 per-fold rank correlation
            shap_corr = (
                compute_shap_vs_m0_rank_correlation(
                    fold_shap_rows, m0_coef, np.stack(fold_x_clin, axis=0)
                )
                if (use_clin and m0_coef is not None and fold_shap_rows)
                else {}
            )

            def _mean_or_nan(vals: list[float]) -> float:
                return float(np.mean(vals)) if vals else float("nan")

            row = {
                "experiment": exp,
                "fold": str(fold_num),
                "n_pos_eval": n_pos_eval,
                "n_human_masks": len(pt_human["t2w"]),
                "n_ai_masks": len(pt_ai["t2w"]),
                "pointing_human_t2w": round(_mean_or_nan(pt_human["t2w"]), 6),
                "pointing_human_adc": round(_mean_or_nan(pt_human["adc"]), 6),
                "pointing_human_hbv": round(_mean_or_nan(pt_human["hbv"]), 6),
                "pointing_ai_t2w": round(_mean_or_nan(pt_ai["t2w"]), 6),
                "pointing_ai_adc": round(_mean_or_nan(pt_ai["adc"]), 6),
                "pointing_ai_hbv": round(_mean_or_nan(pt_ai["hbv"]), 6),
                "topk10_prec_human": round(_mean_or_nan(prec_human), 6),
                "topk10_dice_human": round(_mean_or_nan(dice_human), 6),
                "map_mask_auc_human": round(_mean_or_nan(auc_human), 6),
                "topk10_prec_ai": round(_mean_or_nan(prec_ai), 6),
                "topk10_dice_ai": round(_mean_or_nan(dice_ai), 6),
                "map_mask_auc_ai": round(_mean_or_nan(auc_ai), 6),
                "occlusion_drop_joint": round(_mean_or_nan(occ_drops), 6),
                "deletion_auc": round(_mean_or_nan(del_aucs), 6),
                "insertion_auc": round(_mean_or_nan(ins_aucs), 6),
                "sanity_rand_spearman": round(_mean_or_nan(sanity_rhos), 6),
                "stability_fold_spearman": np.nan,
                "stability_fold_cosine": np.nan,
                "mc_auroc_abst0": round(float(abst_curve[0]["auroc_retained"]), 6),
                "mc_auroc_abst10": round(float(abst_curve[2]["auroc_retained"]), 6),
                "mc_auroc_abst20": round(float(abst_curve[4]["auroc_retained"]), 6),
                "aurc_mc_var": round(aurc_out["aurc_mc_var"], 6),
                "e_aurc_mc_var": round(aurc_out["e_aurc_mc_var"], 6),
                "aurc_entropy": round(aurc_out["aurc_entropy"], 6),
                "shap_m0_global_rho": round(float(shap_corr.get("global_spearman_rho", np.nan)), 6),
                "shap_m0_patient_rho": round(float(shap_corr.get("mean_patient_spearman_rho", np.nan)), 6),
                "shap_max_additivity_err": round(float(shap_corr.get("max_additivity_error", np.nan)), 8),
            }
            fold_rows.append(row)
            all_quant_rows.append(row)
            print(
                f"  [Fold {fold_num}] Pt(Hum T2W)={row['pointing_human_t2w']:.3f} (n={row['n_human_masks']}) | "
                f"Pt(AI T2W)={row['pointing_ai_t2w']:.3f} (n={row['n_ai_masks']}) | "
                f"MapAUC(H)={row['map_mask_auc_human']:.3f} | Occ={row['occlusion_drop_joint']:+.5f} | "
                f"Del={row['deletion_auc']:.3f} Ins={row['insertion_auc']:.3f} | "
                f"Sanityρ={row['sanity_rand_spearman']:+.3f} | AURC(var)={row['aurc_mc_var']:.4f}",
                flush=True,
            )

            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Cross-fold stability across all pairs of folds (10 pairs for 5 folds)
        pair_rhos, pair_cos = [], []
        fkeys = sorted(stability_maps_by_fold.keys())
        for f1, f2 in combinations(fkeys, 2):
            for spid in stability_pids:
                for m in ("t2w", "adc", "hbv"):
                    sim = compute_heatmap_stability(
                        stability_maps_by_fold[f1][spid][m],
                        stability_maps_by_fold[f2][spid][m],
                    )
                    pair_rhos.append(sim["spearman_rho"])
                    pair_cos.append(sim["cosine_sim"])
        mean_stab_rho = float(np.mean(pair_rhos)) if pair_rhos else float("nan")
        mean_stab_cos = float(np.mean(pair_cos)) if pair_cos else float("nan")

        # Summary mean row across 5 folds
        if fold_rows:
            df_f = pd.DataFrame(fold_rows)
            summary_row: dict = {"experiment": exp, "fold": "summary_mean"}
            for col in df_f.columns:
                if col in ("experiment", "fold"):
                    continue
                if col in ("n_pos_eval", "n_human_masks", "n_ai_masks"):
                    summary_row[col] = int(df_f[col].sum())
                elif col == "stability_fold_spearman":
                    summary_row[col] = round(mean_stab_rho, 6)
                elif col == "stability_fold_cosine":
                    summary_row[col] = round(mean_stab_cos, 6)
                else:
                    vals = pd.to_numeric(df_f[col], errors="coerce").dropna()
                    summary_row[col] = round(float(vals.mean()), 6) if len(vals) else np.nan
            all_quant_rows.append(summary_row)

            legacy_summary_rows.append(
                {
                    "experiment": exp,
                    "fold": "5fold_mean",
                    "n_xai_positive_cases": summary_row["n_pos_eval"],
                    "mean_occlusion_drop_joint": summary_row["occlusion_drop_joint"],
                    "pointing_acc_human_t2w": summary_row["pointing_human_t2w"],
                    "pointing_acc_ai_t2w": summary_row["pointing_ai_t2w"],
                    "mc_auroc_T25_abst0": summary_row["mc_auroc_abst0"],
                    "mc_auroc_T25_abst10": summary_row["mc_auroc_abst10"],
                    "mc_auroc_T25_abst20": summary_row["mc_auroc_abst20"],
                }
            )

        # Global SHAP vs M0 summary across all 5 folds
        if use_clin and exp_shap_all and m0_coefs_folds:
            mean_m0_beta = np.mean(np.stack(m0_coefs_folds, axis=0), axis=0)
            glob_corr = compute_shap_vs_m0_rank_correlation(
                exp_shap_all, mean_m0_beta, np.stack(exp_x_all, axis=0)
            )
            phi_mat = np.array(
                [[float(r[f]) for f in CLINICAL_FEATURE_NAMES] for r in exp_shap_all],
                dtype=np.float64,
            )
            mean_abs = np.mean(np.abs(phi_mat), axis=0)
            shap_summary = {
                "experiment": exp,
                "n_patients_5fold": len(exp_shap_all),
                **{f"shap_mean_abs_{f}": round(float(mean_abs[i]), 6) for i, f in enumerate(CLINICAL_FEATURE_NAMES)},
                **{f"m0_abs_beta_{f}": round(float(abs(mean_m0_beta[i])), 6) for i, f in enumerate(CLINICAL_FEATURE_NAMES)},
                "global_spearman_rho": round(glob_corr["global_spearman_rho"], 6),
                "global_spearman_p": round(glob_corr["global_spearman_p"], 6),
                "mean_patient_spearman_rho": round(glob_corr["mean_patient_spearman_rho"], 6),
                "mean_patient_pearson_r": round(glob_corr["mean_patient_pearson_r"], 6),
                "max_additivity_error": round(glob_corr["max_additivity_error"], 8),
            }
            all_shap_rows.append(shap_summary)

    df_quant = pd.DataFrame(all_quant_rows)
    df_shap = pd.DataFrame(all_shap_rows)
    df_quant.to_csv(results_dir / "p2_xai_5fold_quantitative.csv", index=False)
    df_shap.to_csv(results_dir / "p2_shap_vs_m0_correlation.csv", index=False)

    # Also update legacy summary CSV cleanly (upsert)
    legacy_path = results_dir / "xai_and_uncertainty_summary.csv"
    df_leg_new = pd.DataFrame(legacy_summary_rows)
    if legacy_path.exists():
        df_leg_old = pd.read_csv(legacy_path)
        df_leg = pd.concat([df_leg_old, df_leg_new], ignore_index=True)
    else:
        df_leg = df_leg_new
    df_leg["fold"] = df_leg["fold"].astype(str)
    df_leg = df_leg.drop_duplicates(subset=["experiment", "fold"], keep="last")
    df_leg.to_csv(legacy_path, index=False)

    print("\n=== P2 5-FOLD QUANTITATIVE XAI SUMMARY ===")
    sum_view = df_quant[df_quant["fold"] == "summary_mean"]
    print(
        sum_view[
            [
                "experiment",
                "n_human_masks",
                "n_ai_masks",
                "pointing_human_t2w",
                "pointing_ai_t2w",
                "topk10_dice_human",
                "map_mask_auc_human",
                "occlusion_drop_joint",
                "deletion_auc",
                "insertion_auc",
                "sanity_rand_spearman",
                "stability_fold_spearman",
                "aurc_mc_var",
            ]
        ].to_string(index=False)
    )
    if not df_shap.empty:
        print("\n=== P2 EXACT CLINICAL SHAP vs M0 LOGREG RANK CORRELATION ===")
        print(df_shap.to_string(index=False))

    return df_quant, df_shap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Priority P2: 5-Fold Quantitative XAI & Uncertainty Suite.")
    parser.add_argument("--data_root", type=Path, default=DATA_ROOT)
    parser.add_argument("--checkpoints_root", type=Path, default=Path("/workspace/checkpoints"))
    parser.add_argument("--results_dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--max_pos_per_fold", type=int, default=30)
    parser.add_argument("--mc_passes", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_p2_benchmark(
        data_root=args.data_root,
        checkpoints_root=args.checkpoints_root,
        results_dir=args.results_dir,
        max_pos_per_fold=args.max_pos_per_fold,
        mc_passes=args.mc_passes,
        seed=args.seed,
    )
