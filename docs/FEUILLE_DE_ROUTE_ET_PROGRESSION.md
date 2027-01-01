# Feuille de Route, Suivi de Progression et État Réel du Dépôt (`prostate_xai`)

> **Projet de Mémoire — AIMS Sénégal** : *Explainable Multi-Modal Deep Learning Framework for Prostate Cancer Aggressiveness Classification from Multiparametric MRI: Toward Clinically Trustworthy AI for Low-Resource African Settings*  
> **Auteure** : Ndeye Binta NDIAYE — **Superviseur** : Dr Aurelle Tchagna  
> **Dernière mise à jour** : 28 décembre 2026 (branche `feat/audit-p0-p1-confirmatory`)  
> **Journal détaillé des audits P0 / P1 / Step 3 / P2** : [`docs/JOURNAL_AUDIT_P0_P1_ET_ANTICOLLAPSE.md`](JOURNAL_AUDIT_P0_P1_ET_ANTICOLLAPSE.md)

---

## 1. Vue d'Ensemble de la Progression (Étapes 1 à 8 + Audit P0/P1/P2)

- [x] **Étape 1 — Cohorte PI-CAI canonique (`N = 1 180` patients complets)**
  - `T2W`, `ADC`, `HBV` complets + `marksheet.csv` dédoublonné au niveau patient (`845` négatifs `ISUP ≤ 1`, `335` positifs `ISUP ≥ 2`, ratio `2,52 : 1`). PROSTATEx totalement exclu.
- [x] **Étape 2 — Baselines Unimodales (`M1`–`M3` / `C1`–`C3`, SimpleCNN3D, 5-Fold CV)**
  - `M1` (`phase1_t2w_only`) : `0.6917 ± 0.0458` (`ddof=1`) | `M2` (`adc`) : `0.6405 ± 0.0395` | `M3` (`hbv`) : `0.6167 ± 0.0229`.
- [x] **Étape 3 — Baseline Fusion Précoce (`M4` / `C4`, `fusion_simple`)** : `0.6708 ± 0.0407` (`ddof=1`).
- [x] **Étape 4 — Recalage Physique SimpleITK & Architecture 3D SegResNet + Cross-Attention (`M5`–`M8`)**
  - `M5` (`phase4_segresnet_cross_attention`, image seule) : `0.6567 ± 0.0389`.
- [x] **Étape 5 — Baselines Cliniques (`M0`) & Fusion Multimodale (`M6`–`M8`, `M8 Hi-Res`, `ClinicalOnlyMLP`, `M8 Hi-Res ModDrop`)**
  - `M0` LogReg : `0.7620 ± 0.0540` | `M0` GBoost : `0.7443 ± 0.0513` | `ClinicalOnlyMLP` : `0.7683 ± 0.0546`.
  - `M6` (`C5` Concat) : `0.7738 ± 0.0510` | `M7` (`C6` Self-Attn) : `0.7778 ± 0.0572` | `M8` (`C7` Cross-Attn) : `0.7748 ± 0.0550`.
  - `M8 Hi-Res` (`128×128×20`) : `0.7698 ± 0.0558` | `M8 Hi-Res ModDrop` *(confirmatoire sans fuite `inner_val`)* : `0.7601 ± 0.0454`.
- [x] **Étape 6 — Audit CSV, Verrouillage Équitable OP1/OP2, ECE *equal-frequency*, Recalibration, DeLong & DCA (P0 + P1)**
  - Résolution complète de l'anomalie GBoost (`79.7 % → 90.1 %` sous `oof_other_folds`).
  - Recalibration logistique 2 paramètres (`ECE` réduit de `-70 %` à `-85 %`, ex. `M8 : 0.162 → 0.028`).
  - Tests de DeLong appariés + Bootstrap `B = 2 000` + Holm-Bonferroni + Decision-Curve Analysis (`results/oof_bootstrap_summary.csv`, `results/statistical_comparisons_delong_holm.csv`, `results/recalibration_comparison.csv`, `results/dca_clinical_utility.csv`).
- [x] **Étape 7 — Explicabilité Quantitative 5-Fold (`H3`, `H4`, Tableau A.1 — P2)**
  - `Grad-CAM++ 3D` par modalité, `Pointing Accuracy` (`human_expert` vs `AI` séparés), `Top-10% Overlap (Precision/Dice)`, `Map-vs-Mask AUC`, `Occlusion Drop`, `Deletion/Insertion AUC`, `Sanity Check` (randomisation des poids Adebayo et al.), `Stability` inter-plis, `SHAP` exact vs `M0 LogReg` (corrélation de rang Spearman), et `MC Dropout` (`T=25`) + `AURC / E-AURC`.
- [x] **Étape 8 — Séquences Manquantes (*Modality Dropout*), Généralisation Inter-Centres (`LOCO`) & Diagnostic Two-Stage Anti-Collapse**
  - Ablation de modalités (`missing_t2w`, `missing_adc`, `missing_hbv`, `missing_clinical`) sur `M8 Hi-Res` vs `M8 Hi-Res ModDrop`.
  - **LOCO exécuté sur les 3 centres PI-CAI** (`RUMC = 0.7664`, `ZGT = 0.7117`, `PCNN = 0.6335` vs `M0 LogReg = 0.7956 / 0.7879 / 0.6297` dans `results/robustness_and_loco_table5_2.csv`).
  - **Two-Stage Anti-Collapse exécuté sur la cohorte publique complète (`N = 1 476`)** : `Stage 1` IRM seule (`0.5766 ± 0.0421`) → `Stage 2` Fusion (`0.7412 ± 0.0475`, OOF `0.7182`, meilleure calibration native des modèles profonds `ECE brut = 0.0650` / logistique `0.0225`, IRM seule dans le modèle joint remontée à `0.5905 ± 0.0645` vs `0.5316` pour `ModDrop` — `results/twostage_n1476_*.csv`).
- [x] **Étape 9 — Supervision Auxiliaire de Segmentation 3D (`AuxLesionSegHead3D`, `N = 1 476`) — Validation Statistique de `H1` & `H3`**
  - **IRM seule (`p99.5` focal)** : `0.7050` OOF (`+0.1570` vs Stage 1 sans seg., DeLong $p_{\text{Holm}} < 0.0001$) + **Dice 3D lésionnel = `0.4011 ± 0.2836`** (`n = 379` masques positifs).
  - **Fusion Multimodale `AuxSeg 3D + Clinique` (OOF sans fuite)** : **`0.7765` OOF** (`0.7775 ± 0.0257` 5-fold) vs `M0 LogReg` (`0.7524` OOF) → **$\Delta = +0.0241$**, **`p_Holm = 0.0024`** (**H1 validée !**), `Spec@90 = 41.97 %` (`+7.82` pts vs `M0 LogReg`), `ECE log = 0.0242`, `AURC = 0.1303` (`results/auxseg_n1476_*.csv`).

- [x] **Étape 10 — Validation Externe *Zero-Shot* sur TCIA `Prostate-MRI-US-Biopsy` (`N = 796` patients UCLA, Freeze Package v1)**
  - Inférence 5-fold ensemble strictement *zero-shot* (poids, standardisation clinique, recalibration `(a,b)` et seuils OP1/OP2 gelés sur PI-CAI, zéro chevauchement).
  - **`Fusion AuxSeg 3D + Clinique` (gelé)** : **`AUROC = 0.7560`** `[0.723, 0.789]` (vs `M0 LogReg = 0.7490`, DeLong $\Delta = +0.0070$, $p = 0.272$), `OP1 Sens = 87.7 %`, **`OP1 Spec = 42.2 %`** (`+2.7` pts vs `M0`), `AUPRC = 0.7989`, mettant en évidence le *prior shift* de prévalence (`28.8 % → 58.0 %`, `ECE = 0.27–0.30`) (`results/external_tcia_prostate_mri_us_biopsy_*.csv`).

---

## 2. Table de Correspondance Unifiée (`M0–M8` ↔ Identifiants du Code)

| ID Manuscrit | Identifiant Code (`results/baselines.csv`) | Modalités | 5-Fold AUROC (Moy ± SD `ddof=1`) | OOF AUROC [IC 95 %] | ECE Logistique |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **M0 (LogReg)** | `clinical_logreg` | 4 variables cliniques | `0.7620 ± 0.0540` | `0.7606 [0.730, 0.791]` | **0.0249** |
| **M0 (GBoost)** | `clinical_gboost` | 4 variables cliniques | `0.7443 ± 0.0513` | `0.7424 [0.711, 0.774]` | 0.0274 |
| **Diag. P0.3** | `clinical_only_mlp` | 4 variables cliniques (MLP) | `0.7683 ± 0.0546` | **`0.7652 [0.735, 0.795]`** | 0.0372 |
| **M1 (`C1`)** | `phase1_t2w_only` | `T2W` | `0.6917 ± 0.0458` | `0.6566 [0.621, 0.691]` | 0.0680 |
| **M2 (`C2`)** | `phase1_adc_only` | `ADC` | `0.6405 ± 0.0395` | `0.6024 [0.566, 0.637]` | 0.0343 |
| **M3 (`C3`)** | `phase1_hbv_only` | `HBV` | `0.6167 ± 0.0229` | `0.5960 [0.560, 0.631]` | 0.0519 |
| **M4 (`C4`)** | `fusion_simple` | `T2W+ADC+HBV` (concat.) | `0.6708 ± 0.0407` | `0.6490 [0.614, 0.684]` | 0.0550 |
| **M5 (`P4`)** | `phase4_segresnet_cross_attention` | `T2W+ADC+HBV` (SegResNet) | `0.6567 ± 0.0389` | `0.6354 [0.601, 0.672]` | 0.0488 |
| **M6 (`C5`)** | `phase5_c5_concat_clinical` | `T2W+ADC+HBV+clin` (Concat) | `0.7738 ± 0.0510` | `0.7625 [0.731, 0.792]` | 0.0560 |
| **M7 (`C6`)** | `phase5_c6_attention_clinical` | `T2W+ADC+HBV+clin` (Self-Attn) | **`0.7778 ± 0.0572`** | `0.7634 [0.732, 0.793]` | 0.0506 |
| **M8 (`C7`)** | `phase5_c7_cross_attention_clinical` | `T2W+ADC+HBV+clin` (Cross-Attn) | `0.7748 ± 0.0550` | `0.7581 [0.728, 0.788]` | 0.0281 |
| **M8 Hi-Res** | `phase5_c7_cross_attention_clinical_hires` | Idem (`128×128×20`) | `0.7698 ± 0.0558` | `0.7514 [0.722, 0.782]` | 0.0658 |
| **M8 ModDrop** | `phase5_c7_cross_attention_clinical_hires_moddrop` | Idem (`inner_val`, `clin_drop=0.50`) | `0.7601 ± 0.0454` | `0.7464 [0.715, 0.777]` | 0.0253 |

---

## 3. Perspectives Restantes (Hors Scope Actuel / Travaux Futurs)
- **Pré-entraînement en 2 étapes des encodeurs 3D IRM** (sur les masques de segmentation PI-CAI ou en auto-supervisé) avant fusion multimodale afin de lever le phénomène de *modality laziness* identifié en Étape 3.
- **Validation externe indépendante** sur TCIA (`PROSTATE-DIAGNOSIS` / `Prostate-MRI-US-Biopsy`) et cohorte sénégalaise prospective (Chapitre 5 / Perspectives).
- **Campagne confirmatoire multi-seeds (`42, 123, 2026`) avec jeu *held-out* 20 %** : déjà codée et prête dans `configs/phase5_c7_hires_confirmatory.yaml`.
