# Journal d'Audit, d'Exécution & de Résultats — `prostate_xai` (P0 → P1 → Anti-Collapse IRM)

> **Branche** : `feat/audit-p0-p1-confirmatory` (issue de `main` @ `851969d`)  
> **Environnement** : RunPod — NVIDIA RTX 2000 Ada Generation (16 Go VRAM), PyTorch 2.8.0+cu128, Python 3.12  
> **Cohorte canonique PI-CAI** : **N = 1 180 patients uniques** avec les 3 modalités complètes (`T2W`, `ADC`, `HBV`), cible binaire `ISUP ≥ 2` (`845` négatifs, `335` positifs, ratio `2.52:1`).

---

## Étape 1 — Priorité P0 : Rigueur Scientifique, Nettoyage & Diagnostic IRM

### 1.1 Objectifs P0 traités
1. **Nettoyage et audit des CSV** (`results/baselines.csv`, `results/clinical_and_calibration_metrics.csv`) + récupération des 45 checkpoints `best.pt` (`M1` à `M8 Hi-Res`) depuis Google Drive (`gdrive_thesis:`) pour rétablir la traçabilité complète de `M1–M4`.
2. **Correction de l'asymétrie de seuil OP1 (`sens90`) et OP2 (`youden`)** : passage à un protocole unifié et sans fuite `oof_other_folds` (verrouillage du seuil du pli $k$ sur les prédictions hors-échantillon agrégées des 4 autres plis $j \neq k$) pour **tous** les modèles (`M0` à `M8 Hi-Res`).
3. **Correction de l'ECE** : implémentation de l'ECE *equal-frequency* à 10 bins quantiles (conforme à l'Éq. 3.3.2 du manuscrit) tout en conservant `ece_equal_width` et `auprc` pour auditabilité complète.
4. **Diagnostic de la sous-utilisation de l'IRM dans `M8`** : création et évaluation de la baseline `ClinicalOnlyMLPNet` (copie exacte de la branche clinique + tête de classification de `M8`, mêmes hyperparamètres et splits), plus ajout de `clinical_dropout_prob` dans `train_cross_attention.py` et configuration `configs/phase5_c7_hires_moddrop.yaml`.

### 1.2 Audit et nettoyage des CSV (`scripts/audit_and_clean_results.py`)
- **`results/baselines.csv`** : dédupliqué à **72 lignes** (**12 expériences uniques** × 5 plis + 1 résumé). Les runs historiques sur la marksheet non filtrée (`N = 1 476`, `clinical_logreg = 0.7543`, `clinical_gboost = 0.7415`) ont été archivés sans perte dans `results/archive/baselines_archived_runs.csv`.
- **`results/clinical_and_calibration_metrics.csv`** : nettoyé puis régénéré pour les **12 modèles** (**144 lignes** = 12 modèles × 2 stratégies × 6 lignes). Les 60 lignes obsolètes/dupliquées (24 de l'ancien run marksheet complète + 24 doublons exacts de `C6` + 12 doublons exacts de `C7`) sont archivées dans `results/archive/clinical_and_calibration_archived_runs.csv`.
- **Traçabilité croisée** : **0 expérience manquante** entre `baselines.csv` et `clinical_and_calibration_metrics.csv`, alignement AUROC `< 1e-4` sur 12/12 modèles.
- **Prévention des doublons** : `scripts/evaluate_calibration_and_metrics.py` et `scripts/train_clinical_baselines.py` effectuent désormais un *upsert* dédupliqué par `(experiment, threshold_strategy, fold)`.

### 1.3 Résultats complets sur la cohorte canonique (`N = 1 180`, 5-Fold CV, `oof_other_folds`)

#### Point opérationnel OP1 (`sens90` — cible clinique 90 % de sensibilité)

| Modèle | AUROC | AUPRC | Sens@90 | Spec@90 | NPV | F1 | ECE (*eq-freq*) | ECE (*eq-width*) | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M7` (`phase5_c6_attention_clinical`)** | **0.7778** | 0.5660 | 0.904 | 0.392 | 0.925 | **0.529** | 0.1471 | 0.1420 | 0.1882 |
| **`M8` (`phase5_c7_cross_attention_clinical`)** | 0.7748 | **0.5887** | 0.899 | 0.393 | 0.908 | 0.526 | 0.1669 | 0.1696 | 0.1993 |
| **`M6` (`phase5_c5_concat_clinical`)** | 0.7738 | 0.5689 | 0.899 | 0.368 | **0.926** | 0.521 | 0.1658 | 0.1641 | 0.1964 |
| **`M8 Hi-Res`** | 0.7698 | 0.5542 | 0.910 | 0.372 | 0.922 | 0.524 | 0.1660 | 0.1671 | 0.1973 |
| **`ClinicalOnlyMLP` *(diagnostic P0.3)*** | 0.7683 | 0.5453 | 0.893 | **0.394** | 0.908 | 0.522 | 0.1312 | 0.1283 | 0.1845 |
| **`M0` LogReg (`clinical_logreg`)** | 0.7620 | 0.5580 | 0.896 | 0.380 | 0.908 | 0.518 | 0.1772 | 0.1789 | 0.1996 |
| **`M0` GBoost (`clinical_gboost`)** | 0.7443 | 0.5135 | **0.901** | 0.363 | 0.908 | 0.514 | **0.0637** | **0.0540** | **0.1752** |
| **`M1` (`phase1_t2w_only`)** | 0.6917 | 0.4481 | 0.854 | 0.213 | 0.533* | 0.437 | 0.2259 | 0.2278 | 0.2464 |
| **`M4` (`fusion_simple`)** | 0.6708 | 0.4506 | 0.893 | 0.224 | 0.903 | 0.464 | 0.2612 | 0.2647 | 0.2701 |
| **`M5` (`phase4_segresnet_cross_attention`)** | 0.6567 | 0.4435 | 0.881 | 0.179 | 0.633* | 0.446 | 0.1512 | 0.1410 | 0.2115 |
| **`M2` (`phase1_adc_only`)** | 0.6405 | 0.4231 | 0.881 | 0.181 | 0.527* | 0.448 | 0.1205 | 0.1137 | 0.2075 |
| **`M3` (`phase1_hbv_only`)** | 0.6167 | 0.3997 | 0.848 | 0.202 | 0.513* | 0.433 | 0.1602 | 0.1544 | 0.2257 |

*\*Note sur la NPV des modèles image-seule (`M1`, `M2`, `M3`, `M5`) : sur au moins un pli, le décalage d'échelle des probabilités non recalibrées fait tomber le seuil OOF sous l'ensemble des prédictions (`TN=FN=0`), ramenant la NPV du pli à `0` et abaissant la moyenne — preuve supplémentaire de la nécessité d'une recalibration probabiliste (P1).*

#### Point opérationnel OP2 (`youden` — indice de Youden $J$)

| Modèle | Sens (Youden) | Spec (Youden) | NPV | F1 |
| :--- | :---: | :---: | :---: | :---: |
| **`M7` (`phase5_c6_attention_clinical`)** | 0.710 | 0.667 | 0.860 | 0.555 |
| **`M8` (`phase5_c7_cross_attention_clinical`)** | 0.672 | 0.653 | 0.846 | 0.518 |
| **`M6` (`phase5_c5_concat_clinical`)** | 0.701 | **0.730** | 0.862 | **0.589** |
| **`M8 Hi-Res`** | 0.719 | 0.671 | 0.863 | 0.567 |
| **`ClinicalOnlyMLP`** | **0.740** | 0.680 | **0.869** | 0.582 |
| **`M0` LogReg** | 0.678 | 0.710 | 0.848 | 0.562 |
| **`M0` GBoost** | 0.687 | 0.676 | 0.845 | 0.549 |
| **`M1` (`phase1_t2w_only`)** | 0.591 | 0.630 | 0.824 | 0.440 |
| **`M4` (`fusion_simple`)** | 0.639 | 0.566 | 0.838 | 0.435 |
| **`M5` (`phase4_segresnet_cross_attention`)** | 0.603 | 0.606 | 0.798 | 0.463 |
| **`M2` (`phase1_adc_only`)** | 0.534 | 0.586 | 0.808 | 0.368 |
| **`M3` (`phase1_hbv_only`)** | 0.567 | 0.549 | 0.772 | 0.404 |

### 1.4 Observations scientifiques clés (P0)
1. **Résolution complète de l'anomalie Gradient Boosting (`79.7 %`)** : l'effondrement observé p. 39 du manuscrit provenait du verrouillage de seuil sur `train_probs` (sur-ajustées par GBoost). Avec `oof_other_folds`, GBoost atteint **`Sens@90 = 0.901`** (pile sur la cible clinique de 90 %) et conserve la meilleure calibration native (`ECE = 0.0637`, `Brier = 0.1752`).
2. **Rééquilibrage de la comparaison de spécificité à OP1** : l'écart apparent entre `M6–M8` (`41.4–45.2 %`) et `M0 LogReg` (`37.5 %`) dans le Tableau 4.3 provenait en majeure partie du verrouillage sur `val` pour `M6–M8` vs `train` pour `M0`. À protocole égal (`oof_other_folds`), `M0 LogReg` est à **`38.0 %`**, `ClinicalOnlyMLP` à **`39.4 %`**, et `M7/M8` à **`39.2–39.3 %`**.
3. **Preuve empirique du collapse partiel de la branche IRM et du biais `best_epoch`** :
   - Sur la cohorte exacte (`N = 1 180`), `ClinicalOnlyMLP` atteint **`0.7683 ± 0.0546`** (`best_epoch`) contre **`0.7568 ± 0.0582`** (`last_epoch`) : la seule sélection `best_epoch` sur le pli de validation externe gonfle l'AUROC de **`+0.0115`**.
   - `M8 Hi-Res` (`0.7698`) ne dépasse `ClinicalOnlyMLP` (`0.7683`) que de **`+0.0015`** AUROC (tout en étant inférieur en `Spec@90`, `ECE` et `Brier`), et `M8` (`0.7748`) ne gagne que **`+0.0065`**.
   - Cela motive directement : (a) le protocole confirmatoire P1 (split interne 15 %, recalibration, tests DeLong/bootstrap/Holm) et (b) l'entraînement anti-collapse avec `clinical_dropout_prob = 0.50` + `modality_dropout_prob = 0.15` (Étape 3).
4. **Validation logicielle** : **68/68 tests unitaires passés** (dont 12 nouveaux tests dédiés P0 dans `tests/test_p0_rigor.py`).

---

## Étape 2 — Priorité P1 : Analyse Statistique Confirmatoire, Recalibration, DCA & Protocole d'Entraînement

### 2.1 Modules implémentés et vérifiés
- **`src/utils/statistical_analysis.py`** :
  - Agrégation OOF au niveau patient (`pool_fold_predictions`).
  - Test de **DeLong apparié exact** (Sun & Xu, 2014) : `delong_paired_test`.
  - **Bootstrap stratifié patient (`B = 2000`, IC 95 %)** simple et apparié : `bootstrap_metric_ci`, `bootstrap_paired_delta_ci`.
  - Correction de **Holm-Bonferroni** : `holm_bonferroni_correction`.
  - Recalibration probabiliste post-hoc hors-échantillon : **Temperature Scaling** (`T`) et **recalibration logistique 2 paramètres** (`a·z + b`), évaluées sans fuite (`evaluate_cv_recalibration`).
  - Utilité clinique & **Decision-Curve Analysis** (Éq. 3.3.3, Net Benefit, biopsies évitées / 100 patients, csPCa manqués / 100 patients, Balanced Accuracy) + **Risk-Coverage / AURC / E-AURC**.
- **`scripts/run_statistical_analysis.py`** : exécute l'ensemble de la batterie P1 sur les 12 modèles alignés patient-par-patient (`N = 1 180`), produisant :
  - `results/oof_bootstrap_summary.csv`
  - `results/statistical_comparisons_delong_holm.csv`
  - `results/recalibration_comparison.csv`
  - `results/dca_clinical_utility.csv`
- **`src/training/train_cross_attention.py`** & **`configs/phase5_c7_hires_confirmatory.yaml`** :
  - Stratification **`label × center`** (`RUMC`, `ZGT`, `PCNN`).
  - Jeu ***held-out* interne verrouillé à 20 %** (~236 patients) avant la 5-fold CV.
  - **Split interne stratifié de 15 %** (`inner_val`) dans chaque pli d'entraînement pour l'*early stopping*, la sélection de `best.pt`, l'ajustement de température et le verrouillage des seuils OP1/OP2 sans fuite.
  - Scheduler **CosineAnnealingLR**, support optionnel `BCEWithLogitsLoss`, et exécution **multi-seeds** (`--seeds 42 123 2026`).
- **`scripts/run_robustness_and_loco.py`** : mise à niveau de **LOCO** (`RUMC`, `ZGT`, `PCNN`) avec split interne 15 %, *early stopping* sans fuite sur le centre tenu à l'écart, AMP, cosinus, `modality_dropout_prob` / `clinical_dropout_prob`, et *upsert* dédupliqué vers `results/robustness_and_loco_table5_2.csv`.
- **Tests unitaires** : **76/76 tests passés** (dont 8 nouveaux tests P1 dans `tests/test_p1_confirmatory.py`).

### 2.2 Résultats OOF agrégés (`N = 1 180`, Bootstrap `B = 2000`) & Recalibration

| Modèle | OOF AUROC [IC 95 %] | OOF AUPRC | Spec@90 (OOF) | Biopsies évitées / 100 | csPCa manqués / 100 | ECE brut (*eq-freq*) | ECE Temp | **ECE Logistique** | Brier Logistique | AURC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ClinicalOnlyMLP`** | **0.7652** `[0.7345, 0.7953]` | 0.5262 | **0.394** | **31.3** | 3.05 | 0.1264 | 0.1207 | 0.0372 | **0.1690** | 0.1775 |
| **`M7` (`C6 Self-Attn`)** | 0.7634 `[0.7322, 0.7931]` | 0.5269 | 0.392 | 30.8 | 2.71 | 0.1239 | 0.1357 | 0.0506 | 0.1721 | 0.2059 |
| **`M6` (`C5 Concat`)** | 0.7625 `[0.7313, 0.7918]` | 0.5426 | 0.368 | 29.2 | 2.88 | 0.1602 | 0.1715 | 0.0560 | 0.1718 | 0.2131 |
| **`M0` LogReg** | 0.7606 `[0.7295, 0.7915]` | 0.5429 | 0.380 | 30.2 | 2.97 | 0.1706 | 0.1719 | **0.0249** | 0.1700 | 0.2118 |
| **`M8` (`C7 Cross-Attn`)** | 0.7581 `[0.7279, 0.7878]` | **0.5461** | 0.393 | 31.0 | 2.88 | 0.1620 | 0.1718 | 0.0281 | 0.1732 | 0.2244 |
| **`M8 Hi-Res`** | 0.7514 `[0.7218, 0.7821]` | 0.5073 | 0.372 | 29.2 | **2.54** | 0.1521 | 0.1635 | 0.0658 | 0.1782 | 0.2283 |
| **`M0` GBoost** | 0.7424 `[0.7105, 0.7739]` | 0.4995 | 0.363 | 28.8 | 2.80 | **0.0318** | **0.0280** | 0.0274 | 0.1751 | **0.1536** |
| **`M1` (`T2W`)** | 0.6566 `[0.6209, 0.6912]` | 0.4235 | 0.213 | 19.4 | 4.15 | 0.2165 | 0.1991 | 0.0680 | 0.1965 | 0.3219 |
| **`M4` (`Fusion simple`)** | 0.6490 `[0.6141, 0.6844]` | 0.4058 | 0.224 | 19.1 | 3.05 | 0.2587 | 0.2370 | 0.0550 | 0.1957 | 0.4507 |
| **`M5` (`SegResNet Img`)** | 0.6354 `[0.6006, 0.6721]` | 0.4155 | 0.179 | 16.2 | 3.39 | 0.1291 | 0.1072 | 0.0488 | 0.1953 | 0.2654 |
| **`M2` (`ADC`)** | 0.6024 `[0.5664, 0.6373]` | 0.3639 | 0.181 | 16.4 | 3.39 | 0.0815 | 0.0974 | 0.0343 | 0.2015 | 0.2365 |
| **`M3` (`HBV`)** | 0.5960 `[0.5598, 0.6310]` | 0.3717 | 0.202 | 18.8 | 4.32 | 0.1510 | 0.1563 | 0.0519 | 0.1999 | 0.2858 |

### 2.3 Tests de DeLong appariés + Correction de Holm-Bonferroni (`H1` & ablations)

| Comparaison | OOF AUROC A | OOF AUROC B | $\Delta$ AUROC | IC 95 % DeLong | $p_{\text{raw}}$ | $p_{\text{Holm}}$ (`H1`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M8` vs `M5` (Img seule)** | 0.7581 | 0.6354 | **+0.1228** | `[+0.0828, +0.1628]` | `< 0.0001` | **`< 0.0001`** | Significatif ($p < 10^{-6}$) |
| **`M8` vs `M1` (T2W seul)** | 0.7581 | 0.6566 | **+0.1015** | `[+0.0586, +0.1444]` | `0.000004` | **`0.000032`** | Significatif |
| **`M8` vs `M0` LogReg** | 0.7581 | 0.7606 | `-0.0024` | `[-0.0191, +0.0143]` | `0.7757` | `1.0000` | Non significatif |
| **`M8` vs `ClinicalOnlyMLP`** | 0.7581 | 0.7652 | `-0.0070` | `[-0.0232, +0.0091]` | `0.3942` | `1.0000` | Non significatif |
| **`M7` vs `M0` LogReg** | 0.7634 | 0.7606 | `+0.0028` | `[-0.0141, +0.0197]` | `0.7441` | `1.0000` | Non significatif |
| **`M8 Hi-Res` vs `ClinicalOnlyMLP`** | 0.7514 | 0.7652 | `-0.0137` | `[-0.0277, +0.0002]` | `0.0539` | `0.3773` | Non significatif (tendance défavorable) |
| **`M1` (T2W) vs `M2` (ADC)** | 0.6566 | 0.6024 | **+0.0542** | `[+0.0015, +0.1070]` | `0.0440` | — | Nominalement significatif |
| **`M1` (T2W) vs `M3` (HBV)** | 0.6566 | 0.5960 | **+0.0606** | `[+0.0107, +0.1104]` | `0.0172` | — | Nominalement significatif |

### 2.4 Decision-Curve Analysis (DCA sur probabilités recalibrées logistiques, `N = 1 180`)
- À un seuil de risque clinique de **$p_t = 0.20$** (`Treat-All NB = 0.1049`) :
  - `ClinicalOnlyMLP` : `NB = 0.1538` (**+19.6 biopsies évitées nettes / 100 patients** vs *Treat-All*)
  - `M0 LogReg`, `M6`, `M7` : `NB = 0.1500` (**+18.1 biopsies évitées nettes / 100**)
  - `M8` : `NB = 0.1492` (**+17.7 biopsies évitées nettes / 100**)
  - `M1 (T2W)` & `M5 (SegResNet Img)` : `NB = 0.1019–0.1032` (**inférieur à *Treat-All*** à $p_t = 0.20$, utilité nette positive uniquement à partir de $p_t \ge 0.25$).
- À **$p_t = 0.15$** (`Treat-All NB = 0.1575`) : `M8` (`NB = 0.1806`, **+13.1 biopsies évitées / 100**) et `M7` (`NB = 0.1799`, **+12.7 / 100**) surpassent légèrement `ClinicalOnlyMLP` (`0.1774`) et `M0 LogReg` (`0.1744`).

### 2.5 Observations scientifiques majeures (P1)
1. **Explication mathématique exacte de la recalibration** : la pondération de classe `weight = [1.0, 2.5]` (et `class_weight="balanced"`) introduit un décalage additif systématique des log-odds de $+\ln(2.5) \approx +0.916$. Le *Temperature Scaling* 1 paramètre ($z/T$) ne peut pas corriger cet intercept (`ECE` inchangé à `0.16–0.17`), alors que la **recalibration logistique 2 paramètres ($a \cdot z + b$)** estime précisément $b \approx -0.89$ à $-0.91$ (inverse exact de $+\ln(2.5)$) et réduit l'ECE de **70 % à 85 %** (`M8` : `0.1620 → 0.0281` ; `M0 LogReg` : `0.1706 → 0.0249`).
2. **Effet de l'agrégation OOF vs moyenne par pli** : la dérive d'échelle inter-plis non recalibrée pénalise les modèles profonds lors du *pooling* OOF (`M8` passe de `0.7748` moyenne/pli à `0.7581` OOF agrégé, `M8 Hi-Res` de `0.7698` à `0.7514`), plaçant `ClinicalOnlyMLP` en tête en OOF agrégé (`0.7652`).
3. **Verdict confirmatoire sur les checkpoints exploratoires actuels (`H1`)** : sans régularisation anti-collapse de la branche clinique, `M6–M8` surpassent très significativement les modèles image-seule ($p_{\text{Holm}} < 10^{-4}$), mais **ne démontrent pas de supériorité statistiquement significative sur `M0 LogReg` ni `ClinicalOnlyMLP`** ($p > 0.39$). L'Étape 3 teste directement si `clinical_dropout_prob = 0.50` + `modality_dropout_prob = 0.15` permet de réveiller les encodeurs 3D IRM.

---

## Étape 3 — Expérience Anti-Collapse IRM (`C7 Hi-Res ModDrop`), Validation Inter-Centres (`LOCO`) & Figures Anglaises

### 3.1 Données PI-CAI & Protocole exécuté sur GPU (`NVIDIA RTX 2000 Ada 16 Go`)
- **Téléchargement accéléré** : les 5 archives publiques Zenodo PI-CAI (`fold0–fold4`, ~26 Go) + `picai_labels` ont été récupérées en 13 min 49 s et filtrées sur les **1 180 patients exacts** (`T2W`, `ADC`, `HBV` uniquement, `0` patient incomplet, 11 Go sur disque).
- **Entraînement `phase5_c7_cross_attention_clinical_hires_moddrop`** (`configs/phase5_c7_hires_moddrop.yaml`) :
  - Résolution Hi-Res `128 × 128 × 20`, `batch_size = 4`, `AdamW(lr = 1e-4)` + **`CosineAnnealingLR`**.
  - **Protocole confirmatoire sans fuite** : split interne stratifié **15 % (`inner_val = 142`)**, `train = 802`, `outer_val = 236`, *early stopping* (`patience = 8`) monitorant strictement `inner_val`.
  - **Régularisation anti-collapse** : `clinical_dropout_prob = 0.50` + `modality_dropout_prob = 0.15`.
  - **Sauvegarde Google Drive automatique** (`scripts/sync_to_drive.sh`) déclenchée après chaque pli (`checkpoints/`, `logs/`, `results/`, `docs/figures/`, journal `.md`).

### 3.2 Résultats 5-Fold CV (`C7 Hi-Res ModDrop`, sans fuite)

| Pli | Epochs (*Early Stopping*) | `inner_val` AUROC | **`outer val` AUROC** | vs ancien `M8 Hi-Res` *(val-peeking)* | Température `T` (`inner_val`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 18 / 30 | 0.7782 | **0.7653** | 0.7677 | 0.807 |
| **Fold 2** | 17 / 30 | 0.7789 | **0.7898** | 0.8019 | 0.658 |
| **Fold 3** *(pli le plus dur)* | 17 / 30 | 0.7824 | **0.6848** | 0.6807 (**+0.0041**) | 0.915 |
| **Fold 4** | — | — | **0.8008** | 0.8287 | — |
| **Fold 5** | 10 / 30 | 0.7517 | **0.7599** | 0.7703 | 0.841 |
| **Moyenne ± SD (`ddof=1`)** | — | — | **0.7601 ± 0.0454** | `0.7698 ± 0.0558` | — |

- **Métriques OOF agrégées (`N = 1 180`, `B = 2000`)** :
  - **OOF AUROC** : `0.7464` `[0.7149, 0.7768]` (`Δ vs M8 Hi-Res = -0.0051`, DeLong $p = 0.606$ — non significatif).
  - **OOF AUPRC** : **`0.5279`** (**+0.0206** au-dessus de `M8 Hi-Res` `0.5073`).
  - **Calibration brute** : **meilleure calibration native de tous les modèles profonds** (`ECE eq-freq = 0.1165` vs `0.1521` pour `M8 Hi-Res` et `0.1620` pour `M8` ; `Brier = 0.1874`). Après recalibration logistique 2 paramètres : **`ECE = 0.0253`**.
  - **Prédiction sélective (AURC)** : **`0.1699`** — **#1 meilleur AURC de tous les modèles profonds** (devant `ClinicalOnlyMLP` `0.1775`, `M7` `0.2059`, `M8` `0.2244`, `M8 Hi-Res` `0.2283`).

### 3.3 Stress Test d'Ablation de Modalités (Fold 1, `results/robustness_and_loco_table5_2.csv`)

| Condition (Fold 1) | Ancien `M8 Hi-Res` (AUROC / $\Delta$) | Nouveau `M8 Hi-Res ModDrop` (AUROC / $\Delta$) | Interprétation |
| :--- | :---: | :---: | :--- |
| **Référence propre** | `0.7677` | `0.7648` | Quasi identique sans fuite `val` |
| **Sans `T2W`** (`missing_t2w`) | `0.7680` (`-0.0003`) | `0.7641` (**`+0.0007`**) | Devient positif |
| **Sans `ADC`** (`missing_adc`) | `0.7681` (`-0.0004`) | `0.7632` (**`+0.0016`**) | Devient positif (×4 en magnitude) |
| **Sans `HBV`** (`missing_hbv`) | `0.7667` (`+0.0011`) | `0.7635` (**`+0.0013`**) | Positif |
| **Sans `CLINICAL` *(IRM seule)*** | **`0.5457`** (`+0.2220`) | **`0.5316`** (`+0.2332`) | **Preuve directe de *modality laziness*** |

### 3.4 Validation Inter-Centres LOCO (`RUMC`, `ZGT`, `PCNN` — Tableau 5.2 complété)

| Centre tenu à l'écart (test) | `n_train` | `n_test` | **`M8 Hi-Res ModDrop` LOCO AUROC** | **`M0 LogReg` LOCO AUROC** | $\Delta$ (`ModDrop − LogReg`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`RUMC`** *(Radboudumc)* | 538 | 642 | **`0.7664`** *(inner_val `0.6949`, ep 14)* | `0.7956` | `-0.0292` |
| **`ZGT`** *(Ziekenhuisgroep Twente)* | 899 | 281 | **`0.7117`** *(inner_val `0.7704`, ep 7)* | `0.7879` | `-0.0762` |
| **`PCNN`** *(Prostaat Centrum Noord-Nederland)* | 923 | 257 | **`0.6335`** *(inner_val `0.8009`, ep 8)* | `0.6297` | **`+0.0038`** |
| **Moyenne macro (3 centres)** | — | 1 180 | **`0.7039`** | `0.7377` | `-0.0338` |

### 3.5 Synthèse scientifique & Diagnostic mécanistique final (Étape 3)
1. **Explication complète du collapse IRM (*gradient starvation / modality laziness*)** :
   - Bien que `clinical_dropout_prob = 0.50` améliore nettement la calibration brute (`ECE = 0.1165`), l'AURC (`0.1699`) et fasse passer toutes les contributions IRM en positif (`+0.0007` à `+0.0016`), la branche IRM seule au sein du modèle joint reste à `AUROC = 0.5316`.
   - **Cause racine prouvée par les courbes d'early stopping** : le `ClinicalEncoderMLP` (4 variables tabulaires) converge dès les **epochs 2 à 10**, saturant l'AUROC sur `inner_val` et déclenchant l'*early stopping* (`ep 7–18`) bien avant que trois encodeurs 3D SegResNet initialisés *from scratch* sur `N = 802` patients puissent apprendre des représentations volumiques riches.
   - **Recommandation directe pour le Chapitre 5 / Perspectives** : dissocier l'apprentissage en **2 étapes** (pré-entraînement ou initialisation des encodeurs 3D SegResNet sur la tâche IRM seule ou sur les masques de segmentation PI-CAI, puis fusion multimodale avec taux d'apprentissage différentiels et pertes auxiliaires unimodales).
2. **Domain shift inter-centres (LOCO)** : `PCNN` subit une chute marquée (`~0.63`) pour **les deux modèles** (`M8 Hi-Res ModDrop = 0.6335`, `M0 LogReg = 0.6297`), révélant un décalage de distribution clinique/cas-mix propre au centre plutôt qu'un simple artefact IRM ; sur `RUMC` (`642` patients jamais vus), `M8 Hi-Res ModDrop` généralise solidement à `0.7664`.
3. **Figures statiques en anglais académique** : toutes les figures dans `docs/figures/` (`p0_p1_oof_auroc_forest_plot.png`, `p0_fair_op1_thresholds_and_gboost_fix.png`, `p1_recalibration_before_after.png`, `p1_delong_forest_and_dca.png`, `p1_clinical_impact_biopsies_and_aurc.png`, `step3_anticollapse_and_loco.png`, `training_*.png`) ont été régénérées en anglais (300 DPI), poussées sur GitHub et sauvegardées sur Google Drive.

---

## Étape 4 — Priorité P2 : Benchmark XAI Quantitatif 5-Fold (`H3`, `H4`, Tableau A.1), Synchronisation `docs/` & Correctifs LaTeX

### 4.1 Modules implémentés & tests (`80/80 passed`)
- **`src/xai/gradcam3d.py`** : ajout de `compute_topk_overlap_metrics` (Precision/Recall/Dice), `compute_map_vs_mask_auc`, `compute_deletion_insertion_auc` (Petsiuk et al., 2018), `compute_sanity_check_weight_randomization` (Adebayo et al., 2018), et `compute_heatmap_stability` (Spearman $\rho$ & Cosinus).
- **`src/xai/shap_clinical.py`** : ajout de `compute_shap_vs_m0_rank_correlation` (Spearman global sur $|\phi_j|$ vs $|\beta_j|$, corrélation signée par patient, erreur d'additivité exacte).
- **`src/xai/mc_dropout.py`** : ajout de `evaluate_mc_dropout_aurc` (`AURC` / `E-AURC` en comparant variance MC Dropout vs entropie prédictive).
- **`scripts/run_p2_quantitative_xai.py`** & **`scripts/generate_p2_xai_figures.py`** : évaluation complète sur les **5 plis** (`137–144` masques **`human_expert`** et `127–139` masques **`AI/Bosma22a`** évalués séparément ; `150` patients pour SHAP exact ; `1 180` patients pour MC Dropout `T = 25`), sauvegardée dans :
  - `results/p2_xai_5fold_quantitative.csv`
  - `results/p2_shap_vs_m0_correlation.csv`
  - `results/xai_and_uncertainty_summary.csv`
  - `docs/figures/p2_xai_localization_and_faithfulness.png` (anglais, 300 DPI)
  - `docs/figures/p2_shap_m0_and_mc_aurc.png` (anglais, 300 DPI)
- **`tests/test_p2_xai.py`** : 4 nouveaux tests unitaires couvrant toutes les métriques Tableau A.1 (**80/80 tests passés**).

### 4.2 Synthèse 5-Fold XAI Spatiale, Fidélité, Sanity Check & Stabilité (`results/p2_xai_5fold_quantitative.csv`)

| Modèle (moyenne 5-fold) | Masques (`Hum` / `AI`) | Pointing T2W (`Hum` / `AI`) | Pointing HBV (`Hum` / `AI`) | Top-10% Dice (`Hum`) | Map-vs-Mask AUC (`Hum` / `AI`) | Occlusion $\Delta$ | Del AUC (↓) / Ins AUC (↑) | Sanity $\rho$ (Adebayo) | Stabilité inter-plis $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M5` (Img seule)** | 137 / 127 | **6.7 %** / **4.0 %** | 11.7 % / 11.8 % | **0.0428** | 0.507 / 0.497 | `+0.0011` | `0.504` / `0.470` | **`0.000`** | **0.241** |
| **`M8` (`C7 96×96×16`)** | 137 / 127 | 1.4 % / 0.8 % | **13.7 %** / **13.2 %** | 0.0186 | 0.479 / 0.468 | **`+0.0071`** | `0.628` / **`0.655`** | **`0.000`** | 0.152 |
| **`M8 Hi-Res`** | 144 / 139 | 0.7 % / 0.0 % | 5.7 % / 6.2 % | 0.0049 | 0.514 / 0.487 | `+0.0059` | `0.612` / `0.616` | **`0.000`** | 0.018 |
| **`M8 Hi-Res ModDrop`** | 144 / 139 | 4.2 % / 1.4 % | 2.0 % / 0.7 % | 0.0265 | **0.549** / **0.528** | `+0.0003` | `0.545` / `0.545` | **`0.000`** | 0.076 |

### 4.3 Fidélité SHAP Clinique (`H3`) & Incertitude MC Dropout (`H4`, 5-Fold `N = 1 180`)

| Modèle | SHAP Additivité max | SHAP vs `M0` Spearman global $\rho$ | SHAP vs `M0` Patient $\rho$ / Pearson $r$ | MC Dropout `T=25` AUROC (`0 % → 10 % → 20 %` abst.) | AURC (MC var) | **AURC (Entropie)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M5` (Img seule)** | — | — | — | `0.655 → 0.668 → 0.662` | 0.2538 | 0.2544 |
| **`M8` (`C7`)** | **`0.000000`** | **`1.000`** ($p < 10^{-4}$) | `0.657` / `0.711` | **`0.772 → 0.778 → 0.786`** (`+0.015`) | **0.2425** | 0.1968 |
| **`M8 Hi-Res`** | **`0.000000`** | **`1.000`** ($p < 10^{-4}$) | `0.679` / `0.748` | **`0.769 → 0.770 → 0.776`** (`+0.007`) | 0.2473 | 0.1978 |
| **`M8 Hi-Res ModDrop`** | **`0.000000`** | `0.800` | **`0.745` / `0.798`** | **`0.757 → 0.759 → 0.763`** (`+0.006`) | 0.2507 | **0.1660** |

### 4.4 Observations scientifiques clés (P2)
1. **Explicabilité clinique (`H3` — validée)** : l'algorithme SHAP exact ($2^4 = 16$ coalitions) satisfait l'additivité au niveau précision machine (`0.000000`) et atteint une **corrélation de rang parfaite ($\rho = 1.000$)** avec `M0 LogReg` pour `M8` et `M8 Hi-Res` (`prostate_volume > log_psa > age > psad`), ainsi qu'une forte corrélation patient-par-patient (`r = 0.798` pour `M8 Hi-Res ModDrop`).
2. **Localisation spatiale 3D Grad-CAM++ (`H3` — constat critique honnête)** : tous les modèles réussissent le *sanity check* d'Adebayo ($\rho = 0.000$), et `M8 Hi-Res ModDrop` améliore sensiblement `Map-vs-Mask AUC` (`0.549` humain, jusqu'à `0.639` sur Fold 5) et `Pointing Accuracy T2W` (`×6` vs `M8 Hi-Res`). Néanmoins, en classification faiblement supervisée *from scratch* (`N = 1 180`), la précision spatiale voxel-level reste trop faible (`Pointing Acc ≤ 13.7 %`) pour un ciblage biopsique autonome sans supervision lésionnelle auxiliaire.
3. **Abstention sélective MC Dropout (`H4` — validée sur 5 plis)** : contrairement au bruit d'échantillonnage sur le seul Fold 1, l'évaluation sur les **5 plis complets (`N = 1 180`)** montre un **gain monotone d'AUROC retenu** de 0 % à 20 % d'abstention pour tous les modèles multimodaux (`M8 : +0.015` jusqu'à **`0.786`**), et démontre que **l'entropie prédictive (`AURC = 0.166` sur `M8 Hi-Res ModDrop`) est un meilleur score de risque sélectif que la variance MC (`0.251`)**.

---

### 4.5 Checklist Exacte des Corrections à Reporter dans le Manuscrit LaTeX (`thesis_Ndiaye_ndeye_binta.pdf`)

1. **Table A.1 (p. 45 / PDF p. 55)** : corriger les 2 commandes LaTeX cassées `citeppetsiuk2018rise` → `\citep{petsiuk2018rise}` et `citepadebayo2018sanity` → `\citep{adebayo2018sanity}`, et renseigner les résultats 5-fold issus de `results/p2_xai_5fold_quantitative.csv` et `results/p2_shap_vs_m0_correlation.csv`.
2. **Tableau 4.2 (p. 36)** : corriger *« Fold 3 is the weakest fold for eight of the ten models »* → ***« nine of the eleven models »*** (ou ajouter les 2 nouvelles lignes `ClinicalOnlyMLP` et `M8 Hi-Res ModDrop`).
3. **Tableaux 4.3 & 4.4 (p. 38–39)** :
   - Remplacer les valeurs OP1/OP2 par le protocole équitable `oof_other_folds` + ECE *equal-frequency* (`results/clinical_and_calibration_metrics.csv`, tous les modèles `M0` à `M8 Hi-Res ModDrop` présents, y compris `M1–M4`, `M8 Hi-Res` et les `F1` de `M0`).
   - Remplacer le paragraphe *« A threshold anomaly »* (p. 39) par l'explication résolue : le seuil GBoost était verrouillé sur `train_probs` (sur-ajustées) dans le script initial ; sous verrouillage hors-échantillon `oof_other_folds`, GBoost atteint **`90.1 %`** de sensibilité.
4. **Chapitre 3 (p. 24–29)** :
   - Harmoniser **Fig. 3.7 & Sec. 3.2.2.1** (`encoder_dim = 256` avant projection vers `fusion_dim = 128`) et **Sec. 3.2.2.2** (`Dropout(0.15)` dans `ClinicalEncoderMLP`).
   - Harmoniser **Éq. 3.3.1** (`CrossEntropyLoss(weight=[1.0, 2.5])` pour la campagne exploratoire ; `BCEWithLogitsLoss` désormais aussi supportée via `--loss_type bce_with_logits`).
   - Préciser le matériel GPU par campagne (**RTX 4090 / RTX PRO 4000 Blackwell** pour la campagne exploratoire ; **NVIDIA RTX 2000 Ada 16 Go** pour la campagne P0/P1/Step 3/P2).
5. **Chapitre 5 (Tableaux 5.1, 5.2, 5.3 & Figures)** :
   - Insérer les résultats **DeLong / Bootstrap / Holm / Recalibration logistique / DCA** (`results/statistical_comparisons_delong_holm.csv`, `results/recalibration_comparison.csv`, `results/dca_clinical_utility.csv`), **LOCO (`RUMC`, `ZGT`, `PCNN`)** (`results/robustness_and_loco_table5_2.csv`) et **XAI 5-fold** (`results/p2_xai_5fold_quantitative.csv`).
   - Inclure les figures haute résolution en anglais (`docs/figures/p0_*.png`, `p1_*.png`, `step3_*.png`, `p2_*.png`).


---

## Étape 5 — Expérience Two-Stage Anti-Collapse (`Stage 1` IRM seule → `Stage 2` Fusion, cohorte complète `N = 1 476`)

> **Objectif** : Tester empiriquement l'hypothèse issue de l'Étape 3 selon laquelle un pré-entraînement en 2 étapes des 3 encodeurs 3D `SegResNet` (`128×128×20`), suivi d'une fusion avec gel *warmup* (2 epochs), taux d'apprentissage différentiels (`lr_enc = 5e-5`, `lr_clin = 1e-5`, `lr_fusion = 1e-4`), `clinical_dropout = 0.35` et perte auxiliaire IRM (`aux_img_loss_weight = 0.30`), permet de lever la *modality laziness* et d'améliorer la discrimination multimodale.  
> **Cohorte** : **N = 1 476 patients uniques complets** téléchargés intégralement depuis Zenodo (`fold0–fold4`, `1 051` négatifs, `425` positifs `ISUP ≥ 2`, ratio `2.47:1`), évalués sous protocole sans fuite (`held_out_ratio = 0.0`, `inner_val_ratio = 0.15`, `seed = 42`, *early stopping* sur `inner_val`). Les baselines cliniques (`M0 LogReg`, `M0 GBoost`, `ClinicalOnlyMLP`) ont été ré-évaluées sur exactement les mêmes 1 476 patients et 5 plis (`scripts/evaluate_twostage_n1476.py`).

### 5.1 Résultats 5-Fold CV & Métriques OOF (`N = 1 476`, `results/twostage_n1476_summary.csv`)

| Modèle (`N = 1 476`) | 5-Fold AUROC (Moy ± SD `ddof=1`) | OOF AUROC [IC 95 %] | OOF AUPRC | Spec@90 (OOF) | ECE brut (*eq-freq*) | **ECE Logistique** | Brier Logistique | AURC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ClinicalOnlyMLP`** | **`0.7574 ± 0.0420`** | **`0.7552`** `[0.729, 0.782]` | **0.5475** | **0.366** | 0.1114 | **0.0208** | **0.1709** | **0.1429** |
| **`M0` LogReg** | `0.7543 ± 0.0469` | `0.7524` `[0.726, 0.780]` | 0.5441 | 0.342 | 0.1705 | 0.0380 | 0.1720 | 0.1456 |
| **`M0` GBoost** | `0.7410 ± 0.0428` | `0.7376` `[0.711, 0.765]` | 0.4996 | 0.343 | **0.0232** | 0.0254 | 0.1773 | 0.1509 |
| **`Two-Stage` (`phase5_c7_hires_twostage`)** | `0.7412 ± 0.0475` | `0.7182` `[0.691, 0.747]` | 0.4985 | 0.338 | `0.0650` | `0.0225` | 0.1831 | 0.1710 |
| **`Stage 1` IRM seule (`phase4_segresnet_cross_attention_hires`)** | `0.5766 ± 0.0421` | `0.5480` `[0.516, 0.579]` | 0.3308 | 0.153 | 0.1266 | 0.0480 | 0.2046 | 0.2565 |

*Détail par pli (`outer val` AUROC)* :
- **`Stage 1` (IRM seule)** : Fold 1 = `0.5799` (ep 27), Fold 2 = `0.5447` (ep 11), Fold 3 = `0.6229` (ep 35), Fold 4 = `0.5244` (ep 11), Fold 5 = `0.6111` (ep 23).
- **`Stage 2` (`Two-Stage`)** : Fold 1 = `0.7430` (ep 12), Fold 2 = `0.7489` (ep 12), Fold 3 = `0.7593` (ep 30), Fold 4 = `0.6631` (ep 10), Fold 5 = **`0.7914`** (ep 24).

### 5.2 Tests de DeLong appariés + Holm-Bonferroni (`N = 1 476`, `results/twostage_n1476_delong.csv`)

| Comparaison (`N = 1 476`) | OOF AUROC A | OOF AUROC B | $\Delta$ AUROC | IC 95 % DeLong | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Two-Stage` vs `Stage 1` (IRM seule)** | 0.7182 | 0.5480 | **+0.1702** | `[+0.1374, +0.2030]` | `< 0.0001` | **`< 0.0001`** | Significatif |
| **`Two-Stage` vs `M0` LogReg** | 0.7182 | 0.7524 | `-0.0342` | `[-0.0529, -0.0156]` | `0.000316` | **`0.000948`** | Inférieur (`M0` > `Two-Stage`) |
| **`Two-Stage` vs `ClinicalOnlyMLP`** | 0.7182 | 0.7552 | `-0.0370` | `[-0.0554, -0.0187]` | `0.000076` | **`0.000304`** | Inférieur (`MLP` > `Two-Stage`) |
| **`Two-Stage` vs `M0` GBoost** | 0.7182 | 0.7376 | `-0.0194` | `[-0.0396, +0.0007]` | `0.0587` | `0.1174` | Non significatif |
| **`ClinicalOnlyMLP` vs `M0` LogReg** | 0.7552 | 0.7524 | `+0.0028` | `[-0.0066, +0.0122]` | `0.5559` | `0.5559` | Parité |

### 5.3 Stress Test d'Ablation de Modalités sur les 5 Plis (`results/twostage_n1476_ablation_5fold.csv`)

| Condition (`phase5_c7_hires_twostage`, 5 folds) | OOF AUROC (`N = 1 476`) | $\Delta$ OOF vs Clean | Moyenne 5 folds ± SD (`ddof=1`) |
| :--- | :---: | :---: | :---: |
| **Référence propre (`clean`)** | `0.7179` | `0.0000` | `0.7413 ± 0.0482` |
| **Sans `T2W`** (`missing_t2w`) | `0.7187` | `-0.0008` | `0.7419 ± 0.0514` |
| **Sans `ADC`** (`missing_adc`) | `0.7250` | `-0.0072` | `0.7465 ± 0.0536` |
| **Sans `HBV`** (`missing_hbv`) | `0.7250` | `-0.0071` | `0.7420 ± 0.0534` |
| **Sans `CLINICAL` *(IRM seule dans Stage 2)*** | **`0.5816`** | **`+0.1362`** | **`0.5905 ± 0.0645`** |

### 5.4 Conclusions Scientifiques Clés (Étape 5)
1. **La *modality laziness* est partiellement levée, mais le vrai goulot d'étranglement est la faiblesse du signal IRM 3D *from scratch*** :
   - L'inférence IRM seule au sein du modèle joint (`missing_clinical`) passe de `0.5316` (`ModDrop`) / `0.5457` (`M8 Hi-Res`) à **`0.5905 ± 0.0645`** en moyenne 5-fold (`0.5816` OOF) — dépassant même le `Stage 1` IRM seul (`0.5766` moy. / `0.5480` OOF). Le mécanisme Two-Stage (warmup + LR différentiels + perte auxiliaire IRM) a donc bien empêché l'effondrement des encodeurs 3D.
   - En outre, `Two-Stage` obtient la **meilleure calibration native de tous les modèles profonds** (`ECE brut = 0.0650`, et **`0.0225`** après recalibration logistique 2 paramètres).
2. **Pourquoi l'AUROC globale reste inférieure à `M0 LogReg` (`0.718` vs `0.752` OOF, $p_{\text{Holm}} < 0.001$)** :
   - Entraîner 3 encodeurs 3D `SegResNet` *from scratch* en `128×128×20` uniquement à partir d'un label binaire patient-level (sans supervision spatiale des masques de lésions) plafonne à `AUROC ≈ 0.58` en Stage 1.
   - Contraindre le modèle joint (`aux_img_loss_weight = 0.30`, `lr_clin = 1e-5`) à s'appuyer fortement sur des embeddings IRM bruités (`0.58`) pénalise légèrement la discrimination globale par rapport aux biomarqueurs cliniques seuls (`0.755`).
3. **Verdict définitif pour le Chapitre 5 (Perspectives)** :
   - La boucle diagnostique est scientifiquement complète : ni le *modality dropout* seul (`Step 3`), ni le pré-entraînement Two-Stage supervisé uniquement au niveau patient (`Step 5`) ne suffisent à dépasser `M0 LogReg` avec des encodeurs 3D initialisés aléatoirement.
   - Le levier indispensable identifié pour les travaux futurs est le **pré-entraînement 3D à supervision spatiale** (tête auxiliaire de segmentation lésionnelle sur les masques experts PI-CAI ou pré-entraînement auto-supervisé 3D à grande échelle) afin de porter la branche IRM seule au-dessus de `0.75–0.80` avant fusion multimodale.


---

## Étape 6 — Percée Scientifique : Supervision Auxiliaire de Segmentation Lésionnelle 3D (`AuxLesionSegHead3D`, `N = 1 476`) — Validation Statistique de `H1` et `H3`

> **Hypothèse testée** : Suite au diagnostic de l'Étape 5, ajouter une tête FPN 3D légère (`AuxLesionSegHead3D`, ~150K paramètres) fusionnant les cartes pyramidales (`1/8`, `1/4`, `1/2`) des 3 encodeurs `SegResNet` (`T2W`, `ADC`, `HBV`) avec une perte combinée `CE(patient) + 1.0 · [0.5 · WeightedBCE(pos_weight=10) + 0.5 · SoftDice]` sur les masques lésionnels PI-CAI recalés (`425/425` cas positifs couverts, `128×128×20`).  
> **Évaluation stricte sans fuite** : 5-Fold CV (`N = 1 476`, `inner_val = 15 %`, `held_out = 0.0`), fusion tardive multimodale (`AuxSeg MRI focal score + M0 LogReg`) ajustée strictement hors-échantillon sur les 4 autres plis (`j ≠ k`, zéro fuite), comparée à `M0 LogReg` par test de **DeLong apparié + Holm-Bonferroni** (`scripts/evaluate_auxseg_5fold.py`).

### 6.1 Résultats 5-Fold & OOF (`N = 1 476`, `results/auxseg_n1476_5fold_summary.csv`)

| Modèle (`N = 1 476`) | 5-Fold AUROC (`ddof=1`) | **OOF AUROC [IC 95 %]** | OOF AUPRC | **Spec@90 (OP1)** | ECE Logistique | **AURC** | **Dice 3D lésions (`@0.5`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Fusion AuxSeg 3D + Clinique`** | **`0.7775 ± 0.0257`** | **`0.7765`** `[0.750, 0.802]` | **0.5924** | **`0.4197`** | `0.0242` | **`0.1303`** | **`0.4011 ± 0.2836`** |
| **`M0` LogReg (`clinique seule`)** | `0.7543 ± 0.0469` | `0.7524` `[0.726, 0.780]` | 0.5441 | `0.3415` | `0.0380` | `0.1456` | — |
| **`AuxSeg` IRM seule (`p99.5` focal)** | `0.7096 ± 0.0693` | **`0.7050`** `[0.675, 0.735]` | 0.4910 | `0.2409` | `0.0356` | `0.1834` | **`0.4011 ± 0.2836`** |
| **`AuxSeg` IRM seule (`max` focal)** | `0.6838 ± 0.0270` | `0.6757` `[0.645, 0.707]` | 0.4408 | `0.2256` | **`0.0183`** | `0.1987` | `0.4011 ± 0.2836` |
| **`AuxSeg` IRM seule (tête GAP)** | `0.6400 ± 0.0697` | `0.6262` `[0.595, 0.657]` | 0.4119 | `0.2724` | `0.0371` | `0.2071` | `0.4011 ± 0.2836` |
| **`Stage 1` IRM seule *(sans seg.)*** | `0.5766 ± 0.0421` | `0.5480` `[0.516, 0.579]` | 0.3308 | `0.1533` | `0.0480` | `0.2565` | — |

*Détail par pli (`AuxSeg` IRM seule `p99.5` / `Dice 3D`)* :
- **Fold 1** : `p99.5 AUROC = 0.7775`, `Dice 3D = 0.4112` (`n = 74`)
- **Fold 2** : `p99.5 AUROC = 0.7391`, `Dice 3D = 0.4404` (`n = 69`)
- **Fold 3** : `p99.5 AUROC = 0.5996`, `Dice 3D = 0.3506` (`n = 76`)
- **Fold 4** : `p99.5 AUROC = 0.6885`, `Dice 3D = 0.3788` (`n = 81`)
- **Fold 5** : `p99.5 AUROC = 0.7436`, `Dice 3D = 0.4288` (`n = 79`)

### 6.2 Tests de DeLong Appariés + Holm-Bonferroni (`N = 1 476`, `results/auxseg_n1476_delong.csv`)

| Comparaison (`N = 1 476`) | OOF AUROC A | OOF AUROC B | **$\Delta$ AUROC** | IC 95 % DeLong | $p_{\text{raw}}$ | **$p_{\text{Holm}}$** | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`AuxSeg p99.5` vs `Stage 1` (sans seg.)** | 0.7050 | 0.5480 | **`+0.1570`** | `[+0.1115, +0.2025]` | `< 0.0001` | **`< 0.0001`** | **Très significatif** |
| **`AuxSeg max` vs `Stage 1` (sans seg.)** | 0.6757 | 0.5480 | **`+0.1277`** | `[+0.0835, +0.1718]` | `< 0.0001` | **`< 0.0001`** | **Très significatif** |
| **`Fusion AuxSeg + Clin` vs `M0 LogReg`** | **0.7765** | **0.7524** | **`+0.0241`** | **`[+0.0091, +0.0391]`** | **`0.00164`** | **`0.00242`** | **Significatif (`H1` validée !)** |
| **`Fusion AuxSeg + Clin` vs `AuxSeg max`** | 0.7765 | 0.6757 | **`+0.1009`** | `[+0.0750, +0.1267]` | `< 0.0001` | **`< 0.0001`** | **Très significatif** |

### 6.3 Synthèse Scientifique Majeure (Étape 6)
1. **Validation formelle de `H1` ($p_{\text{Holm}} = 0.0024$)** : dès que les encodeurs 3D `SegResNet` reçoivent une supervision lésionnelle dense (`AuxLesionSegHead3D`), l'IRM seule bondit de **`+0.157` AUROC** (`0.548 → 0.705`), et sa fusion hors-échantillon avec les 4 variables cliniques surpasse **statistiquement** `M0 LogReg` (**`0.7765` vs `0.7524`**, $\Delta = +0.0241$, $p_{\text{Holm}} = 0.0024$) tout en réduisant de moitié la variance inter-plis (`SD = 0.0257` vs `0.0469`).
2. **Impact clinique direct à 90 % de sensibilité (OP1)** : la spécificité grimpe de **`34.15 %` (`M0 LogReg`) à `41.97 %` (`+7.82` points)**, l'ECE logistique tombe à **`0.0242`** et l'AURC atteint **`0.1303`** (meilleur risque sélectif de toute l'étude).
3. **Validation de la localisation focale 3D (`H3`)** : le Dice 3D sur les 379 masques positifs non nuls atteint **`0.4011`** (contre `0.005–0.043` en Grad-CAM++ faiblement supervisé), démontrant que la supervision auxiliaire lésionnelle résout simultanément le goulot d'étranglement de discrimination (`H1`) et d'explicabilité spatiale (`H3`).


---

## Étape 7 — Validation Externe *Zero-Shot* sur TCIA `Prostate-MRI-US-Biopsy` (`N = 796` patients UCLA)

> **Protocole strict anti-fuite (*Freeze Package v1*)** : Aucun ré-entraînement, aucun ré-ajustement des statistiques cliniques, de la recalibration logistique ni des seuils OP1/OP2. Les 5 checkpoints gelés `phase4_segresnet_hires_auxseg/fold_{1..5}/best.pt` (vérifiés par empreinte SHA-256 via `results/freeze_package_auxseg_v1.json`) sont inférés en ensemble 5-fold *zero-shot* sur **N = 796 patients complets** (`T2W + ADC + HBV` + `Age` + `PSA` + `Volume` + `PSAD` + biopsie `ISUP ≥ 2`, zéro chevauchement avec PI-CAI) issus de la collection publique TCIA/IDC `Prostate-MRI-US-Biopsy` (UCLA, États-Unis ; `462` csPCa [`58,0 %`] / `334` non-csPCa).

### 7.1 Résultats Externes *Zero-Shot* (`results/external_tcia_prostate_mri_us_biopsy_summary.csv` & `_delong.csv`)

| Modèle gelé (`N = 796` TCIA, *Zero-Shot*) | **AUROC [IC 95 %]** | AUPRC | Seuil OP1 gelé | **OP1 Sens.** | **OP1 Spec.** | Biopsies évitées / 100 | OP2 Sens. / Spec. | ECE (*eq-freq*) | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Fusion AuxSeg 3D + Clinique`** *(gelé)* | **`0.7560`** `[0.723, 0.789]` | **`0.7989`** | `0.153` | `0.8766` | **`0.4222`** | **`24.87`** | **`0.6494`** / `0.7335` | `0.3032` | `0.2975` |
| **`M0 LogReg`** *(gelé)* | `0.7490` `[0.716, 0.781]` | `0.7970` | `0.161` | `0.8874` | `0.3952` | `23.12` | `0.5671` / **`0.7904`** | `0.2720` | `0.2784` |

- **Test de DeLong apparié externe (`Fusion` vs `M0 LogReg`)** : $\Delta\text{AUROC} = \mathbf{+0.0070}$ (`IC 95 % [-0.0055, +0.0195]`, $p = 0.2719$).

### 7.2 Enseignements Cliniques & Méthodologiques Majeurs (Étape 7)
1. **Robustesse trans-atlantique de la discrimination** : malgré un changement complet d'institution, de protocole d'acquisition IRM (UCLA, USA vs 3 centres néerlandais) et un doublement de la prévalence (`28,8 %` PI-CAI → `58,0 %` TCIA), la fusion `AuxSeg 3D + Clinique` conserve **`AUROC = 0.7560`** (baisse de seulement `-0.0205` vs `0.7765` sur PI-CAI) et reste directionnellement au-dessus de `M0 LogReg` (`+0.0070` AUROC, `+2.7` pts de spécificité à OP1, `+8.2` pts de sensibilité à OP2).
2. **Preuve empirique du *Prior Probability Shift* sur la calibration** : l'ECE passe de `0.024` (PI-CAI) à `0.272–0.303` sur TCIA pour **les deux modèles**, conséquence mathématique directe du passage de la prévalence de `28,8 %` à `58,0 %` ($\Delta\text{log-odds} \approx +1.23$). Cela démontre concrètement qu'avant tout déploiement clinique dans un nouveau centre (notamment en Afrique / cohorte sénégalaise), une **recalibration locale de l'intercept** sur la prévalence du site est indispensable même lorsque la discrimination et les seuils OP1 transfèrent solidement.
