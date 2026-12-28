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
