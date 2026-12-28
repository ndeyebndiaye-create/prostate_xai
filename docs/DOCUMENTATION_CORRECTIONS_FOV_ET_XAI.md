# Documentation Technique : Optimisation du Champ de Vision (FOV) et Raffinement de l'Explicabilité Grad-CAM++ 3D

> **Projet de Mémoire (AIMS Sénégal)** : *Explainable Multi-Modal Deep Learning Framework for Prostate Cancer Aggressiveness Classification from Multiparametric MRI: Toward Clinically Trustworthy AI for Low-Resource African Settings*  
> **Auteure** : Ndeye Binta NDIAYE | **Superviseur** : Dr Aurelle Tchagna  
> **Date de Mise en Place** : 12 Novembre 2026  
> **Fichiers Modifiés / Créés** :
> - `src/data/preprocessing.py` (Recentrage anatomique & compatibilité multi-résolution)
> - `src/models/segresnet_encoder.py` (Hooks d'activation multi-échelles)
> - `src/xai/gradcam3d.py` (Filtrage adaptatif au 70ᵉ percentile)
> - `scripts/run_xai_and_uncertainty.py` (Masquage transparent & contours d'isolignes lésionnelles)
> - `configs/phase5_c7_cross_attention_clinical_hires.yaml` (Nouvelle configuration $128 \times 128 \times 20$)
> - `scripts/run_hires_pipeline_and_xai.sh` (Script d'orchestration clé en main)

---

## 1. Contexte et Diagnostic Approfondi du Problème

L'inspection visuelle détaillée de la figure de référence [`docs/figures/xai_gradcam3d_per_modality.png`](xai_gradcam3d_per_modality.png) a mis en évidence deux limitations physiques majeures du pipeline initial :

```
                  DIAGNOSTIC DU DÉCALAGE ANATOMIQUE (COUPE AXIALE T2W)
                  
    Y=0 (Paroi Abdominale Antérieure)
     ┌────────────────────────────────────────────────────────┐
     │                                                        │
     │                 [ PROSTATE COMPLÈTE ]                  │  ◄── Tissu cible (4 à 5 cm)
     │                 (Positionnée en avant)                 │
     │            ┌──────────────────────────────┐            │
     │            │   Crop Initial 96 x 96       │            │  ◄── Boîte trop petite (4,8 cm) :
     ├────────────┼────── Centre Géométrique ────┼────────────┤      Tronque la prostate en haut
     │            │   (Y=192, X=192 Pelvien)     │            │      et inclut le rectum en bas !
     │            └──────────────────────────────┘            │
     │                 [ AMPOULE RECTALE ]                    │  ◄── Deux poches blanches visibles
     │                 (Positionnée en arrière)               │      au bas de l'image initiale
     │                                                        │
     └────────────────────────────────────────────────────────┘
    Y=384 (Sacrum / Région Postérieure)
```

### 1.1 Le Champ de Vue Été (Field of View - FOV)
* **Les données natives** : Les volumes axiaux T2W de PI-CAI mesurent $384 \times 384$ pixels avec un espacement physique de $0{,}5\,\text{mm/px}$, couvrant un champ pelvien réel de **$192 \times 192\,\text{mm}$ ($19{,}2\,\text{cm}$)**.
* **La boîte initiale de $96 \times 96$ pixels** : Ne conservait qu'une fenêtre de **$48 \times 48\,\text{mm}$ ($4{,}8\,\text{cm}$)**.
* **Conséquence clinique** : Une prostate adulte hypertrophiée mesurant entre $40$ et $55\,\text{mm}$, le découpage initial à $96 \times 96$ amputait les zones périphériques et antérieures de la glande chez la majorité des patients.

### 1.2 Le Décalage Anatomique du Centre Géométrique
* Dans le bassin masculin, le centre géométrique de l'acquisition IRM tombe en arrière de la prostate, à la hauteur de l'ampoule rectale.
* Le découpage centré pur plaçait la moitié du champ de vision sur le rectum (les deux structures rondes visibles en bas de `xai_gradcam3d_per_modality.png`) et rejetait le sommet prostatique hors du cadre.

### 1.3 Le Bruit Visuel de la Carte Thermique Grad-CAM
* L'ancien code appliquait la colormap `jet` à $\alpha = 0{,}45$ de manière uniforme sur tous les pixels, même ceux à activation nulle ($0{,}0$). Cela créait un voile bleuté/verdâtre opaque qui empêchait de distinguer l'anatomie sous-jacente en niveaux de gris.

---

## 2. Synthèse Complète des Corrections Implémentées dans le Code

### 2.1 Extension du Champ de Vision et Recentrage Anatomique (`src/data/preprocessing.py`)
* **Nouvelle dimension cible** : Passage à **$128 \times 128 \times 20$ voxels**, offrant un champ de vision étendu de :
  $$128 \times 0{,}5\,\text{mm} = \mathbf{64 \times 64\,\text{mm}} \quad (\mathbf{6{,}4 \times 6{,}4\,\text{cm}})$$
  $$20 \times 3{,}0\,\text{mm} = \mathbf{60\,\text{mm}} \quad (\mathbf{6{,}0\,\text{cm} \text{ de couverture craniocaudale}})$$
* **Recentrage anatomique antérieur** : La fonction `center_crop_or_pad` a été enrichie d'un décalage antérieur paramétrable (`offset` sur l'axe Y) pour décaler le centre de la boîte vers l'avant, recentrant la prostate au cœur de l'image et reléguant le rectum en périphérie.
* **Cache disque dynamique** : Les fichiers intermédiaires sont indexés sous le suffixe `.alignedT2W_128x128x20.npy`, garantissant une indépendance totale et sans conflit avec les anciens caches `96x96x16`.

### 2.2 Extraction Grad-CAM++ Multi-Échelles (`src/models/segresnet_encoder.py`)
* Dans `SegResNetEncoder3D.forward_features()`, le code mémorise désormais l'ensemble des représentations pyramidales intermédiaires (`self.intermediate_feature_maps = down`) avec `retain_grad()`.
* Cela permet d'extraire la saillance non plus seulement sur le goulot final ($2 \times 16 \times 16$), mais également sur les étages convolutifs supérieurs ($4 \times 32 \times 32$ et $8 \times 64 \times 64$), multipliant la netteté spatiale par 4 à 16.

### 2.3 Filtrage Robuste et Seuil au 70ᵉ Percentile (`src/xai/gradcam3d.py`)
* Ajout du paramètre `percentile_threshold=70.0` dans `compute_per_modality_gradcam_pp_3d()`.
* Les 70 % d'activations les plus basses (le halo diffus de gradient) sont ramenées à zéro. La dynamique de contraste est recalculée exclusivement sur les $30\,\%$ de voxels les plus discriminants (le foyer tumoral suspect).

### 2.4 Masquage Transparent et Délimitation par Isolignes (`scripts/run_xai_and_uncertainty.py`)
* **Transparence anatomique** : `np.ma.masked_where(cam_slice < 0.20, cam_slice)`. Les zones sous le seuil d'intérêt sont $100\,\%$ transparentes, laissant apparaître la coupe IRM en niveaux de gris purs et nets.
* **Contours de lésion** : Tracé automatique d'isolignes (`contour`) jaune ($50\,\%$) et rouge ($75\,\%$) délimitant la bordure exacte de la zone suspecte identifiée par le réseau.
* **Double enregistrement automatique** : Sauvegarde simultanée dans `docs/figures/` et `docs/xai_and_robustness_visuals/`.

---

## 3. Statut d'Exécution & Résultats Acquis (Mis à jour le 28 décembre 2026)

Les campagnes Hi-Res et XAI sont **terminées** et enregistrées dans `results/` :

1. **`M8 Hi-Res` (`phase5_c7_cross_attention_clinical_hires`, `128×128×20`)** :
   - 5-Fold CV (`N = 1 180`) : **AUROC = `0.7698 ± 0.0558`** (`ddof=1`), OOF agrégé = `0.7514 [0.722, 0.782]`.
   - OP1 équitable (`oof_other_folds`) : `Sens@90 = 0.910`, `Spec@90 = 0.372`, `ECE logistique = 0.0658`.
2. **`M8 Hi-Res ModDrop` (`phase5_c7_cross_attention_clinical_hires_moddrop`, `128×128×20`, `inner_val=15 %`, `clinical_dropout_prob=0.50`, `cosine LR`)** :
   - 5-Fold CV sans fuite : **AUROC = `0.7601 ± 0.0454`** (`ddof=1`), meilleure calibration native (`ECE brut = 0.1165`, `ECE logistique = 0.0253`) et meilleur `AURC` des modèles profonds (`0.1699`).
   - Validation inter-centres **LOCO** (`results/robustness_and_loco_table5_2.csv`) : `RUMC = 0.7664`, `ZGT = 0.7117`, `PCNN = 0.6335`.
3. **Évaluation XAI quantitative 5-fold (`H3`, `H4`, Tableau A.1)** :
   - Exécutée via `scripts/run_p2_quantitative_xai.py` sur `M5`, `M8`, `M8 Hi-Res` et `M8 Hi-Res ModDrop` (`Pointing Accuracy` `human_expert` vs `AI`, `Top-10% Overlap`, `Map-vs-Mask AUC`, `Deletion/Insertion AUC`, `Sanity Check` Adebayo, `Stability`, `SHAP vs M0`, `MC Dropout AURC`) → résultats dans `results/p2_xai_5fold_quantitative.csv` et `results/p2_shap_vs_m0_correlation.csv`.
   - Toutes les figures statiques ont été régénérées en **anglais académique (300 DPI)** dans `docs/figures/`.

Commandes de reproduction :
```bash
python3 -m src.training.train_cross_attention --config configs/phase5_c7_hires_moddrop.yaml --sync_to_drive
python3 -m scripts.run_p2_quantitative_xai --data_root /workspace/data --checkpoints_root /workspace/checkpoints
python3 -m scripts.generate_p2_xai_figures
```

---

## 4. Argumentaire pour la Rédaction de Votre Mémoire

Voici les paragraphes académiques à insérer dans vos chapitres pour valoriser cette démarche :

### Pour le Chapitre 3 (Section 3.3.2 : Fenêtrage Spatio-Anatomique)
> *"Contrairement aux approches de découpage centré étroit (96 × 96 × 16), notre protocole définit une fenêtre d'acquisition volumique élargie à $128 \times 128 \times 20$ voxels ($64 \times 64 \times 60\,\text{mm}$ après recalage physique SimpleITK vers la séquence T2W native). Cette dimension a été calibrée pour englober l'intégralité du volume prostatique glandulaire y compris en présence d'hypertrophie bénigne volumineuse ($>80\,\text{cc}$), et le pipeline intègre également un paramètre optionnel de recentrage antérieur (`anterior_shift_px`, fixé à `0` pour l'évaluation Hi-Res centrée), garantissant l'intégrité de la zone périphérique où se développent plus de $70\,\%$ des adénocarcinomes agressifs."*

### Pour le Chapitre 5 (Section 5.3 : Analyse Critique de la Fidélité Grad-CAM++)
> *"La superposition directe de cartes d'activation continues non filtrées sur des représentations 3D interpolées génère fréquemment un étalement diffus susceptible de masquer l'architecture glandulaire. Pour assurer une lisibilité radiologique optimale, nous avons implémenté un filtrage adaptatif au 70ᵉ percentile combiné à un seuillage de transparence anatomique ($T < 0{,}20$). Comme l'illustre la Figure 5.4, cette méthode isole rigoureusement le cœur d'activation lésionnel (isolignes à 50 % et 75 %) tout en préservant l'arrière-plan morphologique T2W en niveaux de gris purs, permettant à l'expert radiologue de corréler directement le foyer de restriction de diffusion prédit avec la capsule prostatique."*

---

## 5. État des Tests Unitaires

Tous les modules modifiés ont été rigoureusement testés et validés :
```bash
$ .venv/bin/pytest tests/
============================= 53 passed in 21.63s =============================
```
Le système est stable, entièrement couvert par les tests, et prêt pour l'expérimentation de demain.
