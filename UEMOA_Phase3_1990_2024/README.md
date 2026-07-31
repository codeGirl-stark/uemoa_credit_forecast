# Prévision du crédit bancaire en zone UEMOA, Phase 3

**Mémoire Master 2 IA & Big Data, ESGIS**
*Évaluation comparative de modèles économétriques et de machine learning pour la prévision du crédit bancaire dans la zone UEMOA : application au cas du Bénin (1990-2024)*

Ce dossier contient l'intégralité du travail de la phase 3 : collecte, code, tests, notebooks exécutés, figures et résultats. Il est autonome et reproductible.

---

## Ce qui a changé par rapport à la phase 2

| | Phase 2 | Phase 3 |
|---|---|---|
| Période | 2000-2024 | **1990-2024** |
| Panel principal | 200 obs (8 pays) | **280 obs** (8 pays) |
| Panel comparatif |, | **735 obs** (21 pays, 3 régimes de change) |
| Modèles comparés | 4 | **9** |
| Protocole d'évaluation | 1 découpe train/test | **15 origines glissantes** |
| Tests de significativité | aucun | **Diebold-Mariano + bootstrap par blocs** |
| Référence naïve | absente | **marche aléatoire** |
| Biais de Nickell | non traité | **mesuré par Monte-Carlo** |

**> Lire d'abord [`resultats/SYNTHESE_RESULTATS.md`](resultats/SYNTHESE_RESULTATS.md).** Tous les chiffres du chapitre 4 y sont, avec leur interprétation.

---

## Le résultat en une phrase

Aucun des huit modèles testés ne bat significativement une simple marche aléatoire : cinq lui sont indistinguables, trois lui sont inférieurs. La persistance de la série concentre près de 70 % de l'information prédictive. L'apport neuf du travail est ailleurs, la zone franc, à change fixe, a un crédit bancaire environ sept fois plus prévisible que les économies à change flottant.

---

## Arborescence

```
UEMOA_Phase3_1990_2024/
+-- README.md                        ce fichier
+-- requirements.txt                 versions figées
+-- pytest.ini
|
+-- resultats/
|   +-- SYNTHESE_RESULTATS.md         tous les résultats commentés
|
+-- docs/
|   +-- 01_specification.md          conception, justification des choix
|   +-- 02_note_developpement.md     documentation technique du code
|
+-- collects/
|   +-- collect_phase3.py            collecte World Bank / FMI / WGI / taux directeurs
|
+-- src/                             module partagé, cœur du travail
|   +-- data.py                      panels, pays, retards, découpes
|   +-- validation.py                métriques, origine glissante, Diebold-Mariano, bootstrap
|   +-- models.py                    les 9 modèles derrière une interface unique
|   +-- simulation.py                Monte-Carlo, biais de Nickell
|
+-- tests/                           74 tests
|   +-- test_data.py
|   +-- test_validation.py
|   +-- test_models.py
|   +-- test_simulation.py
|   +-- test_panels_reels.py         vérifications sur les panels produits
|
+-- notebooks/                       7 notebooks, tous exécutés
|   +-- 01_exploration.ipynb
|   +-- 02_tests_statistiques.ipynb
|   +-- 03_modeles_econometriques.ipynb
|   +-- 04_ml_models.ipynb
|   +-- 05_comparaison_finale.ipynb
|   +-- 06_dashboard.ipynb
|   +-- 07_simulation_monte_carlo.ipynb
|
+-- data/
|   +-- panel_afrique_1990_2024.csv/.xlsx    735 obs × 40 colonnes
|   +-- panel_uemoa_1990_2024.csv/.xlsx      280 obs × 40 colonnes
|   +-- previsions_econometriques.csv        600 prévisions, 5 modèles
|   +-- previsions_ml.csv                    1740 prévisions, 4 modèles
|   +-- raw/phase3/                          réponses API brutes
|
+-- figures/
    +-- *.png                        figures d'analyse
    +-- memoire/                      livrables du chapitre 4
```

---

## Livrables pour le chapitre 4

Tout est dans `figures/memoire/`.

**Tableaux**

| Fichier | Contenu |
|---|---|
| `tableau_comparatif_benin.csv` | Les 9 modèles sur le même périmètre, **le tableau à citer** |
| `tableau_comparatif_uemoa.csv` | Les 7 modèles couvrant les 8 pays |
| `diebold_mariano_vs_naive.csv` | Tests de significativité contre la marche aléatoire |
| `tableau_comparatif.tex` | Version LaTeX prête à insérer |
| `recap_chapitre4.csv` | Chiffres clés à citer dans le texte |
| `biais_nickell.csv` | Biais des estimateurs selon T |
| `shap_par_regime.csv` | Importance des variables par régime de change |
| `rmse_par_regime.csv` | Performances par régime de change |
| `synthese_tests_statistiques.csv` | Récapitulatif des tests |

**Figures 300 DPI**

| Fichier | Contenu |
|---|---|
| `comparaison_9_modeles_ic.png` | RMSE avec intervalles de confiance |
| `fig_benin_tous_modeles.png` | Bénin, observé contre les 9 modèles |
| `fig_performances_test.png` | RMSE, MAPE, MASE côte à côte |
| `dashboard_tous_modeles.png` | Les 21 pays, 1990-2024 |
| `biais_nickell.png` | Biais selon la longueur du panel |

---

## Reproduire le travail

L'environnement virtuel est partagé avec le dossier de la phase 2 (lien symbolique `.venv`).

```bash
cd "UEMOA_Phase3_1990_2024"
source .venv/bin/activate

# 1. Collecte (~15 min ; relit le cache de data/raw/phase3/ si présent)
python collects/collect_phase3.py

# 2. Vérification du module partagé, doit afficher 74 passed
pytest

# 3. Exécution des notebooks, dans l'ordre
for nb in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3000 "$nb"
done
```

**Pour repartir d'une collecte neuve :** supprimer `data/raw/phase3/*.csv`. Le script retélécharge alors tout depuis les API.

**Environnement de référence :** Python 3.13.5 (minimum requis : 3.11, declare dans pyproject.toml), pandas 3.0.3, numpy 2.4.6, statsmodels 0.14.6, linearmodels 7.0, scikit-learn 1.9.0, xgboost 3.2.0, lightgbm 4.7.0, shap 0.52.0. Versions figées dans `requirements.txt`. `random_state=42` partout.

---

## Comment le code est organisé

Le principe : **les notebooks ne contiennent aucune logique d'estimation.** Tout vit dans `src/`, et les notebooks n'appellent que ces fonctions. C'est ce qui garantit que les neuf modèles sont évalués sur exactement les mêmes découpes, sans quoi le tableau comparatif n'aurait aucune validité.

**`src/models.py`** expose une interface unique :

```python
modele.fit(train_dataframe)     # -> self
modele.predict(test_dataframe)  # -> np.ndarray, une valeur par ligne
```

Les neuf modèles la respectent, qu'ils viennent de statsmodels, linearmodels, scikit-learn, xgboost ou lightgbm. Les modèles estimés sur un seul pays (ARIMA, ARDL) renvoient `NaN` pour les autres pays ; les métriques écartent ces positions.

**`src/validation.py`** ne connaît que cette interface :

```python
previsions = evaluer_en_origine_glissante(modele, panel)
# -> DataFrame : iso3, annee, reel, prevu, modele
```

Ajouter un dixième modèle ne demande donc de toucher ni au protocole, ni aux notebooks de comparaison.

---

## Les neuf modèles

| # | Modèle | Panel | Rôle |
|---|---|---|---|
| 1 | Marche aléatoire | UEMOA | Référence, tout modèle qui ne la bat pas n'apporte rien |
| 2 | ARIMA | Bénin | Référence série temporelle |
| 3 | ARDL | Bénin | T=32 ; test aux bornes et rupture 1994 possibles |
| 4 | Panel à effets fixes | UEMOA | Modèle de la phase 2, prolongé |
| 5 | Anderson-Hsiao IV | UEMOA | Correction du biais de Nickell |
| 6 | Elastic Net | Étendu | Référence linéaire régularisée |
| 7 | Random Forest | Étendu | Ré-entraîné sur 296 obs |
| 8 | XGBoost | Étendu | Idem |
| 9 | LightGBM | Étendu | Troisième famille d'arbres |

---

## Position sur les données générées

La ligne retenue : **on génère des données pour tester une méthode, jamais pour produire un résultat.**

**Écarté**, aucune observation synthétique dans le panel d'estimation. Des données générées à partir des données existantes n'apportent aucune information nouvelle, et une observation synthétique placée dans l'échantillon de test ne mesure plus rien.

**Retenu**, trois usages légitimes :

1. **Bootstrap par blocs** pour les intervalles de confiance sur les métriques (`src/validation.py`)
2. **Simulation de Monte-Carlo** pour quantifier le biais de Nickell, avec des paramètres vrais connus par construction (`src/simulation.py`, notebook 07). Ces données ne rejoignent jamais le panel.
3. **Imputation documentée** de cinq variables explicatives, jamais de la variable cible, avec indicateur `<nom>_impute` permettant de refaire l'analyse sans elles.

---

## Limites

Six limites sont à énoncer dans le mémoire. Elles sont détaillées en **section 10 de [`resultats/SYNTHESE_RESULTATS.md`](resultats/SYNTHESE_RESULTATS.md)**. Les deux plus importantes :

- **Les séries de taux directeurs BCEAO avant 2000 et l'ensemble de la série BEAC sont saisies à la main** depuis les rapports des banques centrales, faute d'API. À recouper avec les rapports officiels avant publication et à citer en annexe. Ne pas les présenter comme issues d'une source automatisée.
- **Les indicateurs de gouvernance WGI ne couvrent que les 8 pays UEMOA sur 2000-2024**, l'API Banque mondiale étant injoignable au moment de la collecte. Les 13 pays comparateurs n'en ont pas.

---

## Étape suivante

Correction du document du mémoire. Tous les chiffres de la version actuelle du chapitre 4 sont périmés : ils portaient sur 2000-2024, 200 observations et 4 modèles, sans test de significativité. Les remplacer par ceux de `figures/memoire/recap_chapitre4.csv` et de la synthèse.

Le titre passe de « (2000-2024) » à « **(1990-2024)** ».
