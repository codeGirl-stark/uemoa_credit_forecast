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
| Panel comparatif | absent | **735 obs** (21 pays, 4 régimes de change) |
| Modèles comparés | 4 | **9** |
| Protocole d'évaluation | 1 découpe train/test | **15 origines glissantes** |
| Tests de significativité | aucun | **Diebold-Mariano + bootstrap par blocs** |
| Référence naïve | absente | **marche aléatoire** |
| Biais de Nickell | non traité | **mesuré par Monte-Carlo** |
| Périmètre des tests | sans objet | **un jeu de tests par périmètre** |
| Protocole de prévision | conditionnel, non signalé | **conditionnel signalé, variante ex ante** |

**> Lire d'abord [`resultats/SYNTHESE_RESULTATS.md`](resultats/SYNTHESE_RESULTATS.md).** Tous les chiffres du chapitre 4 y sont, avec leur interprétation.

---

## Le résultat en une phrase

Aucun des huit modèles testés ne bat significativement une simple marche aléatoire, sur aucun des deux périmètres, ni en prévision conditionnelle ni en prévision ex ante. La persistance de la série concentre près de 70 % de l'information prédictive. L'apport neuf du travail est méthodologique : les déterminants du crédit diffèrent nettement d'un régime de change à l'autre, et les méthodes à base d'arbres échouent hors du domaine couvert par leur échantillon d'apprentissage.

> **Révision du 19 août 2026.** Un audit a invalidé la conclusion précédente sur le régime de change, corrigé le périmètre des tests de significativité et documenté le caractère conditionnel du protocole. Voir la section 12 de la synthèse.

---

## Arborescence

```
UEMOA_Phase3_1990_2024/
+-- README.md                        ce fichier
+-- requirements.txt                 versions figées
+-- pyproject.toml                   black, ruff, pytest, coverage
+-- CHANGELOG.md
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
|   +-- config.py                    toutes les constantes du projet
|   +-- data.py                      panels, pays, régimes, retards, découpes
|   +-- validation.py                métriques, origine glissante, Diebold-Mariano, bootstrap
|   +-- tests_stats.py               racine unitaire, dépendance transversale, Chow
|   +-- models/                      les 9 modèles derrière une interface unique
|   +-- simulation.py                Monte-Carlo, biais de Nickell
|   +-- run_pipeline.py              orchestrateur, quatre étapes isolées
|
+-- tests/                           134 tests
|   +-- test_data.py
|   +-- test_validation.py
|   +-- test_models.py
|   +-- test_tests_stats.py
|   +-- test_simulation.py
|   +-- test_collecte.py
|   +-- test_pipeline.py
|   +-- test_panels_reels.py         vérifications sur les panels produits
|
+-- tools/
|   +-- generer_notebooks.py         source des carnets, à modifier avant eux
|
+-- notebooks/                       8 notebooks, tous exécutés
|   +-- 01_exploration.ipynb
|   +-- 02_tests_statistiques.ipynb
|   +-- 03_modeles_econometriques.ipynb
|   +-- 04_ml_models.ipynb
|   +-- 05_comparaison_finale.ipynb
|   +-- 06_dashboard.ipynb
|   +-- 07_simulation_monte_carlo.ipynb
|   +-- 08_projection_benin.ipynb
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
| `diebold_mariano_benin.csv` | Tests de significativité, périmètre Bénin |
| `diebold_mariano_uemoa.csv` | Tests de significativité, périmètre UEMOA, empilés et agrégés |
| `comparaison_protocoles.csv` | Prévision conditionnelle contre prévision ex ante |
| `plafond_extrapolation.csv` | Prévision maximale de chaque modèle contre maximum observé |
| `mape_par_regime.csv` | Erreur relative par régime de change |
| `rmse_par_pays.csv` | Détail par pays, pour repérer un groupe porté par un seul cas |
| `volatilite_par_regime.csv` | Niveau, dispersion et volatilité des variations |
| `tableau_comparatif.tex` | Version LaTeX, périmètre Bénin |
| `tableau_comparatif_uemoa.tex` | Version LaTeX, périmètre UEMOA |
| `recap_chapitre4.csv` | Chiffres clés à citer dans le texte |
| `biais_nickell.csv` | Biais des estimateurs selon T |
| `shap_par_regime.csv` | Importance des variables, un modèle estimé par régime |
| `shap_par_regime_modele_global.csv` | Même décomposition par un modèle global, pour comparaison |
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
| `projection_benin_2025_2026.png` | Projections indicatives, carnet 08 |

---

## Reproduire le travail

L'environnement virtuel est partagé avec le dossier de la phase 2 (lien symbolique `.venv`).

```bash
cd "UEMOA_Phase3_1990_2024"
source .venv/bin/activate

# 1. Collecte (~15 min ; relit le cache de data/raw/phase3/ si présent)
python collects/collect_phase3.py

# 2. Vérification du module partagé, doit afficher 134 passed
pytest

# 2 bis. Régénération des carnets depuis leur source
python tools/generer_notebooks.py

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

**`src/models/`** expose une interface unique :

```python
modele.fit(train_dataframe)     # retourne self
modele.predict(test_dataframe)  # retourne un np.ndarray, une valeur par ligne
```

Les neuf modèles la respectent, qu'ils viennent de statsmodels, linearmodels, scikit-learn, xgboost ou lightgbm. Les modèles estimés sur un seul pays (ARIMA, ARDL) renvoient `NaN` pour les autres pays ; les métriques écartent ces positions.

**`src/validation.py`** ne connaît que cette interface :

```python
previsions = evaluer_en_origine_glissante(modele, panel)
# retourne un DataFrame : iso3, annee, reel, prevu, modele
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

Huit limites sont à énoncer dans le mémoire. Elles sont détaillées en **section 13 de [`resultats/SYNTHESE_RESULTATS.md`](resultats/SYNTHESE_RESULTATS.md)**. Les deux plus importantes :

- **Les séries de taux directeurs BCEAO avant 2000 et l'ensemble de la série BEAC sont saisies à la main** depuis les rapports des banques centrales, faute d'API. À recouper avec les rapports officiels avant publication et à citer en annexe. Ne pas les présenter comme issues d'une source automatisée.
- **Les indicateurs de gouvernance WGI ne couvrent que les 8 pays UEMOA sur 2000-2024**, l'API Banque mondiale étant injoignable au moment de la collecte. Les 13 pays comparateurs n'en ont pas.

---

## Étape suivante

Correction du document du mémoire. Deux niveaux de reprise.

**Les chiffres.** La version du chapitre 4 antérieure à la phase 3 portait sur 2000-2024, 200 observations et 4 modèles, sans test de significativité. Les remplacer par ceux de `figures/memoire/recap_chapitre4.csv` et de la synthèse. Le titre passe de « (2000-2024) » à « **(1990-2024)** ».

**Les passages à retirer.** La version du chapitre 4 générée le 29 juillet 2026 contient trois affirmations que cette révision invalide :

1. Section VII et tableau 4.13, le crédit « sept fois plus prévisible » en zone franc. Artefact du classement du Cap-Vert, à supprimer ou à remplacer par la section 11 de la synthèse.
2. Tableau 4.9 et le commentaire qui l'accompagne, la « remarquable stabilité » des déterminants entre régimes. Artefact d'un modèle global appliqué à trois sous-échantillons.
3. Tableau 4.11, dont les p-valeurs portaient sur 120 observations quand le tableau 4.10 qui le précède en portait 15. Utiliser `diebold_mariano_benin.csv`.
