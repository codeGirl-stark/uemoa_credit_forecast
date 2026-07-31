# Changelog

Toutes les modifications notables de ce projet sont consignees dans ce fichier.

Le format suit [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/),
et le projet adhere au [versionnage semantique](https://semver.org/lang/fr/).

## [Non publie]

### Ajoute
- Module `src/config.py` centralisant toutes les constantes du projet.
- Orchestrateur `src/run_pipeline.py` avec etapes isolees et mode dry-run.
- Fichier `pyproject.toml` avec configuration de black, ruff, pytest et coverage.
- Tests d'integration des sources de donnees avec appels reseau simules.
- Tests de fumee du pipeline complet et tests de conformite aux regles du projet.
- Sauvegarde horodatee des modeles entrainee dans `models/`, avec les
  hyperparametres correspondants au format JSON.
- Journal des transformations de donnees dans `data/processed/`.
- Fichier `.gitignore` couvrant secrets, environnements et artefacts.

### Modifie
- Les modules `data`, `models`, `validation` et `simulation` tirent desormais
  leurs constantes de `src/config.py` au lieu de les definir localement.
- La graine aleatoire est definie une seule fois, dans `config.RANDOM_STATE`.

### Supprime
- Appel a `print()` dans `src/validation.py`, remplace par `logger.exception`
  afin de conserver la pile d'appels.
- Fichier `pytest.ini`, la configuration etant reprise dans `pyproject.toml`.

## [1.0.0] - 2026-07-29

Livrable final de la phase 3 : extension du perimetre et protocole d'evaluation
conclusif.

### Ajoute
- Panel africain etendu de 21 pays sur 1990-2024, soit 735 observations,
  reunissant UEMOA, CEMAC et economies a change flottant.
- Protocole de validation a quinze origines de prevision glissantes.
- Prevision naive de reference, seuil minimal que tout modele doit franchir.
- Tests de Diebold-Mariano avec correction de Harvey, Leybourne et Newbold.
- Intervalles de confiance par bootstrap par blocs mobiles.
- Metrique MASE, rapportee a la prevision naive en echantillon.
- Estimateur d'Anderson-Hsiao pour la correction du biais dynamique.
- Modeles Elastic Net et LightGBM.
- Simulation de Monte-Carlo quantifiant le biais de Nickell selon la longueur
  du panel.
- Carnet `07_simulation_monte_carlo.ipynb`.
- Decomposition des resultats par regime de change.

### Modifie
- Periode d'etude portee de 2000-2024 a 1990-2024, ce qui fait entrer la
  devaluation du franc CFA de 1994 dans l'echantillon.
- Panel UEMOA porte de 200 a 280 observations.
- Echantillon d'entrainement des modeles d'apprentissage automatique porte de
  152 a 296 observations.
- Nombre de modeles compares porte de 4 a 9.

### Corrige
- Biais de Nickell affectant le panel a effets fixes, desormais mesure et
  documente par simulation.
- Comparaison de modeles evalues sur des perimetres differents, desormais
  scindee en deux tableaux distincts.
- Prevision du panel a effets fixes, qui ne restituait que la composante
  intra-individuelle.

### Remarques
- L'estimateur GMM en systeme prevu initialement a ete remplace par celui
  d'Anderson-Hsiao : la bibliotheque `pydynpd` 0.2.2, seule implementation
  Python disponible, est incompatible avec NumPy 2.x et sans version corrigee.
- Les indicateurs de gouvernance ne couvrent que les huit pays de l'UEMOA sur
  2000-2024, l'endpoint correspondant de la Banque mondiale etant indisponible
  lors de la collecte.

## [0.3.0] - 2026-06-18

### Ajoute
- Modeles Random Forest et XGBoost avec analyse des valeurs de Shapley.
- Carnets `04_ml_models.ipynb`, `05_comparaison_finale.ipynb`,
  `06_dashboard.ipynb`.

## [0.2.0] - 2026-06-18

### Ajoute
- Modele ARDL pour le Benin et panel a effets fixes pour l'UEMOA.
- Tests de stationnarite, de Mundlak et de Breusch-Pagan.
- Carnets `02_tests_statistiques.ipynb` et `03_modeles_econometriques.ipynb`.

## [0.1.0] - 2026-06-17

### Ajoute
- Collecte automatisee des indicateurs de la Banque mondiale, du FMI et des
  indicateurs de gouvernance.
- Serie de taux directeur de la BCEAO.
- Panel UEMOA 2000-2024, 200 observations sur 28 variables.
- Carnet `01_exploration.ipynb`.
