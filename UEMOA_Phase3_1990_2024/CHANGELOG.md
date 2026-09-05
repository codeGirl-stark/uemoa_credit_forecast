# Changelog

Toutes les modifications notables de ce projet sont consignees dans ce fichier.

Le format suit [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/),
et le projet adhere au [versionnage semantique](https://semver.org/lang/fr/).

## [Non publie]

## [1.1.0] - 2026-08-19

Revision apres audit. Le resultat central est inchange : aucun modele ne bat la
marche aleatoire. Trois conclusions secondaires sont corrigees et une est
retiree.

### Corrige

- **Classement du Cap-Vert.** L'escudo est ancre a parite fixe sur l'euro. Le
  ranger parmi les changes flottants portait a lui seul l'ecart de performance
  attribue au regime de change : le rapport entre le RMSE des flottants et
  celui des unions monetaires passe de 7,47 a 0,91 une fois le pays reclasse.
  La conclusion du chapitre 4 sur la previsibilite comparee des regimes est
  retiree.
- **Perimetre des tests de Diebold-Mariano.** Les p-valeurs etaient calculees
  sur 120 observations et accolees a des metriques calculees sur 15. Un jeu de
  tests est desormais produit par perimetre, et `tests_dm_contre_reference`
  leve une erreur si les modeles compares ne couvrent pas les memes
  observations que la reference.
- **Dependance transversale dans le test de Diebold-Mariano.** Ajout d'une
  variante agregeant le differentiel de perte par annee. La p-valeur de
  XGBoost sur le perimetre UEMOA passe de 0,003 a 0,038.
- **Test CD de Pesaran.** Applique aux niveaux d'une serie I(1), il mesurait
  des tendances communes. Il porte desormais sur les residus de regressions
  ADF individuelles : la statistique passe de 23,2 a 6,4 sur l'UEMOA et de
  42,1 a 10,4 sur le panel etendu.
- **Moments du test d'Im, Pesaran et Shin.** Remplacement de deux constantes
  fixes par une simulation sous l'hypothese nulle, conduite pour la longueur
  de serie observee et pour la regle de selection de retard employee.
- **Nombre de retards des regressions ADF.** Plafonne par la regle de Schwert
  en racine quatrieme. La valeur par defaut de statsmodels produisait des
  statistiques aberrantes sur les series les plus courtes.
- **Prevision de l'ARDL.** Les termes exogenes contemporains, nommes
  `variable.L0`, etaient traites comme des retards : le coefficient
  contemporain s'appliquait a la valeur de l'annee precedente. `predict` ne
  modifie plus l'etat du modele ajuste.
- **Echelle de la MASE.** Les variations etaient prises sur une serie obtenue
  en concatenant les huit pays, ce qui comptait sept changements de pays comme
  des variations annuelles.
- **Decomposition SHAP par regime.** Un modele est estime separement sur chaque
  regime. La stabilite apparente des determinants provenait de l'application
  d'un modele unique a trois sous-echantillons : la part de la persistance
  passe en realite de 66,8 % dans l'UEMOA a 52,3 % chez les flottants.
- **Validation de l'estimateur d'Anderson-Hsiao.** La valeur ponctuelle
  documentee n'etait pas reproductible. Remplacee par une moyenne sur 200
  replications, figee par un test.
- **Chemin absolu** dans `tools/generer_notebooks.py`.

### Ajoute

- Groupe de regime `ancrage fixe`, et `config.RESERVES_REGIME` documentant les
  reserves sur le classement du Nigeria et du Liberia.
- `src/tests_stats.py` : les quatre familles de tests statistiques, jusqu'ici
  ecrites dans les cellules du carnet 02, avec leurs tests unitaires.
- `src/data.ajouter_regime` et recalcul du regime a la lecture du panel : une
  reclassification ne demande plus de relancer la collecte.
- `src/data.decaler_exogenes` et section de robustesse comparant prevision
  conditionnelle et prevision strictement ex ante. Aucun modele ne bat la
  marche aleatoire dans l'un ni l'autre protocole.
- `src/validation.bootstrap_annees_ic`, qui reechantillonne des annees
  entieres sur un panel plutot que des blocs d'observations.
- `src/validation.tableau_comparatif`, jusqu'ici defini dans le carnet 05.
- Diagnostic du plafond d'extrapolation des methodes a base d'arbres et mesure
  de la part des lignes de test completees par des medianes.
- Carnet `08_projection_benin.ipynb` : la projection 2025-2026 du chapitre 4
  circulait sans code associe.
- 32 tests, portant le total de 102 a 134.

### Modifie

- `regime_code` entre dans `FEATURES_DEFAUT` : l'orchestrateur et le carnet 04
  utilisaient jusqu'ici deux listes de variables differentes.
- `src/run_pipeline.py` attend six sorties d'evaluation au lieu de quatre.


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
