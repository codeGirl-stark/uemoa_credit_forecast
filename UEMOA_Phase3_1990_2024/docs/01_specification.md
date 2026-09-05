# Extension du dataset et révision de l'analyse

**Date :** 2026-07-29
**Projet :** Mémoire Master 2, Évaluation comparative de modèles économétriques et de machine learning pour la prévision du crédit bancaire dans la zone UEMOA
**Statut :** validée et mise en œuvre

---

## 1. Motivation

La demande initiale est double : augmenter la taille du jeu de données pour disposer de plus de résultats à comparer, et réviser l'analyse, les modèles actuels ne permettant pas d'étude approfondie.

Le diagnostic fait apparaître deux blocages distincts, qui appellent deux réponses différentes.

**Blocage économétrique, la dimension temporelle.** L'ARDL Bénin est estimé sur T=24. À cette longueur, le test de cointégration aux bornes de Pesaran a une puissance négligeable, aucun test de rupture structurelle n'est exploitable, et l'évaluation hors échantillon repose sur 5 points intégralement situés dans le choc COVID (d'où R²=-3,44, qui mesure la découpe plus que le modèle). Ajouter des pays ne corrige rien ici : seul l'allongement de T le corrige.

**Blocage machine learning, la dimension individuelle.** Random Forest et XGBoost sont entraînés sur 152 observations. Le sur-apprentissage est visible (XGBoost : train R²=0,999 contre test R²=0,915) et les valeurs SHAP sont dominées par `credit_L1`, ce qui indique que les arbres n'apprennent essentiellement que la persistance. Allonger la période de dix ans ne suffit pas : il faut davantage d'unités transversales.

**Défaut méthodologique identifié.** Le modèle Panel FE inclut `credit_L1` parmi les régresseurs. Un estimateur à effets fixes avec variable dépendante retardée est affecté du biais de Nickell : le coefficient de persistance est biaisé vers le bas, d'autant plus que T est court. Le passage à T=35 atténue ce biais sans l'éliminer. La réponse standard dans la littérature est le GMM sur panel dynamique ; l'estimateur effectivement retenu, et les raisons de ce choix, sont exposés en section 5.

**Manques du protocole actuel.** Aucun modèle naïf de référence, une seule découpe train/test, aucun test de significativité des écarts de performance.

---

## 2. Périmètre

### Inclus

- Extension temporelle du panel à 1990-2024
- Construction d'un panel africain étendu (UEMOA, CEMAC, pays à change flottant)
- Module de code partagé pour l'évaluation homogène des modèles
- Neuf modèles comparés sur un protocole unique
- Validation à origine glissante, tests de Diebold-Mariano, bootstrap par blocs
- Simulation de Monte-Carlo sur les propriétés des estimateurs
- Imputation documentée des variables lacunaires
- Ré-exécution des six notebooks et régénération du chapitre 4

### Exclu

- **Fréquence trimestrielle.** La BCEAO n'expose pas d'API publique stable et les séries FMI IFS trimestrielles sont trop lacunaires sur ces pays. Risque technique élevé pour un gain incertain.
- **Extension avant 1990.** Sur 1980-1989, la variable cible n'est disponible qu'à 88% et l'inflation à 66%. La Guinée-Bissau n'a ni les données ni l'appartenance à l'UEMOA. Le gain d'observations ne compense pas la fragilisation.
- **Génération de données synthétiques dans le panel d'estimation.** Voir section 7.
- **Désagrégation temporelle par méthode de Chow-Lin.** Techniquement publiée et acceptée, mais elle exige une série indicatrice trimestrielle réelle pour porter l'information. Sans indicateur accessible, elle se réduit à un lissage qui triple artificiellement le nombre de lignes et fausse les tests de significativité.
- **Variables NPL et spread bancaire.** Couverture insuffisante avant 2005.

---

## 3. Architecture des données

Deux panels, un seul fichier source. Le panel A est un sous-ensemble strict du panel B, obtenu par filtre.

| | Panel A, UEMOA | Panel B, Afrique étendu |
|---|---|---|
| Pays | 8 | 21 |
| Période | 1990-2024 | 1990-2024 |
| Observations attendues | 280 | ~700 |
| Usage | ARDL, Panel FE, interprétation | Entraînement ML, comparaison inter-zones |

**Composition du panel B :**

| Groupe | Pays (ISO3) |
|---|---|
| UEMOA | BEN, BFA, CIV, GNB, MLI, NER, SEN, TGO |
| CEMAC | CMR, CAF, TCD, COG, GNQ, GAB |
| Change flottant | GHA, NGA, GMB, GIN, SLE, LBR, CPV |

La Mauritanie est écartée : 17 années disponibles sur 35.

### Disponibilité vérifiée

Vérification effectuée sur l'API World Bank le 2026-07-29, 8 pays UEMOA :

| Variable | 1980-1989 | 1990-1999 | 2000-2024 |
|---|---|---|---|
| credit_prive_pib | 88% | 100% | 100% |
| masse_monetaire_m2_pib | 92% | 100% | 100% |
| pib_croissance | 100% | 100% | 100% |
| inflation_ipc | 66% | 96% | 100% |
| ouverture_commerciale | 100% | 100% | 100% |
| ide_pib | 98% | 100% | 100% |
| urbanisation | 100% | 100% | 100% |
| recettes_fiscales_pib | 1% | 2% | 52% |

Panel B, variable cible sur 1990-2024 : 35/35 années pour CPV, GHA, GIN, SLE ; 34 pour COG, GNQ, LBR, NGA ; 33 pour CAF, GMB ; 32 pour TCD ; 30 pour CMR, GAB.

### Variables nouvelles

Disponibilité vérifiée sur les 21 pays du panel B, 1990-2024 (735 cellules) :

| Variable | Code World Bank | Couverture | Retenue |
|---|---|---|---|
| Crédit au secteur privé, toutes sources | `FS.AST.PRVT.GD.ZS` | 96% | Oui |
| Formation brute de capital fixe / PIB | `NE.GDI.FTOT.ZS` | 84% | Oui |
| Consommation des ménages / PIB | `NE.CON.PRVT.ZS` | 83% | Oui |
| Épargne brute / PIB | `NY.GNS.ICTR.ZS` | 67% | Non, sous le seuil |
| Taux débiteur bancaire | `FR.INR.LEND` | 36% | Non, voir ci-dessous |
| Taux d'intérêt réel | `FR.INR.RINR` | 36% | Non, voir ci-dessous |
| Crédit intérieur, secteur financier | `FS.AST.DOMS.GD.ZS` | 2% | Non, série interrompue |

L'écart entre `FS.AST.PRVT.GD.ZS` (toutes sources) et la variable cible `FD.AST.PRVT.GD.ZS` (banques uniquement) mesure le crédit non bancaire. Cet écart est conservé comme variable dérivée.

Variables construites :

- `regime_change` : catégorielle à trois modalités (UEMOA, CEMAC, flottant)
- `post_deval_1994` : indicatrice valant 1 à partir de 1994 pour les pays de la zone franc
- `covid` : indicatrice 2020-2021
- `membre_uemoa` : indicatrice d'appartenance, valant 0 pour la Guinée-Bissau avant 1997

### Points de vigilance et traitement retenu

**Indicateurs de gouvernance WGI.** Ils n'existent qu'à partir de 1996, et sont biennaux jusqu'en 2002. Ils sont conservés comme bloc de variables optionnel, mobilisé uniquement dans les spécifications restreintes à 1996-2024. Ils ne sont jamais imputés sur 1990-1995 : une imputation portant sur six années de gouvernance ne serait pas défendable.

**Absence de variable de taux commune au panel B.** La vérification du 2026-07-29 invalide l'hypothèse initiale : le taux débiteur bancaire n'est disponible qu'à 36% sur les 21 pays, ce qui interdit son usage comme régresseur de cœur. Conséquence retenue : le taux directeur BCEAO reste dans la spécification du panel A, où il est complet à 100% ; le panel B ne comporte pas de variable de taux, et le canal monétaire y est capté par l'inflation et par la variable catégorielle `regime_change`. Cette limite est à énoncer explicitement dans le mémoire plutôt que masquée par une imputation sur 64% de valeurs manquantes.

**Guinée-Bissau avant 1997.** Le pays est conservé dans le panel sur toute la période, avec l'indicatrice `membre_uemoa` correctement renseignée, plutôt que tronqué.

### Implémentation

Nouveau script `collects/collect_phase3.py`. Les scripts `download_data.py` et `collect_phase2.py` sont conservés inchangés pour la traçabilité de la démarche.

Sorties :
- `data/panel_afrique_1990_2024.csv`, panel B complet
- `data/panel_uemoa_1990_2024.csv`, panel A, dérivé par filtre
- Fichiers bruts sous `data/raw/`, arborescence existante conservée

---

## 4. Code partagé

Neuf modèles évalués sur un même protocole ne peuvent pas être dispersés dans six notebooks : sans interface commune, rien ne garantit qu'ils soient évalués sur les mêmes découpes, et le tableau comparatif final perd sa validité.

Module `src/` :

| Fichier | Responsabilité | Dépend de |
|---|---|---|
| `src/data.py` | Chargement des deux panels, construction des retards, découpes temporelles | pandas |
| `src/validation.py` | Origine glissante, métriques, Diebold-Mariano, bootstrap par blocs | numpy, scipy |
| `src/models.py` | Enveloppes `fit`/`predict` uniformes pour les neuf modèles | statsmodels, linearmodels, scikit-learn, xgboost, lightgbm |
| `src/simulation.py` | Générateurs Monte-Carlo pour l'étude des propriétés d'estimateurs | numpy |

`src/models.py` expose une interface unique. Chaque modèle est une classe avec `fit(X, y)` et `predict(X)`, quelle que soit la bibliothèque sous-jacente. `src/validation.py` ne connaît que cette interface et ignore la nature des modèles.

Les notebooks appellent ces fonctions et ne contiennent que de l'exploration, de la mise en forme et du commentaire.

---

## 5. Modèles comparés

| # | Modèle | Panel | Rôle |
|---|---|---|---|
| 1 | Marche aléatoire | A | Référence de base. Tout modèle qui ne la bat pas est disqualifié. |
| 2 | ARIMA | A (Bénin) | Référence série temporelle univariée |
| 3 | ARDL | A (Bénin) | T=35, test aux bornes, indicatrice 1994 |
| 4 | Panel à effets fixes | A | Modèle existant, période prolongée |
| 5 | Anderson-Hsiao IV sur-identifié | A et B | Correction du biais de Nickell |
| 6 | Elastic Net | B | Référence linéaire régularisée |
| 7 | Random Forest | B | Ré-entraîné sur échantillon élargi |
| 8 | XGBoost | B | Ré-entraîné sur échantillon élargi |
| 9 | LightGBM | B | Troisième famille d'arbres |

**Substitution du modèle 5, décidée après vérification technique.** Le GMM en système prévu initialement reposait sur la bibliothèque `pydynpd`. Sa version 0.2.2, la plus récente publiée, est incompatible avec NumPy 2.x en deux endroits distincts : `np.in1d` a été supprimé de NumPy 2.0, et la conversion `float()` d'un tableau non scalaire lève désormais une exception dans le calcul du test de Hansen. Aucune version corrigée n'existe. Rétrograder NumPy casserait Pandas 3.0.

L'estimateur retenu à la place est celui d'**Anderson-Hsiao** (1981) : équation en différences premières, la variable dépendante retardée étant instrumentée par ses niveaux décalés de deux et trois périodes. Il corrige le biais de Nickell par la même logique que le GMM en différences, dont il est le prédécesseur direct, il est citable dans la littérature, et sa sur-identification autorise un test de Sargan sur la validité des instruments. Il s'implémente en une vingtaine de lignes avec `linearmodels.IV2SLS`, déjà installé.

Validation effectuée sur un processus simulé de paramètre connu (ρ=0,6) : sur 200 réplications, l'estimateur restitue ρ=0,620 en moyenne, avec un écart-type de 0,147. Le contrôle porte sur la moyenne et non sur un tirage isolé, dont l'imprécision rendrait la vérification illusoire. Le test `test_anderson_hsiao_restitue_le_rho_en_moyenne` fige ce résultat.

L'inclusion du modèle 1 est une exigence, non un complément. Les valeurs SHAP actuelles montrent que `credit_L1` domine largement toutes les autres variables, ce qui rend plausible qu'une marche aléatoire égale ou dépasse les quatre modèles existants. Tant que ce test n'est pas effectué, aucune comparaison de performance n'est concluante. Ce résultat doit être publié quel qu'il soit.

`random_state=42` pour tous les modèles stochastiques, conformément aux règles du projet.

---

## 6. Protocole de validation

**Origine glissante à fenêtre extensible.** Origine initiale en 2010, horizon de prévision d'un an, quinze origines successives jusqu'en 2024. Chaque modèle produit quinze erreurs de prévision au lieu d'une découpe unique. Le choc COVID devient une origine parmi quinze au lieu de constituer l'intégralité de l'échantillon de test.

**Métriques.** RMSE, MAE, R², MAPE, auxquelles s'ajoute la MASE. Cette dernière est sans dimension et rapportée à la prévision naïve, ce qui la rend directement interprétable dans une comparaison à référence.

**Tests de significativité.** Diebold-Mariano de chaque modèle contre la marche aléatoire, puis entre les deux meilleurs modèles.

**Tests de spécification panel.** Test CD de Pesaran pour la dépendance transversale, indispensable sur 21 pays, faute de quoi les erreurs-types du panel sont invalides. Tests de racine unitaire en panel (Im-Pesaran-Shin, CIPS). Test de Chow sur la rupture de 1994.

**Bootstrap par blocs.** Ré-échantillonnage par blocs temporels pour produire des intervalles de confiance sur les métriques de performance et sur les coefficients ARDL. L'objectif n'est pas d'agrandir l'échantillon mais d'en mesurer la fragilité : un écart de RMSE dont les intervalles se recouvrent doit être présenté comme non significatif.

**Analyse par régime de change.** Performances et valeurs SHAP décomposées entre UEMOA, CEMAC et pays à change flottant. C'est l'apport analytique neuf du travail.

---

## 7. Position sur les données générées

La ligne de partage retenue est la suivante : **les données générées servent à tester une méthode, jamais à produire un résultat.**

### Ce qui est exclu

L'introduction d'observations synthétiques dans le panel d'estimation est écartée pour trois raisons.

Des données générées à partir des données existantes n'apportent aucune information supplémentaire. Un générateur, quelle que soit sa sophistication, apprend la structure de l'échantillon d'origine et la restitue. Un modèle entraîné sur cette production apprend le générateur, non le phénomène. Les métriques s'améliorent sans que la connaissance progresse.

L'évaluation perd son sens. Les métriques de prévision mesurent la capacité à anticiper des valeurs réelles. Une observation synthétique placée dans l'échantillon de test ne mesure plus rien.

Enfin, les données réelles sont disponibles et gratuites, comme la section 3 le documente. Recourir au synthétique lorsque le réel est accessible serait difficile à justifier devant un jury, et le passage de 200 à 700 observations sur une zone réputée pauvre en données appelle nécessairement la question de leur provenance.

### Ce qui est retenu

**Bootstrap par blocs**, intervalles de confiance sur les métriques et les coefficients. Détaillé en section 6.

**Simulation de Monte-Carlo**, des données sont effectivement générées, selon des processus dont les vrais paramètres sont connus, afin de vérifier que les estimateurs les retrouvent. L'objectif est de démontrer empiriquement le biais de Nickell : quantifier la sous-estimation de la persistance par l'estimateur à effets fixes à T=25 puis à T=35, et montrer que le GMM en système la corrige. Ces données simulées ne rejoignent à aucun moment le panel d'estimation.

**Imputation des variables lacunaires**, les variables `recettes_fiscales_pib` (51,5% de couverture) et `atm_100k` (43%) sont imputées par une méthode documentée, accompagnée d'un test de robustesse comparant les résultats avec et sans imputation. L'imputation porte exclusivement sur des variables explicatives. La variable cible n'est jamais imputée.

---

## 8. Conséquences sur le mémoire

**Titre.** La période devient 1990-2024. Formulation retenue : « Évaluation comparative de modèles économétriques et de machine learning pour la prévision du crédit bancaire dans la zone UEMOA : application au cas du Bénin (1990-2024) ». Le panel africain étendu est présenté comme extension comparative et exercice de robustesse, non comme changement d'objet.

**Notebooks.** Les six notebooks sont ré-exécutés intégralement.

| Notebook | Évolution |
|---|---|
| `01_exploration.ipynb` | Étendu aux deux panels |
| `02_tests_statistiques.ipynb` | Ajout des tests IPS, CIPS, CD de Pesaran, Chow 1994 |
| `03_modeles_econometriques.ipynb` | ARDL à T=35, Panel FE, ajout Anderson-Hsiao IV, ARIMA, marche aléatoire |
| `04_ml_models.ipynb` | Ajout LightGBM et Elastic Net, entraînement sur panel B |
| `05_comparaison_finale.ipynb` | Origine glissante, Diebold-Mariano, bootstrap, tableau à neuf modèles |
| `06_dashboard.ipynb` | Figures régénérées, ajout de la décomposition par régime de change |
| `07_simulation_monte_carlo.ipynb` | Nouveau, propriétés des estimateurs |

**Chapitre 4.** Réécrit via `generer_chapitre4.js`. Tous les chiffres de la version actuelle deviennent caducs.

**Coût.** Plusieurs sessions de travail. Ce n'est pas un ajout marginal mais une reprise de la partie empirique.

---

## 9. Risques

| Risque | Traitement |
|---|---|
| ~~`pydynpd` (GMM système) indisponible~~, **risque réalisé le 2026-07-29** | Incompatibilité NumPy 2.x confirmée, sans version corrigée. Repli acté sur Anderson-Hsiao IV, testé et fonctionnel. Voir section 5. |
| Le biais de Nickell s'avère négligeable à T=35 | Résultat à publier. Le biais est d'ordre 1/T : à T=35 il peut être faible. La simulation de Monte-Carlo le quantifie ; si l'écart entre effets fixes et Anderson-Hsiao n'est pas significatif, la conclusion est que l'estimateur à effets fixes est acceptable sur cette période, ce qui valide rétrospectivement le modèle existant. |
| Instabilité de l'API World Bank sur les requêtes multi-pays | Collecte indicateur par indicateur avec reprise sur échec et mise en cache locale des réponses brutes. Comportement déjà observé lors des vérifications. |
| Le panel B introduit une hétérogénéité qui dégrade les performances ML sur l'UEMOA | Résultat en soi, à publier. Repli possible : entraînement sur B avec pondération, ou restriction aux pays de la zone franc (14 pays au lieu de 21). |
| La marche aléatoire bat les modèles élaborés | Résultat à publier tel quel. C'est un résultat de recherche valide et fréquent en prévision macroéconomique, pas un échec du travail. |
| Rupture structurelle de 1994 mal captée | Test de Chow et indicatrice dédiée. En cas de rupture forte non absorbée, estimation en sous-périodes. |

---

## 10. Critères de succès

- Panel A construit, 280 observations, complétude supérieure à 95% sur les variables du cœur de spécification
- Panel B construit, environ 700 observations
- Les neuf modèles s'exécutent via l'interface commune de `src/models.py`
- Chaque modèle dispose de quinze erreurs de prévision issues du protocole à origine glissante
- Le tableau comparatif final présente, pour chaque modèle, les métriques accompagnées de leur intervalle de confiance bootstrap et du résultat du test de Diebold-Mariano contre la marche aléatoire
- La simulation de Monte-Carlo produit une estimation chiffrée du biais de Nickell à T=25 et T=35
- Les six notebooks existants s'exécutent de bout en bout sans erreur
