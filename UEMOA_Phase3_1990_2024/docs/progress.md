# Journal de progression

Suivi quotidien du projet : ce qui a ete fait, ce qui reste, les difficultes
rencontrees.

---

## 2026-08-19 : audit et correction des resultats

**Fait**

- Audit complet du dossier : recalcul de toutes les metriques publiees depuis
  les fichiers de previsions, verification des tests statistiques, relecture
  du code d'estimation.
- Les metriques du chapitre 4 se reproduisent a la troisieme decimale. Le
  resultat central resiste a quatre variantes de protocole.
- Correction du classement du Cap-Vert, qui portait a lui seul la conclusion
  sur le regime de change. Reclasse en ancrage fixe, groupe distinct.
- Separation des tests de Diebold-Mariano par perimetre, avec garde-fou dans
  `src/validation.py` pour empecher que l'erreur se reproduise.
- Ajout d'une variante du test agregeant le differentiel de perte par annee,
  qui tient compte de la dependance transversale.
- Ajout d'un protocole ex ante en robustesse.
- Deplacement des quatre familles de tests statistiques du carnet 02 vers
  `src/tests_stats.py`, avec correction du test CD et des moments du test IPS.
- Correction de la prevision de l'ARDL et de l'echelle de la MASE.
- Estimation d'un modele par regime pour la decomposition SHAP.
- Carnet 08, qui rend reproductible la projection 2025-2026.
- 134 tests, contre 102.

**Difficultes**

- La simulation des moments du test IPS produisait d'abord des ecarts-types de
  l'ordre de 76 sur les series les plus courtes. En cause, le nombre de retards
  par defaut de statsmodels, proportionnel a douze fois la racine quatrieme de
  la longueur, qui ne laisse pas assez de degres de liberte sur trente points.
  Plafonne par la regle de Schwert.
- La valeur de validation de l'estimateur d'Anderson-Hsiao documentee en phase
  3 ne se reproduit par aucun chemin de code. Remplacee par une moyenne sur
  200 replications, figee par un test.
- Corriger le bug de l'ARDL degrade son RMSE sur le Benin, de 1,148 a 1,563 :
  appliquer les coefficients contemporains a leurs vraies valeurs nuit a la
  prevision, ces coefficients etant tous non significatifs. Le resultat est
  contre-intuitif mais coherent avec le reste du chapitre.

**Reste**

- Reprendre le chapitre 4 : retirer la section VII, le tableau 4.13 et le
  commentaire du tableau 4.9, remplacer les p-valeurs du tableau 4.11.
- Recouper les series de taux directeurs BCEAO et BEAC saisies a la main.
- Renommer la branche `dev` en `main` et poser les etiquettes de version.

---

## 2026-07-31 : mise en conformite avec le canevas

**Fait**

- Audit du dossier contre la section 1 du canevas. Huit elements obligatoires
  manquaient : `pyproject.toml`, `src/config.py`, `src/run_pipeline.py`,
  `CHANGELOG.md`, `docs/progress.md`, `.gitignore`, `models/`,
  `data/processed/`.
- Creation de `src/config.py` et refactorisation des quatre modules pour qu'ils
  en tirent leurs constantes. Plus aucune valeur structurante n'est ecrite en
  dur ailleurs.
- Creation de `src/run_pipeline.py` : quatre etapes isolees, mode dry-run.
- Suppression du seul appel a `print()` en production, dans `validation.py`,
  remplace par `logger.exception` qui conserve la pile d'appels.
- Ajout de 13 tests d'integration des sources de donnees, tous a appels reseau
  simules, et de 15 tests de fumee du pipeline.
- Trois tests verifient desormais automatiquement le respect des regles du
  canevas : graine unique, absence de `print()`, absence de chemin absolu.
- Sauvegarde des neuf modeles entraines au format joblib avec horodatage, et
  des hyperparametres au format JSON.
- Mise en place de `data/processed/` avec journal des transformations.

**Difficultes**

- La serialisation JSON des hyperparametres echouait sur le pipeline Elastic
  Net : `get_params` expose une liste contenant un `StandardScaler`, qu'un
  simple controle de type laissait passer. Remplace par un test effectif de
  serialisabilite.
- La refactorisation vers `config.py` a d'abord echoue sur `data.py` : la
  normalisation typographique conduite precedemment avait modifie l'en-tete du
  fichier, le remplacement ne correspondait plus.

**Reste**

- Traduire les docstrings en anglais, si cette regle du canevas est retenue :
  le code du projet est actuellement integralement en francais.
- Renommer la branche `dev` en `main` et poser les etiquettes de version.
- Recouper les series de taux directeurs BCEAO anterieures a 2000 et la serie
  BEAC avec les rapports officiels.

---

## 2026-07-29 : phase 3, extension et revision du protocole

**Fait**

- Extension de la periode a 1990-2024 et construction du panel africain etendu
  de 21 pays. Panel UEMOA porte a 280 observations, panel etendu a 735.
- Module partage `src/` avec interface unique `fit`/`predict` pour les neuf
  modeles, condition pour que la comparaison ait un sens.
- Protocole a quinze origines glissantes, tests de Diebold-Mariano, intervalles
  de confiance par bootstrap.
- Simulation de Monte-Carlo quantifiant le biais de Nickell.
- Sept carnets executes, chapitre 4 du memoire regenere.

**Difficultes**

- `pydynpd` 0.2.2, seule implementation Python du GMM en systeme, est
  incompatible avec NumPy 2.x en deux endroits distincts et n'a pas de version
  corrigee. Remplace par l'estimateur d'Anderson-Hsiao, valide sur processus
  simule.
- L'endpoint `source=3` de la Banque mondiale, qui sert les indicateurs de
  gouvernance, n'a pas repondu, y compris en requete pays unique. Repli sur la
  collecte anterieure, qui ne couvre que l'UEMOA sur 2000-2024.
- Le taux debiteur bancaire n'est disponible qu'a 36 % sur les 21 pays. Ecarte
  du coeur de specification.

**Resultat principal**

Aucun des huit modeles ne surpasse significativement une prevision naive :
cinq lui sont indistinguables, trois lui sont inferieurs. L'analyse des valeurs
de Shapley etablit que pres de 69 % de l'information predictive reside dans la
valeur retardee du credit.

---

## 2026-06-18 : phases J3 a J7

**Fait**

- Tests statistiques preliminaires, modeles ARDL et panel a effets fixes,
  modeles Random Forest et XGBoost, analyse des valeurs de Shapley,
  comparaison finale et tableau de bord.

**Difficultes**

- Sous statsmodels 0.14, `ARDLResults.exog` n'est pas aligne avec `params`, ce
  qui fait echouer `.forecast()`. Prevision reconstruite manuellement depuis
  `params.index`.
- `linearmodels` ne fournit dans `fitted_values` que la composante
  intra-individuelle. Prevision recomposee en `X @ beta + effet individuel`.

---

## 2026-06-17 : phases J1 et J2

**Fait**

- Mise en place de l'environnement, collecte des indicateurs de la Banque
  mondiale, du FMI et des indicateurs de gouvernance, consolidation du panel
  UEMOA 2000-2024.

**Difficultes**

- Les codes des indicateurs de gouvernance ont change : le prefixe `GOV_WGI_`
  et le parametre `source=3` sont desormais requis. Les anciens codes sont
  archives.
- L'API de la Banque mondiale depasse regulierement le delai d'attente sur les
  requetes multi-pays. Reprise sur echec integree au collecteur.
