# Note de développement, Phase 3

**Objet :** documentation technique de l'extension du jeu de données et de la révision du protocole d'analyse.
**Spécification de référence :** `01_specification.md`

---

## 1. Principe d'organisation du code

Neuf modèles doivent être comparés entre eux. La condition pour que cette comparaison ait un sens est qu'ils soient tous évalués sur exactement les mêmes découpes, avec les mêmes métriques. Si chaque modèle est estimé dans une cellule de notebook avec sa propre découpe, le tableau final ne compare rien.

D'où le choix retenu : **toute la logique d'estimation et d'évaluation vit dans un module `src/`, et les notebooks n'appellent que ce module.**

| Fichier | Responsabilité | Ne connaît pas |
|---|---|---|
| `src/data.py` | Chargement des panels, listes de pays, construction des retards, découpes temporelles | les modèles, les métriques |
| `src/validation.py` | Métriques, origine glissante, Diebold-Mariano, bootstrap par blocs | la nature des modèles |
| `src/models.py` | Les neuf modèles derrière une interface unique | le protocole d'évaluation |
| `src/simulation.py` | Générateur de panel dynamique, expérience de Monte-Carlo | les données réelles |

Cette séparation a une conséquence pratique : ajouter un dixième modèle ne demande de modifier ni le protocole, ni les notebooks de comparaison.

## 2. L'interface commune des modèles

`src/models.py` définit une classe abstraite `ModeleBase` :

```python
class ModeleBase(ABC):
    name: str

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "ModeleBase": ...

    @abstractmethod
    def predict(self, test: pd.DataFrame) -> np.ndarray: ...
```

Chaque modèle reçoit le panel complet et sait en extraire ce dont il a besoin. C'est ce qui permet de traiter un ARDL et un XGBoost de la même manière depuis `src/validation.py`.

**Cas des modèles univariés.** ARIMA et ARDL sont estimés sur le Bénin seul. Leur méthode `predict` renvoie `NaN` pour les lignes concernant un autre pays ; les métriques écartent ces positions. Cela évite de créer une seconde interface pour deux modèles.

**Hiérarchie retenue :**

```
ModeleBase
+-- MarcheAleatoire
+-- ModeleFeatures          (matrice de variables explicatives)
|   +-- ElasticNetModel
|   +-- RandomForestModel
|   +-- XGBoostModel
|   +-- LightGBMModel
+-- ModeleUnPays            (estimation sur un seul pays)
|   +-- ArimaModel
|   +-- ArdlModel
+-- PanelFEModel
+-- AndersonHsiaoModel
```

Les quatre modèles à base de variables explicatives partagent la même préparation de matrice : elle est écrite une seule fois dans `ModeleFeatures`, les sous-classes ne fournissent que leur estimateur.

## 3. Le protocole d'évaluation

**Origine glissante à fenêtre extensible.** Origine initiale en 2010, horizon d'un an, quinze origines successives jusqu'en 2024. À chaque origine, le modèle est ré-estimé sur toutes les données antérieures et prédit l'année suivante.

```python
for fin_train, annee_test in origines_glissantes(2010, 2024):
    train = df[df["annee"] <= fin_train]
    test  = df[df["annee"] == annee_test]
```

Le début de l'échantillon d'apprentissage reste fixe, seule sa fin avance. Chaque année prédite est strictement postérieure à l'échantillon d'apprentissage, ce qui exclut toute fuite d'information.

La phase 2 utilisait une découpe unique 2020-2024, entièrement située dans le choc COVID. Le protocole à quinze origines en fait une origine parmi quinze.

**Métriques.** RMSE, MAE, R², MAPE, et MASE. Cette dernière rapporte l'erreur à celle d'une prévision naïve calculée sur l'échantillon d'apprentissage (Hyndman et Koehler, 2006) ; elle est sans dimension.

**Test de Diebold-Mariano.** Comparaison de la précision prédictive de deux modèles, avec correction de Harvey, Leybourne et Newbold (1997) pour petits échantillons. Le test porte sur les observations communes aux deux modèles comparés, ce qui permet de confronter ARIMA à la marche aléatoire sur les mêmes quinze points.

**Bootstrap par blocs mobiles.** Ré-échantillonnage par blocs contigus pour produire des intervalles de confiance sur les métriques. Le choix des blocs, plutôt qu'un tirage indépendant, préserve l'autocorrélation des séries : un bootstrap i.i.d. la détruirait et produirait des intervalles trop étroits.

## 4. Décisions techniques et leurs justifications

### 4.1 Substitution du GMM en système

L'estimateur initialement prévu pour corriger le biais de Nickell était le GMM en système de Blundell et Bond. Sa seule implémentation Python, la bibliothèque `pydynpd`, est en version 0.2.2, la dernière publiée, incompatible avec NumPy 2.x en deux endroits distincts :

- `np.in1d`, utilisé dans `panel_data.py`, a été supprimé de NumPy 2.0 ;
- la conversion `float()` d'un tableau non scalaire, dans le calcul du test de Hansen, lève désormais une exception.

Aucune version corrigée n'existe. Rétrograder NumPy casserait Pandas 3.0.

**Solution retenue :** l'estimateur d'**Anderson et Hsiao (1981)**. L'équation est estimée en différences premières, ce qui élimine l'effet individuel ; la variable dépendante retardée, corrélée au terme d'erreur différencié, est instrumentée par ses niveaux décalés de deux et trois périodes. La sur-identification qui en résulte autorise un test de Sargan.

C'est le prédécesseur direct du GMM en différences et il corrige le biais par la même logique. Implémentation en une vingtaine de lignes avec `linearmodels.IV2SLS`.

**Validation :** sur un processus simulé de paramètre connu (ρ = 0,600), l'estimateur restitue ρ = 0,620 en moyenne sur 200 réplications, avec un écart-type de 0,147. Une réplication isolée ne prouverait rien : c'est la moyenne qui est contrôlée, par le test `test_anderson_hsiao_restitue_le_rho_en_moyenne`.

### 4.2 Reconstruction manuelle de la prévision ARDL

Sous statsmodels 0.14, l'attribut `exog` de `ARDLResults` n'est pas aligné avec `params` sur ce type de spécification, ce qui fait échouer `.forecast()`. La prévision est donc recalculée à la main depuis `params.index`, en distinguant la constante, la variable dépendante retardée et les variables exogènes contemporaines ou retardées.

### 4.3 Recomposition de la prévision du panel à effets fixes

`linearmodels` ne fournit dans `fitted_values` que la composante intra-individuelle. Utilisée telle quelle, la prévision serait centrée autour de zéro au lieu d'être au niveau de la variable. La prévision recompose donc `X @ beta + effet_individuel`, l'effet individuel étant estimé comme la moyenne du résidu brut par pays.

Un test dédié vérifie ce point : `test_panel_fe_predit_au_bon_niveau_pas_en_ecart_a_la_moyenne`.

### 4.4 Absence de variable de taux sur le panel étendu

Le plan initial prévoyait le taux débiteur bancaire comme variable de taux commune aux 21 pays. Vérification faite sur l'API Banque mondiale : `FR.INR.LEND` n'est disponible qu'à 36 % sur le panel étendu, et `FR.INR.RINR` également.

Ces deux variables sont donc écartées du cœur de spécification. Le taux directeur de zone est conservé pour les 14 pays de la zone franc (BCEAO et BEAC) ; sur le panel étendu, le canal monétaire est capté par l'inflation et par la variable catégorielle de régime de change.

Cette limite est énoncée explicitement plutôt que masquée par une imputation portant sur deux tiers des valeurs.

### 4.5 Collecte des indicateurs de gouvernance

L'endpoint `source=3` de l'API Banque mondiale, qui sert les indicateurs WGI, n'a pas répondu lors de la collecte, délai dépassé sur tous les points d'entrée testés, y compris en requête pays unique et avec les codes alternatifs.

Le script effectue un sondage rapide avant d'enchaîner les requêtes, et bascule sur un repli documenté : réutilisation de la collecte antérieure, qui couvre les 8 pays UEMOA sur 2000-2024. Les 13 pays comparateurs restent sans indicateurs de gouvernance.

Supprimer `data/raw/phase3/wgi_panel_africain.csv` force une nouvelle tentative de collecte.

### 4.6 Cache de collecte

Les API Banque mondiale et FMI sont lentes et sujettes aux délais d'attente : la collecte complète dure une quinzaine de minutes et échoue régulièrement sur certains indicateurs. Chaque source écrit sa réponse brute dans `data/raw/phase3/` et la relit si le fichier existe. Reprendre une collecte interrompue ne retélécharge donc pas ce qui est déjà sur disque.

Une fonction `_get_json` centralise la reprise sur échec : quatre tentatives avec délai croissant.

## 5. Traitement des valeurs manquantes

Cinq variables explicatives font l'objet d'une interpolation linéaire intra-pays : `recettes_fiscales_pib`, `fbcf_pib`, `conso_menages_pib`, `ouverture_commerciale`, `inflation_ipc`.

Trois règles :

1. **Pas d'extrapolation aux bornes.** Le paramètre `limit_area="inside"` limite l'interpolation aux trous internes ; les valeurs manquantes en début ou fin de série le restent.
2. **Traçabilité.** Chaque variable imputée est doublée d'un indicateur `<nom>_impute` valant 1 là où une valeur a effectivement été comblée. L'analyse peut être refaite sans ces valeurs.
3. **La variable cible n'est jamais imputée.** Une assertion dans le code l'interdit explicitement.

Les indicateurs de gouvernance ne sont pas imputés non plus : ils n'existent pas avant 1996, et une imputation portant sur plusieurs années de gouvernance ne serait pas défendable.

## 6. Variables construites

| Variable | Construction |
|---|---|
| `regime_change` | Catégorielle : UEMOA, CEMAC, flottant |
| `zone_franc` | 1 pour UEMOA et CEMAC |
| `membre_uemoa` | 1 à partir de l'année d'adhésion ; la Guinée-Bissau entre en 1997 |
| `post_deval_1994` | 1 à partir de 1994, pour la zone franc uniquement |
| `covid` | 1 en 2020 et 2021 |
| `taux_directeur` | Taux BCEAO pour l'UEMOA, taux BEAC pour la CEMAC, manquant pour les flottants |
| `credit_non_bancaire_pib` | Écart entre crédit privé toutes sources et crédit strictement bancaire |

La Guinée-Bissau est conservée dans le panel sur toute la période, avec l'indicatrice d'appartenance correctement renseignée, plutôt que tronquée avant 1997.

## 7. Simulation de Monte-Carlo

`src/simulation.py` génère des panels suivant :

```
y_it = ρ * y_i,t-1 + β * x_it + a_i + e_it
```

Les cinquante premières périodes sont simulées puis jetées, afin que la série conservée provienne de la distribution stationnaire plutôt que des conditions initiales.

Deux estimateurs sont ensuite appliqués à chaque panel simulé : effets fixes intra-individuels, et variables instrumentales sur l'équation en différences. Le biais rapporté est la moyenne des écarts au ρ vrai sur 500 réplications.

**Ces données ne rejoignent à aucun moment le panel d'estimation.** Elles servent uniquement à vérifier qu'un estimateur retrouve des paramètres connus par construction. La distinction est celle-ci : on génère des données pour tester une méthode, jamais pour produire un résultat.

## 8. Tests

74 tests couvrent le module partagé et les panels produits.

| Fichier | Nombre | Objet |
|---|---|---|
| `test_data.py` | 5 | Composition des panels, retards intra-pays, découpes |
| `test_validation.py` | 23 | Métriques, origines, Diebold-Mariano, bootstrap |
| `test_models.py` | 29 | Les neuf modèles, reproductibilité, gestion des erreurs |
| `test_simulation.py` | 7 | Générateur, direction et décroissance du biais |
| `test_panels_reels.py` | 10 | Vérifications sur les fichiers effectivement produits |

Quelques tests méritent d'être signalés parce qu'ils vérifient des propriétés substantielles et non de la plomberie :

- `test_add_lags_decale_a_l_interieur_de_chaque_pays`, le retard ne doit pas traverser la frontière entre deux pays.
- `test_mase_vaut_un_quand_le_modele_egale_la_naive`, vérifie la définition de la métrique sur un cas construit.
- `test_le_biais_des_effets_fixes_est_negatif_et_decroit_avec_T`, vérifie que la simulation reproduit bien la propriété théorique du biais de Nickell.
- `test_la_cible_n_est_jamais_imputee`, garde-fou sur le panel produit.
- `test_la_guinee_bissau_entre_dans_l_uemoa_en_1997`, vérifie l'indicatrice d'appartenance sur les années charnières.

## 9. Ordre d'exécution

```bash
python collects/collect_phase3.py    # produit les deux panels
pytest                                # 74 tests
# puis les notebooks 01 à 07 dans l'ordre
```

Les notebooks 03 et 04 écrivent les fichiers de prévisions, que le notebook 05 relit pour construire les tableaux comparatifs, et le notebook 06 pour produire les figures du mémoire. L'ordre n'est donc pas indifférent.

## 10. Conventions

- Python 3.13.5, versions figées dans `requirements.txt`
- `random_state=42` sur tout modèle stochastique
- Nommage en français dans le code métier, conformément au reste du projet
- Les scripts `download_data.py` et `collect_phase2.py` des phases antérieures ne sont pas modifiés : ils documentent l'historique de la collecte
