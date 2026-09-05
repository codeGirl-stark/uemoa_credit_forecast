"""Constantes de configuration du projet.

Ce module centralise toutes les valeurs constantes utilisees ailleurs dans le
code : chemins, composition des panels, bornes temporelles, parametres des
modeles et seuils du protocole d'evaluation. Aucune valeur numerique ou
textuelle structurante ne doit etre ecrite en dur dans les autres modules.

Les chemins sont derives de RACINE_PROJET par pathlib, ce qui rend le projet
deplacable sans modification du code.
"""

from pathlib import Path
from typing import Final

# Chemins

RACINE_PROJET: Final[Path] = Path(__file__).resolve().parent.parent
DOSSIER_DATA: Final[Path] = RACINE_PROJET / "data"
DOSSIER_RAW: Final[Path] = DOSSIER_DATA / "raw"
DOSSIER_PROCESSED: Final[Path] = DOSSIER_DATA / "processed"
DOSSIER_FIGURES: Final[Path] = RACINE_PROJET / "figures"
DOSSIER_FIGURES_MEMOIRE: Final[Path] = DOSSIER_FIGURES / "memoire"
DOSSIER_MODELES: Final[Path] = RACINE_PROJET / "models"
DOSSIER_DOCS: Final[Path] = RACINE_PROJET / "docs"

FICHIER_PANEL_UEMOA: Final[str] = "panel_uemoa_1990_2024.csv"
FICHIER_PANEL_ETENDU: Final[str] = "panel_afrique_1990_2024.csv"
FICHIER_LOG_TRANSFORMATIONS: Final[str] = "transformations_log.txt"

# Composition des panels

UEMOA: Final[list[str]] = ["BEN", "BFA", "CIV", "GNB", "MLI", "NER", "SEN", "TGO"]
CEMAC: Final[list[str]] = ["CMR", "CAF", "TCD", "COG", "GNQ", "GAB"]

# Le Cap-Vert n'est pas un pays a change flottant : l'escudo est ancre au
# franc portugais depuis 1998 puis a l'euro, a parite fixe, dans le cadre d'un
# accord de cooperation de change avec le Portugal. Le classer avec les
# flottants faussait le groupe temoin. Il forme donc son propre groupe.
ANCRAGE_FIXE: Final[list[str]] = ["CPV"]
FLOTTANT: Final[list[str]] = ["GHA", "NGA", "GMB", "GIN", "SLE", "LBR"]

PANEL_ETENDU: Final[list[str]] = UEMOA + CEMAC + ANCRAGE_FIXE + FLOTTANT
ZONE_FRANC: Final[list[str]] = UEMOA + CEMAC

REGIMES: Final[dict[str, str]] = (
    {iso3: "UEMOA" for iso3 in UEMOA}
    | {iso3: "CEMAC" for iso3 in CEMAC}
    | {iso3: "ancrage fixe" for iso3 in ANCRAGE_FIXE}
    | {iso3: "flottant" for iso3 in FLOTTANT}
)

# Codage numerique du regime, utilise comme variable explicative.
CODE_REGIME: Final[dict[str, int]] = {
    "UEMOA": 0,
    "CEMAC": 1,
    "flottant": 2,
    "ancrage fixe": 3,
}

# Reserves a porter en note dans le memoire : deux pays du groupe flottant ont
# un regime de fait plus contraint que ne le suggere leur classement officiel.
RESERVES_REGIME: Final[dict[str, str]] = {
    "NGA": "regime de fait administre sur une large partie de la periode, "
    "avec taux officiel maintenu et marches paralleles",
    "LBR": "economie fortement dollarisee, le dollar americain circule "
    "parallelement au dollar liberien",
}

# La Guinee-Bissau rejoint l'UEMOA en 1997.
ENTREE_UEMOA: Final[dict[str, int]] = {iso3: 1990 for iso3 in UEMOA} | {"GNB": 1997}

# Bornes temporelles

ANNEE_DEBUT: Final[int] = 1990
ANNEE_FIN: Final[int] = 2024
ANNEE_DEVALUATION_FCFA: Final[int] = 1994
ANNEES_COVID: Final[tuple[int, int]] = (2020, 2021)
WGI_PREMIERE_ANNEE: Final[int] = 1996

# Variables

CIBLE: Final[str] = "credit_prive_pib"

FEATURES_DEFAUT: Final[list[str]] = [
    "credit_prive_pib_L1",
    "pib_croissance",
    "inflation_ipc",
    "masse_monetaire_m2_pib",
    "ouverture_commerciale",
    "ide_pib",
    "urbanisation",
    "fbcf_pib",
    "conso_menages_pib",
    "regime_code",
    "annee",
]

EXOG_PANEL_DEFAUT: Final[list[str]] = [
    "pib_croissance",
    "inflation_ipc",
    "masse_monetaire_m2_pib",
    "ouverture_commerciale",
    "ide_pib",
    "fbcf_pib",
]

EXOG_ARDL_DEFAUT: Final[list[str]] = [
    "masse_monetaire_m2_pib",
    "bceao_taux_directeur",
    "ouverture_commerciale",
    "pib_croissance",
    "inflation_ipc",
]

# Variables explicatives imputables. La cible n'y figure jamais, et les
# indicateurs de gouvernance non plus : ils n'existent pas avant 1996.
VARIABLES_IMPUTABLES: Final[list[str]] = [
    "recettes_fiscales_pib",
    "fbcf_pib",
    "conso_menages_pib",
    "ouverture_commerciale",
    "inflation_ipc",
]

# Reproductibilite

# Graine unique du projet. Ne jamais redefinir localement.
RANDOM_STATE: Final[int] = 42

# Protocole d'evaluation

ORIGINE_INITIALE: Final[int] = 2010
ORIGINE_FINALE: Final[int] = 2024
HORIZON_PREVISION: Final[int] = 1
PAYS_CIBLE_DEFAUT: Final[str] = "BEN"

BOOTSTRAP_N_REECHANTILLONS: Final[int] = 1000
BOOTSTRAP_TAILLE_BLOC: Final[int] = 8
BOOTSTRAP_ALPHA: Final[float] = 0.05

SEUIL_SIGNIFICATIVITE: Final[float] = 0.05

# Tests statistiques

# Les moments de la statistique t moyenne du test d'Im, Pesaran et Shin
# dependent de la longueur de serie et de l'ordre de retard retenu. Ils sont
# obtenus par simulation sous l'hypothese nulle plutot que lus dans une table
# tabulee pour un cas particulier.
IPS_N_SIMULATIONS: Final[int] = 2000
MIN_OBS_RACINE_UNITAIRE: Final[int] = 12
MIN_OBS_CHOW_PAR_SOUS_PERIODE: Final[int] = 4

# Effectifs minimaux exiges avant estimation.
MIN_OBS_FEATURES: Final[int] = 10
MIN_OBS_ARDL: Final[int] = 12
MIN_OBS_PANEL: Final[int] = 20
MIN_OBS_ARIMA: Final[int] = 10

# Hyperparametres des modeles

PARAMS_RANDOM_FOREST: Final[dict] = {
    "n_estimators": 300,
    "max_depth": 6,
    "min_samples_leaf": 3,
    "max_features": 0.7,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

PARAMS_XGBOOST: Final[dict] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": 0,
}

PARAMS_LIGHTGBM: Final[dict] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 3,
    "num_leaves": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}

PARAMS_ELASTIC_NET: Final[dict] = {
    "l1_ratio": [0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
    "cv": 5,
    "random_state": RANDOM_STATE,
    "max_iter": 10000,
}

ORDRES_ARIMA: Final[tuple[tuple[int, int, int], ...]] = (
    (1, 1, 0),
    (0, 1, 1),
    (1, 1, 1),
    (2, 1, 0),
    (1, 0, 0),
    (2, 1, 1),
)

ARDL_LAGS: Final[int] = 1
ARDL_ORDER: Final[int] = 1

# Simulation de Monte-Carlo

MC_N_REPLICATIONS: Final[int] = 500
MC_RHO_DEFAUT: Final[float] = 0.7
MC_BETA_DEFAUT: Final[float] = 0.5
MC_LONGUEURS_PANEL: Final[tuple[int, ...]] = (10, 15, 25, 35, 50)
MC_PERIODES_RODAGE: Final[int] = 50

# Collecte

API_TIMEOUT_SECONDES: Final[int] = 90
API_TENTATIVES: Final[int] = 4
API_DELAI_ENTRE_TENTATIVES: Final[float] = 3.0
API_PAUSE_ENTRE_INDICATEURS: Final[float] = 0.5

URL_WORLD_BANK: Final[str] = "https://api.worldbank.org/v2"
URL_IMF_DATAMAPPER: Final[str] = "https://www.imf.org/external/datamapper/api/v1"

SEUIL_COMPLETUDE_OK: Final[float] = 80.0
SEUIL_COMPLETUDE_WARNING: Final[float] = 50.0


def creer_dossiers() -> None:
    """Cree les dossiers de sortie s'ils n'existent pas.

    Appelee au demarrage du pipeline pour garantir que les ecritures
    ulterieures ne echouent pas sur un dossier absent.
    """
    for dossier in (
        DOSSIER_RAW,
        DOSSIER_PROCESSED,
        DOSSIER_FIGURES_MEMOIRE,
        DOSSIER_MODELES,
        DOSSIER_DOCS,
    ):
        dossier.mkdir(parents=True, exist_ok=True)
