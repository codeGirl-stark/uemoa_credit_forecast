"""Les neuf modeles de prevision, derriere une interface unique.

Chaque modele accepte un panel complet et sait en extraire ce dont il a
besoin, ce qui permet a src.validation d'appliquer le meme protocole a un
ARDL et a un XGBoost sans les distinguer.

Ce paquet reexporte l'ensemble des classes : les appelants continuent
d'ecrire `from src.models import RandomForestModel`.
"""

from src.config import EXOG_PANEL_DEFAUT, FEATURES_DEFAUT, PAYS_CIBLE_DEFAUT
from src.models.apprentissage import (
    ElasticNetModel,
    LightGBMModel,
    ModeleFeatures,
    RandomForestModel,
    XGBoostModel,
)
from src.models.base import MarcheAleatoire, ModeleBase
from src.models.econometriques import ArdlModel, ArimaModel, ModeleUnPays
from src.models.panel import AndersonHsiaoModel, PanelFEModel

__all__ = [
    "ModeleBase",
    "MarcheAleatoire",
    "ModeleFeatures",
    "ElasticNetModel",
    "RandomForestModel",
    "XGBoostModel",
    "LightGBMModel",
    "ModeleUnPays",
    "ArimaModel",
    "ArdlModel",
    "PanelFEModel",
    "AndersonHsiaoModel",
    "FEATURES_DEFAUT",
    "EXOG_PANEL_DEFAUT",
    "PAYS_CIBLE_DEFAUT",
]
