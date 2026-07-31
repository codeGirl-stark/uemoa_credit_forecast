"""Modeles d'apprentissage automatique operant sur une matrice de variables.

Les quatre modeles partagent la meme preparation de matrice, ecrite une
seule fois dans ModeleFeatures. Chaque sous-classe ne fournit que son
estimateur.
"""

from abc import abstractmethod

import numpy as np
import pandas as pd

from src.config import (
    CIBLE,
    FEATURES_DEFAUT,
    MIN_OBS_FEATURES,
    PARAMS_ELASTIC_NET,
    PARAMS_LIGHTGBM,
    PARAMS_RANDOM_FOREST,
    PARAMS_XGBOOST,
)
from src.models.base import ModeleBase


class ModeleFeatures(ModeleBase):
    """Base des modeles operant sur une matrice de variables explicatives.

    Les sous-classes n'ont qu'a fournir `_construire_estimateur`.
    """

    def __init__(self, features: list[str] | None = None) -> None:
        """Fixe la liste des variables explicatives.

        Args:
            features: Colonnes a utiliser. Les variables par defaut du projet
                sont retenues si l'argument est omis.
        """
        super().__init__()
        self.features = list(features) if features is not None else list(FEATURES_DEFAUT)

    def _matrice(self, df: pd.DataFrame) -> pd.DataFrame:
        manquantes = [f for f in self.features if f not in df.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes du panel : {manquantes}")
        return df[self.features].astype(float)

    @abstractmethod
    def _construire_estimateur(self):
        """Retourne un estimateur scikit-learn non ajuste."""

    def fit(self, train: pd.DataFrame) -> "ModeleFeatures":
        """Ajuste le modele sur le panel d'apprentissage.

        Args:
            train: Panel d'apprentissage.

        Returns:
            L'instance ajustee.
        """
        X = self._matrice(train)
        y = train[CIBLE].astype(float)
        garde = X.notna().all(axis=1) & y.notna()
        if garde.sum() < MIN_OBS_FEATURES:
            raise ValueError(f"{self.name} : moins de dix observations exploitables")
        self._estimateur = self._construire_estimateur()
        self._estimateur.fit(X[garde], y[garde])
        # Utilisee pour combler une ligne de test incomplete plutot que d'echouer.
        self._medianes = X[garde].median()
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        """Produit une prevision par ligne du panel de test.

        Args:
            test: Lignes a predire.

        Returns:
            Un tableau de previsions, dans l'ordre d'entree.
        """
        self._verifier_ajuste()
        X = self._matrice(test).fillna(self._medianes)
        return np.asarray(self._estimateur.predict(X), dtype=float)


class ElasticNetModel(ModeleFeatures):
    """Reference lineaire regularisee. Les variables sont centrees et reduites."""

    name = "Elastic Net"

    def _construire_estimateur(self):
        from sklearn.linear_model import ElasticNetCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            ElasticNetCV(**PARAMS_ELASTIC_NET),
        )


class RandomForestModel(ModeleFeatures):
    """Methode d'ensemble par agregation bootstrap (Breiman, 2001)."""

    name = "Random Forest"

    def _construire_estimateur(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(**PARAMS_RANDOM_FOREST)


class XGBoostModel(ModeleFeatures):
    """Gradient boosting sequentiel sur donnees tabulaires (Chen et Guestrin, 2016)."""

    name = "XGBoost"

    def _construire_estimateur(self):
        from xgboost import XGBRegressor

        return XGBRegressor(**PARAMS_XGBOOST)


class LightGBMModel(ModeleFeatures):
    """Gradient boosting par histogrammes (Ke et al., 2017)."""

    name = "LightGBM"

    def _construire_estimateur(self):
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**PARAMS_LIGHTGBM)
