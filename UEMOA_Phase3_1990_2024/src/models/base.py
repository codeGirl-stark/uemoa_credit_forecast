"""Interface commune des modeles et prevision naive de reference."""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from src.config import CIBLE


class ModeleBase(ABC):
    """Interface commune. Un modele s'ajuste puis predit, rien d'autre."""

    name: str = "base"

    def __init__(self) -> None:
        """Initialise le modele a l'etat non ajuste."""
        self._ajuste = False

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "ModeleBase":
        """Ajuste le modele et retourne self."""

    @abstractmethod
    def predict(self, test: pd.DataFrame) -> np.ndarray:
        """Retourne une prevision par ligne de `test`, dans le meme ordre."""

    def _verifier_ajuste(self) -> None:
        if not self._ajuste:
            raise RuntimeError(f"{self.name} : appeler fit() avant predict()")


class MarcheAleatoire(ModeleBase):
    """Prevision naive : la valeur de l'annee precedente.

    Reference obligatoire du protocole. Tout modele qui ne la bat pas
    n'apporte rien.
    """

    name = "Marche aleatoire"

    def fit(self, train: pd.DataFrame) -> "MarcheAleatoire":
        """Memorise la derniere valeur observee de chaque pays.

        Args:
            train: Panel d'apprentissage, colonnes iso3, annee et cible.

        Returns:
            L'instance ajustee.
        """
        derniers = train.sort_values("annee").groupby("iso3", observed=True)[CIBLE].last()
        self._derniere_valeur = derniers.to_dict()
        self._moyenne_globale = float(train[CIBLE].mean())
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        """Reconduit la derniere valeur observee de chaque pays.

        Args:
            test: Lignes a predire, colonne iso3 requise.

        Returns:
            Une prevision par ligne, dans l'ordre d'entree. Les pays absents de
            l'apprentissage recoivent la moyenne globale.
        """
        self._verifier_ajuste()
        return np.array(
            [self._derniere_valeur.get(iso3, self._moyenne_globale) for iso3 in test["iso3"]],
            dtype=float,
        )
