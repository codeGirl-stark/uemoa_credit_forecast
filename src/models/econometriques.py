"""Modeles econometriques estimes sur une seule serie nationale.

ARIMA sert de reference serie temporelle, ARDL exploite les variables
exogenes selon la procedure de Pesaran et al. (2001).
"""

import numpy as np
import pandas as pd

from src.config import (
    ARDL_LAGS,
    ARDL_ORDER,
    CIBLE,
    EXOG_ARDL_DEFAUT,
    MIN_OBS_ARDL,
    MIN_OBS_ARIMA,
    ORDRES_ARIMA,
    PAYS_CIBLE_DEFAUT,
)
from src.models.base import ModeleBase


class ModeleUnPays(ModeleBase):
    """Base des modeles estimes sur un pays unique.

    predict() retourne NaN pour les lignes concernant un autre pays ;
    les metriques ecartent ces positions.
    """

    def __init__(self, pays_cible: str = PAYS_CIBLE_DEFAUT) -> None:
        """Fixe le pays sur lequel le modele est estime.

        Args:
            pays_cible: Code ISO3 du pays retenu.
        """
        super().__init__()
        self.pays_cible = pays_cible

    def _serie(self, df: pd.DataFrame) -> pd.DataFrame:
        sous = df[df["iso3"] == self.pays_cible].sort_values("annee")
        if sous.empty:
            raise ValueError(f"{self.name} : aucune donnee pour {self.pays_cible}")
        return sous

    def _gabarit_sortie(self, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        sortie = np.full(len(test), np.nan)
        masque = (test["iso3"] == self.pays_cible).to_numpy()
        return sortie, masque


class ArimaModel(ModeleUnPays):
    """Reference serie temporelle univariee, ordre choisi par critere AIC."""

    name = "ARIMA"

    def __init__(
        self,
        pays_cible: str = PAYS_CIBLE_DEFAUT,
        ordres: tuple[tuple[int, int, int], ...] = ORDRES_ARIMA,
    ) -> None:
        """Fixe le pays cible et la grille d'ordres a comparer.

        Args:
            pays_cible: Code ISO3 du pays sur lequel la serie est estimee.
            ordres: Ordres (p, d, q) candidats, departages par critere AIC.
        """
        super().__init__(pays_cible)
        self.ordres = ordres

    def fit(self, train: pd.DataFrame) -> "ArimaModel":
        """Ajuste le modele sur le panel d'apprentissage.

        Args:
            train: Panel d'apprentissage.

        Returns:
            L'instance ajustee.
        """
        from statsmodels.tsa.arima.model import ARIMA

        sous = self._serie(train)
        y = sous[CIBLE].astype(float).to_numpy()
        y = y[np.isfinite(y)]
        if y.size < MIN_OBS_ARIMA:
            raise ValueError(f"{self.name} : serie trop courte ({y.size} points)")

        meilleur_aic, meilleur = np.inf, None
        for ordre in self.ordres:
            try:
                res = ARIMA(y, order=ordre).fit()
            except Exception:  # noqa: BLE001 - ordre non estimable, on essaie le suivant
                continue
            if np.isfinite(res.aic) and res.aic < meilleur_aic:
                meilleur_aic, meilleur, self.ordre_retenu = res.aic, res, ordre
        if meilleur is None:
            raise ValueError(f"{self.name} : aucun ordre estimable")
        self._res = meilleur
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
        sortie, masque = self._gabarit_sortie(test)
        n = int(masque.sum())
        if n > 0:
            sortie[masque] = np.asarray(self._res.forecast(steps=n), dtype=float)
        return sortie


class ArdlModel(ModeleUnPays):
    """Modele autoregressif a retards echelonnes sur un pays.

    La prevision est calculee a la main depuis params.index : sous
    statsmodels 0.14, ARDLResults.exog n'est pas aligne avec params, ce qui
    fait echouer .forecast() sur ce type de specification.
    """

    name = "ARDL"

    def __init__(
        self,
        pays_cible: str = PAYS_CIBLE_DEFAUT,
        exog: list[str] | None = None,
        lags: int = ARDL_LAGS,
        order: int = ARDL_ORDER,
    ) -> None:
        """Fixe le pays cible, les variables exogenes et les ordres de retard.

        Args:
            pays_cible: Code ISO3 du pays sur lequel la serie est estimee.
            exog: Variables explicatives. Les variables par defaut du projet
                sont retenues si l'argument est omis.
            lags: Nombre de retards de la variable dependante.
            order: Nombre de retards des variables exogenes.
        """
        super().__init__(pays_cible)
        self.exog = list(exog) if exog is not None else list(EXOG_ARDL_DEFAUT)
        self.lags = lags
        self.order = order

    def fit(self, train: pd.DataFrame) -> "ArdlModel":
        """Ajuste le modele sur le panel d'apprentissage.

        Args:
            train: Panel d'apprentissage.

        Returns:
            L'instance ajustee.
        """
        from statsmodels.tsa.ardl import ARDL

        sous = self._serie(train)
        manquantes = [c for c in self.exog if c not in sous.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        donnees = sous[[CIBLE, *self.exog]].dropna()
        if len(donnees) < MIN_OBS_ARDL:
            raise ValueError(f"{self.name} : {len(donnees)} observations, minimum douze requis")
        y = donnees[CIBLE].astype(float).reset_index(drop=True)
        X = donnees[self.exog].astype(float).reset_index(drop=True)
        self._res = ARDL(y, lags=self.lags, exog=X, order=self.order).fit()
        self._dernier_y = float(y.iloc[-1])
        self._derniers_x = X.iloc[-1].to_dict()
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
        sortie, masque = self._gabarit_sortie(test)
        if masque.sum() == 0:
            return sortie

        lignes = test[masque]
        params = self._res.params
        previsions = []
        y_prec = self._dernier_y
        for _, ligne in lignes.iterrows():
            valeur = 0.0
            for nom, coef in params.items():
                if nom == "const":
                    valeur += coef
                elif nom.startswith(f"{CIBLE}.L"):
                    valeur += coef * y_prec
                else:
                    # Variable exogene, contemporaine ou retardee.
                    base = nom.split(".L")[0]
                    retardee = ".L" in nom
                    if retardee:
                        val = self._derniers_x.get(base, np.nan)
                    else:
                        val = ligne.get(base, np.nan)
                    if pd.isna(val):
                        val = self._derniers_x.get(base, 0.0)
                    valeur += coef * float(val)
            previsions.append(valeur)
            y_prec = valeur
            self._derniers_x = {
                c: float(ligne.get(c, self._derniers_x.get(c, 0.0))) for c in self.exog
            }
        sortie[masque] = previsions
        return sortie
