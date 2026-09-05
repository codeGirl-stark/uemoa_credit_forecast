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

    Les termes exogenes portent les noms `variable.L0` pour la valeur
    contemporaine et `variable.Lk` pour ses retards. Le terme contemporain
    est evalue sur la ligne a predire, comme dans les autres modeles du
    projet : la prevision est donc conditionnelle aux exogenes de l'annee
    predite. Passer `conditionnel=False` remplace ce terme par la derniere
    valeur connue, ce qui rend la prevision strictement ex ante.
    """

    name = "ARDL"

    def __init__(
        self,
        pays_cible: str = PAYS_CIBLE_DEFAUT,
        exog: list[str] | None = None,
        lags: int = ARDL_LAGS,
        order: int = ARDL_ORDER,
        conditionnel: bool = True,
    ) -> None:
        """Fixe le pays cible, les variables exogenes et les ordres de retard.

        Args:
            pays_cible: Code ISO3 du pays sur lequel la serie est estimee.
            exog: Variables explicatives. Les variables par defaut du projet
                sont retenues si l'argument est omis.
            lags: Nombre de retards de la variable dependante.
            order: Nombre de retards des variables exogenes.
            conditionnel: Si vrai, le terme exogene contemporain est lu sur la
                ligne a predire. Sinon, il est remplace par la derniere valeur
                observee dans l'echantillon d'apprentissage.
        """
        super().__init__(pays_cible)
        self.exog = list(exog) if exog is not None else list(EXOG_ARDL_DEFAUT)
        self.lags = lags
        self.order = order
        self.conditionnel = conditionnel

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
        # Historique des dernieres valeurs connues, du plus recent au plus ancien.
        profondeur = max(self.lags, self.order) + 1
        self._historique_y = [float(v) for v in reversed(y.iloc[-profondeur:].tolist())]
        self._historique_x = [
            {c: float(v) for c, v in ligne.items()}
            for _, ligne in X.iloc[-profondeur:].iloc[::-1].iterrows()
        ]
        self._ajuste = True
        return self

    @staticmethod
    def _decomposer(nom: str) -> tuple[str, int]:
        """Separe un nom de parametre en (variable, ordre de retard).

        `masse_monetaire_m2_pib.L0` designe la valeur contemporaine et
        `masse_monetaire_m2_pib.L1` son premier retard. Confondre les deux
        reviendrait a appliquer le coefficient contemporain a la valeur de
        l'annee precedente.
        """
        base, separateur, suffixe = nom.rpartition(".L")
        if not separateur or not suffixe.isdigit():
            return (nom, 0)
        return (base, int(suffixe))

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

        params = self._res.params
        # Copies locales : predict ne doit pas modifier l'etat du modele ajuste,
        # sans quoi deux appels successifs ne donneraient pas le meme resultat.
        historique_y = list(self._historique_y)
        historique_x = [dict(x) for x in self._historique_x]

        previsions = []
        for _, ligne in test[masque].iterrows():
            # Valeurs exogenes de l'annee predite, completees par la derniere
            # valeur connue lorsqu'elles manquent.
            courant = {}
            for c in self.exog:
                val = ligne.get(c, np.nan) if self.conditionnel else np.nan
                if pd.isna(val):
                    val = historique_x[0].get(c, 0.0)
                courant[c] = float(val)

            valeur = 0.0
            for nom, coef in params.items():
                if nom == "const":
                    valeur += coef
                    continue
                base, retard = self._decomposer(nom)
                if base == CIBLE:
                    valeur += coef * historique_y[min(retard, len(historique_y)) - 1]
                elif retard == 0:
                    valeur += coef * courant[base]
                else:
                    source = historique_x[min(retard, len(historique_x)) - 1]
                    valeur += coef * source.get(base, courant[base])
            previsions.append(valeur)

            historique_y.insert(0, valeur)
            historique_x.insert(0, courant)

        sortie[masque] = previsions
        return sortie
