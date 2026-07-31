"""Modeles de panel, avec et sans correction du biais dynamique.

Le modele a effets fixes est estime selon Wooldridge (2010). L'estimateur
d'Anderson-Hsiao (1981) corrige le biais de Nickell induit par la presence
de la variable dependante retardee.
"""

import numpy as np
import pandas as pd

from src.config import CIBLE, EXOG_PANEL_DEFAUT, MIN_OBS_PANEL
from src.models.base import ModeleBase


class PanelFEModel(ModeleBase):
    """Panel a effets fixes individuels, erreurs-types groupees par pays.

    La prevision recompose X @ beta + effet individuel : linearmodels ne
    fournit dans fitted_values que la composante intra-individuelle.
    """

    name = "Panel FE"

    def __init__(self, exog: list[str] | None = None) -> None:
        """Fixe les variables explicatives du modele de panel.

        Args:
            exog: Colonnes explicatives. Les variables par defaut du projet
                sont retenues si l'argument est omis.
        """
        super().__init__()
        self.exog = list(exog) if exog is not None else list(EXOG_PANEL_DEFAUT)

    def fit(self, train: pd.DataFrame) -> "PanelFEModel":
        """Ajuste le modele sur le panel d'apprentissage.

        Args:
            train: Panel d'apprentissage.

        Returns:
            L'instance ajustee.
        """
        from linearmodels.panel import PanelOLS

        manquantes = [c for c in self.exog if c not in train.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        d = train[["iso3", "annee", CIBLE, *self.exog]].dropna()
        if len(d) < MIN_OBS_PANEL:
            raise ValueError(f"{self.name} : {len(d)} observations, minimum vingt")
        panel = d.set_index(["iso3", "annee"])
        res = PanelOLS(panel[CIBLE], panel[self.exog], entity_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        self._beta = res.params
        # Effet individuel = moyenne du residu brut par pays.
        residu_brut = panel[CIBLE] - panel[self.exog] @ self._beta
        self._effets = residu_brut.groupby(level="iso3").mean().to_dict()
        self._effet_moyen = float(np.mean(list(self._effets.values())))
        self._res = res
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
        X = test[self.exog].astype(float)
        medianes = X.median()
        base = (X.fillna(medianes) @ self._beta).to_numpy(dtype=float)
        effets = np.array(
            [self._effets.get(iso3, self._effet_moyen) for iso3 in test["iso3"]],
            dtype=float,
        )
        return base + effets


class AndersonHsiaoModel(ModeleBase):
    """Estimateur de panel dynamique d'Anderson-Hsiao (1981).

    L'equation est estimee en differences premieres, ce qui elimine l'effet
    individuel. La variable dependante retardee, correlee au terme d'erreur
    differencie, est instrumentee par ses niveaux decales de deux et trois
    periodes. La sur-identification qui en resulte autorise un test de Sargan.

    Substitue au GMM en systeme : pydynpd 0.2.2, seule implementation Python
    disponible, est incompatible avec NumPy 2.x et n'a pas de version corrigee.
    """

    name = "Anderson-Hsiao IV"

    def __init__(self, exog: list[str] | None = None) -> None:
        """Fixe les variables explicatives du modele de panel.

        Args:
            exog: Colonnes explicatives. Les variables par defaut du projet
                sont retenues si l'argument est omis.
        """
        super().__init__()
        self.exog = list(exog) if exog is not None else list(EXOG_PANEL_DEFAUT)

    def _preparer(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df[["iso3", "annee", CIBLE, *self.exog]].sort_values(["iso3", "annee"]).copy()
        g = d.groupby("iso3", observed=True)
        d["d_y"] = g[CIBLE].diff()
        d["d_y_L1"] = g[CIBLE].diff().shift(1)
        d["y_L2"] = g[CIBLE].shift(2)
        d["y_L3"] = g[CIBLE].shift(3)
        for c in self.exog:
            d[f"d_{c}"] = g[c].diff()
        return d

    def fit(self, train: pd.DataFrame) -> "AndersonHsiaoModel":
        """Ajuste le modele sur le panel d'apprentissage.

        Args:
            train: Panel d'apprentissage.

        Returns:
            L'instance ajustee.
        """
        from linearmodels.iv import IV2SLS

        manquantes = [c for c in self.exog if c not in train.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        d = self._preparer(train)
        cols_d = [f"d_{c}" for c in self.exog]
        d = d.dropna(subset=["d_y", "d_y_L1", "y_L2", "y_L3", *cols_d])
        if len(d) < MIN_OBS_PANEL:
            raise ValueError(
                f"{self.name} : {len(d)} observations apres differenciation, "
                "minimum vingt (le panel est trop court)"
            )
        res = IV2SLS(
            dependent=d["d_y"],
            exog=d[cols_d],
            endog=d[["d_y_L1"]],
            instruments=d[["y_L2", "y_L3"]],
        ).fit(cov_type="clustered", clusters=d["iso3"])
        self._res = res
        self.rho = float(res.params["d_y_L1"])
        self._beta = {c: float(res.params[f"d_{c}"]) for c in self.exog}
        self._medianes = train[self.exog].median()
        self._dernier_niveau = (
            train.sort_values("annee").groupby("iso3", observed=True)[CIBLE].last().to_dict()
        )
        self._moyenne_globale = float(train[CIBLE].mean())
        self._derniers_exog = (
            train.sort_values("annee").groupby("iso3", observed=True)[self.exog].last()
        )
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        """Reconstitue le niveau : y_t = y_{t-1} + rho*(y_{t-1}-y_{t-2}) + beta'*d_x_t.

        La difference retardee n'etant pas observable ici, elle est approchee
        par zero - hypothese de niveau stationnaire a court terme, explicitee
        dans le memoire.
        """
        self._verifier_ajuste()
        sortie = np.empty(len(test), dtype=float)
        for i, (_, ligne) in enumerate(test.iterrows()):
            iso3 = ligne["iso3"]
            niveau = self._dernier_niveau.get(iso3, self._moyenne_globale)
            delta = 0.0
            if iso3 in self._derniers_exog.index:
                precedent = self._derniers_exog.loc[iso3]
                for c, b in self._beta.items():
                    courant = ligne.get(c, np.nan)
                    if pd.isna(courant):
                        courant = self._medianes[c]
                    ancien = precedent[c]
                    if pd.isna(ancien):
                        ancien = self._medianes[c]
                    delta += b * (float(courant) - float(ancien))
            sortie[i] = niveau + delta
        return sortie
