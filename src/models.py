"""Neuf modeles de prevision derriere une interface unique.

Chaque modele accepte un DataFrame de panel complet et sait en extraire ce
dont il a besoin. C'est ce qui permet a src.validation d'appliquer le meme
protocole a un ARDL et a un XGBoost sans les distinguer.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

CIBLE = "credit_prive_pib"
RANDOM_STATE = 42


class ModeleBase(ABC):
    """Interface commune. Un modele s'ajuste puis predit, rien d'autre."""

    name: str = "base"

    def __init__(self) -> None:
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
        derniers = (
            train.sort_values("annee")
            .groupby("iso3", observed=True)[CIBLE]
            .last()
        )
        self._derniere_valeur = derniers.to_dict()
        self._moyenne_globale = float(train[CIBLE].mean())
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        self._verifier_ajuste()
        return np.array(
            [
                self._derniere_valeur.get(iso3, self._moyenne_globale)
                for iso3 in test["iso3"]
            ],
            dtype=float,
        )


# ── Modeles a matrice de variables explicatives ───────────────────────────────

FEATURES_DEFAUT = [
    "credit_prive_pib_L1",
    "pib_croissance",
    "inflation_ipc",
    "masse_monetaire_m2_pib",
    "ouverture_commerciale",
    "ide_pib",
    "urbanisation",
    "fbcf_pib",
    "conso_menages_pib",
    "annee",
]


class ModeleFeatures(ModeleBase):
    """Base des modeles operant sur une matrice de variables explicatives.

    Les sous-classes n'ont qu'a fournir `_construire_estimateur`.
    """

    def __init__(self, features: list[str] | None = None) -> None:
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
        X = self._matrice(train)
        y = train[CIBLE].astype(float)
        garde = X.notna().all(axis=1) & y.notna()
        if garde.sum() < 10:
            raise ValueError(f"{self.name} : moins de dix observations exploitables")
        self._estimateur = self._construire_estimateur()
        self._estimateur.fit(X[garde], y[garde])
        # Utilisee pour combler une ligne de test incomplete plutot que d'echouer.
        self._medianes = X[garde].median()
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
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
            ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
                cv=5,
                random_state=RANDOM_STATE,
                max_iter=10000,
            ),
        )


class RandomForestModel(ModeleFeatures):
    name = "Random Forest"

    def _construire_estimateur(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=3,
            max_features=0.7,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )


class XGBoostModel(ModeleFeatures):
    name = "XGBoost"

    def _construire_estimateur(self):
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )


class LightGBMModel(ModeleFeatures):
    name = "LightGBM"

    def _construire_estimateur(self):
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )


# ── Modeles econometriques univaries (un seul pays) ───────────────────────────

PAYS_CIBLE_DEFAUT = "BEN"


class ModeleUnPays(ModeleBase):
    """Base des modeles estimes sur un pays unique.

    predict() retourne NaN pour les lignes concernant un autre pays ;
    les metriques ecartent ces positions.
    """

    def __init__(self, pays_cible: str = PAYS_CIBLE_DEFAUT) -> None:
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
        ordres: tuple[tuple[int, int, int], ...] = (
            (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 0), (1, 0, 0), (2, 1, 1),
        ),
    ) -> None:
        super().__init__(pays_cible)
        self.ordres = ordres

    def fit(self, train: pd.DataFrame) -> "ArimaModel":
        from statsmodels.tsa.arima.model import ARIMA

        sous = self._serie(train)
        y = sous[CIBLE].astype(float).to_numpy()
        y = y[np.isfinite(y)]
        if y.size < 10:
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
        lags: int = 1,
        order: int = 1,
    ) -> None:
        super().__init__(pays_cible)
        self.exog = list(exog) if exog is not None else [
            "masse_monetaire_m2_pib", "bceao_taux_directeur",
            "ouverture_commerciale", "pib_croissance", "inflation_ipc",
        ]
        self.lags = lags
        self.order = order

    def fit(self, train: pd.DataFrame) -> "ArdlModel":
        from statsmodels.tsa.ardl import ARDL

        sous = self._serie(train)
        manquantes = [c for c in self.exog if c not in sous.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        donnees = sous[[CIBLE, *self.exog]].dropna()
        if len(donnees) < 12:
            raise ValueError(
                f"{self.name} : {len(donnees)} observations, minimum douze requis"
            )
        y = donnees[CIBLE].astype(float).reset_index(drop=True)
        X = donnees[self.exog].astype(float).reset_index(drop=True)
        self._res = ARDL(y, lags=self.lags, exog=X, order=self.order).fit()
        self._dernier_y = float(y.iloc[-1])
        self._derniers_x = X.iloc[-1].to_dict()
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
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
            self._derniers_x = {c: float(ligne.get(c, self._derniers_x.get(c, 0.0)))
                                for c in self.exog}
        sortie[masque] = previsions
        return sortie


# ── Modeles de panel ──────────────────────────────────────────────────────────

EXOG_PANEL_DEFAUT = [
    "pib_croissance", "inflation_ipc", "masse_monetaire_m2_pib",
    "ouverture_commerciale", "ide_pib", "fbcf_pib",
]


class PanelFEModel(ModeleBase):
    """Panel a effets fixes individuels, erreurs-types groupees par pays.

    La prevision recompose X @ beta + effet individuel : linearmodels ne
    fournit dans fitted_values que la composante intra-individuelle.
    """

    name = "Panel FE"

    def __init__(self, exog: list[str] | None = None) -> None:
        super().__init__()
        self.exog = list(exog) if exog is not None else list(EXOG_PANEL_DEFAUT)

    def fit(self, train: pd.DataFrame) -> "PanelFEModel":
        from linearmodels.panel import PanelOLS

        manquantes = [c for c in self.exog if c not in train.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        d = train[["iso3", "annee", CIBLE, *self.exog]].dropna()
        if len(d) < 20:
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
        from linearmodels.iv import IV2SLS

        manquantes = [c for c in self.exog if c not in train.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        d = self._preparer(train)
        cols_d = [f"d_{c}" for c in self.exog]
        d = d.dropna(subset=["d_y", "d_y_L1", "y_L2", "y_L3", *cols_d])
        if len(d) < 20:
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
