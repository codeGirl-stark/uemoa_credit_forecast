"""Tests statistiques de panel : racine unitaire, dependance transversale, rupture.

Ces tests vivaient dans les cellules du carnet 02, ou rien ne les verifiait.
Les regrouper ici permet de les tester unitairement et de corriger trois
approximations : le test CD porte desormais sur des residus et non sur des
niveaux, les moments du test d'Im, Pesaran et Shin sont obtenus par simulation
pour la longueur de serie effectivement observee, et le test de Chow rend
compte du nombre d'observations disponibles de chaque cote de la rupture.
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    ANNEE_DEVALUATION_FCFA,
    CIBLE,
    IPS_N_SIMULATIONS,
    MIN_OBS_CHOW_PAR_SOUS_PERIODE,
    MIN_OBS_RACINE_UNITAIRE,
    RANDOM_STATE,
    SEUIL_SIGNIFICATIVITE,
)

logger = logging.getLogger(__name__)

# Racine unitaire


def maxlag_adf(T: int) -> int:
    """Nombre maximal de retards de la regression ADF, regle de Schwert.

    La valeur par defaut de statsmodels, proportionnelle a douze fois la
    racine quatrieme de la longueur, laisse trop peu de degres de liberte sur
    des series de trente points : la statistique devient instable et sa
    distribution sous l'hypothese nulle prend des valeurs aberrantes. La regle
    retenue ici, proportionnelle a quatre, est celle habituellement employee
    sur donnees annuelles courtes.
    """
    if T < 5:
        raise ValueError(f"serie trop courte pour une regression ADF : T={T}")
    return max(0, min(4, int(np.floor(4 * (T / 100) ** 0.25)), (T - 4) // 3))


def tests_racine_unitaire(
    df: pd.DataFrame,
    variable: str = CIBLE,
    seuil: float = SEUIL_SIGNIFICATIVITE,
    min_obs: int = MIN_OBS_RACINE_UNITAIRE,
) -> pd.DataFrame:
    """Tests ADF et KPSS pays par pays.

    Args:
        df: Panel aux colonnes iso3, annee et `variable`.
        variable: Serie testee.
        seuil: Seuil de decision des deux tests.
        min_obs: Longueur minimale exigee.

    Returns:
        Un tableau par pays, avec les p-valeurs et l'ordre d'integration retenu.
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    lignes = []
    for iso3, groupe in df.groupby("iso3"):
        serie = groupe.sort_values("annee")[variable].dropna()
        if len(serie) < min_obs:
            continue
        try:
            adf_niveau = adfuller(serie, maxlag=maxlag_adf(len(serie)), autolag="AIC")
            diff = serie.diff().dropna()
            adf_diff = adfuller(diff, maxlag=maxlag_adf(len(diff)), autolag="AIC")
            kpss_niveau = kpss(serie, regression="c", nlags="auto")
        except Exception:  # noqa: BLE001 - serie degeneree, on passe au pays suivant
            logger.exception("%s : tests de racine unitaire impossibles", iso3)
            continue
        if adf_niveau[1] > seuil and adf_diff[1] < seuil:
            ordre = "I(1)"
        elif adf_niveau[1] < seuil:
            ordre = "I(0)"
        else:
            ordre = "indetermine"
        lignes.append(
            {
                "iso3": iso3,
                "T": len(serie),
                "ADF_niveau_p": round(adf_niveau[1], 4),
                "ADF_diff_p": round(adf_diff[1], 4),
                "KPSS_niveau_p": round(kpss_niveau[1], 4),
                "ordre": ordre,
            }
        )
    return pd.DataFrame(lignes)


def _moments_ips(T: int, regression: str, n_sim: int, seed: int) -> tuple[float, float]:
    """Moyenne et ecart-type de la statistique ADF sous l'hypothese nulle.

    Les tables d'Im, Pesaran et Shin (2003) donnent ces moments par couple
    (longueur de serie, ordre de retard). Les lire pour un seul cas de figure
    et les appliquer a toutes les configurations introduit une erreur
    d'echelle. Ils sont donc simules ici pour la longueur reellement observee
    et pour la procedure de selection de retard effectivement employee.
    """
    from statsmodels.tsa.stattools import adfuller

    rng = np.random.default_rng(seed + T)
    valeurs = []
    for _ in range(n_sim):
        marche = np.cumsum(rng.standard_normal(T))
        try:
            valeurs.append(
                adfuller(marche, regression=regression, maxlag=maxlag_adf(T), autolag="AIC")[0]
            )
        except Exception:  # noqa: BLE001 - tirage degenere, on l'ignore
            continue
    v = np.asarray(valeurs, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < n_sim // 2:
        raise RuntimeError(f"simulation IPS degeneree pour T={T}")
    return (float(v.mean()), float(v.std(ddof=1)))


def im_pesaran_shin(
    df: pd.DataFrame,
    variable: str = CIBLE,
    regression: str = "c",
    n_sim: int = IPS_N_SIMULATIONS,
    seed: int = RANDOM_STATE,
    cache: dict | None = None,
) -> dict[str, float]:
    """Test de racine unitaire en panel d'Im, Pesaran et Shin (2003).

    L'hypothese nulle est que toutes les series du panel ont une racine
    unitaire. Le test agrege les statistiques ADF individuelles et les
    standardise par leurs moments sous la nulle.

    Args:
        df: Panel aux colonnes iso3, annee et `variable`.
        variable: Serie testee.
        regression: Terme deterministe de la regression ADF.
        n_sim: Nombre de tirages servant a simuler les moments.
        seed: Graine du generateur.
        cache: Dictionnaire de moments deja simules, reutilisable d'un appel
            a l'autre pour eviter de refaire la meme simulation.

    Returns:
        Un dictionnaire indexe par t_bar, W_tbar, p_value et N.
    """
    from statsmodels.tsa.stattools import adfuller

    cache = {} if cache is None else cache
    stats_adf, longueurs = [], []
    for iso3, groupe in df.groupby("iso3"):
        serie = groupe.sort_values("annee")[variable].dropna()
        if len(serie) < MIN_OBS_RACINE_UNITAIRE:
            continue
        try:
            stats_adf.append(
                adfuller(
                    serie,
                    regression=regression,
                    maxlag=maxlag_adf(len(serie)),
                    autolag="AIC",
                )[0]
            )
            longueurs.append(len(serie))
        except Exception:  # noqa: BLE001 - serie degeneree
            logger.exception("%s : statistique ADF indisponible", iso3)
            continue

    N = len(stats_adf)
    if N == 0:
        return {"t_bar": np.nan, "W_tbar": np.nan, "p_value": np.nan, "N": 0}

    moyennes, variances = [], []
    for T in longueurs:
        cle = (T, regression, n_sim)
        if cle not in cache:
            cache[cle] = _moments_ips(T, regression, n_sim, seed)
        moyenne, ecart = cache[cle]
        moyennes.append(moyenne)
        variances.append(ecart**2)

    t_bar = float(np.mean(stats_adf))
    w = np.sqrt(N) * (t_bar - float(np.mean(moyennes))) / np.sqrt(float(np.mean(variances)))
    return {
        "t_bar": t_bar,
        "W_tbar": float(w),
        "p_value": float(stats.norm.cdf(w)),
        "N": N,
    }


# Dependance transversale


def _residus_adf(serie: pd.Series, retards: int = 1) -> pd.Series:
    """Residus d'une regression ADF augmentee, indexes par annee.

    Le test CD porte sur les residus d'une regression individuelle, pas sur
    la serie brute. Applique a des niveaux non stationnaires, il mesurerait
    surtout la presence de tendances communes.
    """
    import statsmodels.api as sm

    d = serie.diff()
    cadre = pd.DataFrame({"d": d, "niveau_L1": serie.shift(1)})
    for k in range(1, retards + 1):
        cadre[f"d_L{k}"] = d.shift(k)
    cadre = cadre.dropna()
    if len(cadre) < retards + 4:
        return pd.Series(dtype=float)
    X = sm.add_constant(cadre.drop(columns="d"))
    resultat = sm.OLS(cadre["d"], X).fit()
    return pd.Series(resultat.resid.to_numpy(), index=cadre.index)


def pesaran_cd(
    df: pd.DataFrame,
    variable: str = CIBLE,
    sur_residus: bool = True,
    retards: int = 1,
) -> dict[str, float]:
    """Test CD de dependance transversale de Pesaran (2004).

    L'hypothese nulle est l'absence de correlation entre unites. La
    statistique agrege les correlations deux a deux, ponderees par le nombre
    d'annees communes.

    Args:
        df: Panel aux colonnes iso3, annee et `variable`.
        variable: Serie testee.
        sur_residus: Si vrai, le test porte sur les residus d'une regression
            ADF individuelle. Si faux, sur la serie en niveau, ce qui capte
            surtout les tendances communes et n'est fourni qu'a titre de
            comparaison.
        retards: Nombre de retards de la regression ADF individuelle.

    Returns:
        Un dictionnaire indexe par CD, p_value, n_paires et rho_moyen.
    """
    large = df.pivot(index="annee", columns="iso3", values=variable)
    large = large.dropna(axis=1, how="all")
    if sur_residus:
        colonnes = {}
        for iso3 in large.columns:
            residus = _residus_adf(large[iso3].dropna(), retards=retards)
            if not residus.empty:
                colonnes[iso3] = residus
        if len(colonnes) < 2:
            raise ValueError("moins de deux series exploitables apres regression")
        large = pd.DataFrame(colonnes)

    pays = list(large.columns)
    correlations, poids = [], []
    for i in range(len(pays)):
        for j in range(i + 1, len(pays)):
            paire = large[[pays[i], pays[j]]].dropna()
            if len(paire) < 5:
                continue
            r = paire.iloc[:, 0].corr(paire.iloc[:, 1])
            if np.isfinite(r):
                correlations.append(r)
                poids.append(len(paire))
    if not correlations:
        raise ValueError("aucune paire exploitable")

    correlations, poids = np.array(correlations), np.array(poids)
    N = len(pays)
    cd = np.sqrt(2 / (N * (N - 1))) * np.sum(np.sqrt(poids) * correlations)
    return {
        "CD": float(cd),
        "p_value": float(2 * stats.norm.sf(abs(cd))),
        "n_paires": len(correlations),
        "rho_moyen": float(np.mean(correlations)),
    }


# Rupture structurelle


def chow(
    df: pd.DataFrame,
    variable: str = CIBLE,
    annee_rupture: int = ANNEE_DEVALUATION_FCFA,
    seuil: float = SEUIL_SIGNIFICATIVITE,
    min_par_sous_periode: int = MIN_OBS_CHOW_PAR_SOUS_PERIODE,
) -> tuple[pd.DataFrame, list[str]]:
    """Test de Chow de rupture sur une tendance lineaire, pays par pays.

    Le tableau retourne le nombre d'observations disponibles de chaque cote
    de la rupture. Sur un echantillon debutant en 1990, une rupture testee en
    1994 ne dispose que de quatre points anterieurs pour deux parametres :
    le test est calculable mais peu puissant, et ce chiffre doit accompagner
    le resultat.

    Args:
        df: Panel aux colonnes iso3, annee et `variable`.
        variable: Serie testee.
        annee_rupture: Premiere annee de la seconde sous-periode.
        seuil: Seuil de decision.
        min_par_sous_periode: Effectif minimal de chaque sous-periode.

    Returns:
        Le couple (tableau des resultats, liste des pays ecartes).
    """
    import statsmodels.api as sm

    resultats, ecartes = [], []
    for iso3, groupe in df.groupby("iso3"):
        g = groupe.sort_values("annee").dropna(subset=[variable])
        y = g[variable].to_numpy()
        t = sm.add_constant(g["annee"].to_numpy() - float(g["annee"].min()))
        avant = (g["annee"] < annee_rupture).to_numpy()
        n_avant, n_apres = int(avant.sum()), int((~avant).sum())
        if n_avant < min_par_sous_periode or n_apres < min_par_sous_periode:
            ecartes.append(iso3)
            continue

        sce_total = sm.OLS(y, t).fit().ssr
        sce_1 = sm.OLS(y[avant], t[avant]).fit().ssr
        sce_2 = sm.OLS(y[~avant], t[~avant]).fit().ssr
        k, n = 2, len(y)
        denom = (sce_1 + sce_2) / (n - 2 * k)
        if denom <= 0:
            ecartes.append(iso3)
            continue
        f = ((sce_total - (sce_1 + sce_2)) / k) / denom
        resultats.append(
            {
                "iso3": iso3,
                "n_avant": n_avant,
                "n_apres": n_apres,
                "F": round(float(f), 3),
                "p_value": round(float(stats.f.sf(f, k, n - 2 * k)), 4),
                "rupture": bool(stats.f.sf(f, k, n - 2 * k) < seuil),
            }
        )
    return (pd.DataFrame(resultats), ecartes)
