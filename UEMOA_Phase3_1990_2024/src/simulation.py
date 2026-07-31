"""Simulations de Monte-Carlo sur les proprietes des estimateurs de panel.

Les donnees produites ici ne rejoignent jamais le panel d'estimation. Elles
servent uniquement a verifier qu'un estimateur retrouve des parametres connus,
et a quantifier le biais de Nickell affectant les effets fixes en presence
d'une variable dependante retardee.
"""

import numpy as np
import pandas as pd

from src.config import (
    ANNEE_DEBUT,
    CIBLE,
    MC_BETA_DEFAUT,
    MC_LONGUEURS_PANEL,
    MC_N_REPLICATIONS,
    MC_PERIODES_RODAGE,
    MC_RHO_DEFAUT,
    RANDOM_STATE,
)


def simuler_panel_dynamique(
    N: int = 20,
    T: int = 35,
    rho: float = MC_RHO_DEFAUT,
    beta: float = MC_BETA_DEFAUT,
    sigma_effet: float = 1.0,
    sigma_bruit: float = 0.5,
    rodage: int = MC_PERIODES_RODAGE,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Genere un panel suivant y_it = rho*y_i,t-1 + beta*x_it + a_i + e_it.

    Les `rodage` premieres periodes sont simulees puis jetees, afin que la
    serie conservee soit issue de la distribution stationnaire plutot que
    des conditions initiales.
    """
    if not 0 <= abs(rho) < 1:
        raise ValueError(f"rho doit etre dans ]-1, 1[ pour la stationnarite, recu {rho}")
    if N < 2 or T < 3:
        raise ValueError(f"panel trop petit : N={N}, T={T}")

    rng = np.random.default_rng(seed)
    effets = rng.normal(0, sigma_effet, N)
    lignes = []
    for i in range(N):
        y = effets[i] / (1 - rho)
        for t in range(-rodage, T):
            x = rng.normal(0, 1)
            y = rho * y + beta * x + effets[i] + rng.normal(0, sigma_bruit)
            if t >= 0:
                lignes.append({"iso3": f"P{i:02d}", "annee": ANNEE_DEBUT + t, CIBLE: y, "x1": x})
    return pd.DataFrame(lignes)


def _rho_effets_fixes(df: pd.DataFrame) -> float:
    """Estime rho par effets fixes intra-individuels (estimateur biaise)."""
    d = df.sort_values(["iso3", "annee"]).copy()
    g = d.groupby("iso3", observed=True)
    d["y_L1"] = g[CIBLE].shift(1)
    d = d.dropna(subset=[CIBLE, "y_L1", "x1"])
    # Transformation intra : on retire la moyenne individuelle de chaque variable.
    for c in [CIBLE, "y_L1", "x1"]:
        d[f"w_{c}"] = d[c] - d.groupby("iso3", observed=True)[c].transform("mean")
    X = d[["w_y_L1", "w_x1"]].to_numpy()
    y = d[f"w_{CIBLE}"].to_numpy()
    coefs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coefs[0])


def _rho_anderson_hsiao(df: pd.DataFrame) -> float:
    """Estime rho par variables instrumentales sur l'equation en differences."""
    d = df.sort_values(["iso3", "annee"]).copy()
    g = d.groupby("iso3", observed=True)
    d["d_y"] = g[CIBLE].diff()
    d["d_y_L1"] = g[CIBLE].diff().shift(1)
    d["d_x1"] = g["x1"].diff()
    d["y_L2"] = g[CIBLE].shift(2)
    d["y_L3"] = g[CIBLE].shift(3)
    d = d.dropna(subset=["d_y", "d_y_L1", "d_x1", "y_L2", "y_L3"])
    if len(d) < 10:
        return float("nan")
    # Doubles moindres carres a la main : projection sur l'espace des instruments.
    Z = np.column_stack([d["y_L2"], d["y_L3"], d["d_x1"], np.ones(len(d))])
    X = np.column_stack([d["d_y_L1"], d["d_x1"], np.ones(len(d))])
    y = d["d_y"].to_numpy()
    try:
        pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
        coefs = np.linalg.pinv(X.T @ pz @ X) @ (X.T @ pz @ y)
    except np.linalg.LinAlgError:
        return float("nan")
    return float(coefs[0])


def experience_nickell(
    N: int = 20,
    longueurs: tuple[int, ...] = MC_LONGUEURS_PANEL,
    rho: float = MC_RHO_DEFAUT,
    beta: float = MC_BETA_DEFAUT,
    n_rep: int = MC_N_REPLICATIONS,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Mesure le biais des deux estimateurs pour differentes longueurs de panel.

    Pour chaque longueur T, `n_rep` panels sont simules avec un rho connu, puis
    reestimes. Le biais rapporte est la moyenne des ecarts a la vraie valeur.

    Le biais de Nickell etant d'ordre 1/T, il doit apparaitre negatif et
    decroissant en valeur absolue lorsque T augmente.
    """
    if n_rep < 1:
        raise ValueError(f"n_rep doit valoir au moins 1, recu {n_rep}")

    lignes = []
    for T in longueurs:
        estimations = {"Effets fixes": [], "Anderson-Hsiao": []}
        for rep in range(n_rep):
            df = simuler_panel_dynamique(N=N, T=T, rho=rho, beta=beta, seed=seed + rep * 1000 + T)
            estimations["Effets fixes"].append(_rho_effets_fixes(df))
            estimations["Anderson-Hsiao"].append(_rho_anderson_hsiao(df))
        for nom, valeurs in estimations.items():
            v = np.array(valeurs, dtype=float)
            v = v[np.isfinite(v)]
            lignes.append(
                {
                    "T": T,
                    "estimateur": nom,
                    "rho_vrai": rho,
                    "rho_moyen": float(np.mean(v)) if v.size else float("nan"),
                    "biais": float(np.mean(v) - rho) if v.size else float("nan"),
                    "ecart_type": float(np.std(v, ddof=1)) if v.size > 1 else float("nan"),
                    "n_valides": int(v.size),
                }
            )
    return pd.DataFrame(lignes)
