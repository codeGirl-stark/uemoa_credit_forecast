"""Protocole d'evaluation : metriques, origine glissante, tests de significativite."""

import logging

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_N_REECHANTILLONS,
    BOOTSTRAP_TAILLE_BLOC,
    CIBLE,
    HORIZON_PREVISION,
    ORIGINE_FINALE,
    ORIGINE_INITIALE,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)

# Metriques


def _paire_valide(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Aligne deux vecteurs en retirant les positions ou l'un des deux est manquant."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"dimensions incompatibles : {y_true.shape} vs {y_pred.shape}")
    garde = np.isfinite(y_true) & np.isfinite(y_pred)
    if garde.sum() == 0:
        raise ValueError("aucune observation exploitable")
    return y_true[garde], y_pred[garde]


def rmse(y_true, y_pred) -> float:
    """Racine de l'erreur quadratique moyenne.

    Args:
        y_true: Valeurs observees.
        y_pred: Valeurs predites, de meme dimension.

    Returns:
        La racine de la moyenne des carres des ecarts.
    """
    y_true, y_pred = _paire_valide(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    """Erreur absolue moyenne.

    Moins sensible aux valeurs extremes que le RMSE.

    Args:
        y_true: Valeurs observees.
        y_pred: Valeurs predites, de meme dimension.

    Returns:
        La moyenne des ecarts en valeur absolue.
    """
    y_true, y_pred = _paire_valide(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred) -> float:
    """Coefficient de determination.

    Args:
        y_true: Valeurs observees.
        y_pred: Valeurs predites, de meme dimension.

    Returns:
        La part de variance expliquee, negative si le modele fait moins bien
        que la moyenne de l'echantillon. Retourne NaN si la cible est constante.
    """
    y_true, y_pred = _paire_valide(y_true, y_pred)
    sce = np.sum((y_true - y_pred) ** 2)
    sct = np.sum((y_true - np.mean(y_true)) ** 2)
    if sct == 0:
        return float("nan")
    return float(1 - sce / sct)


def mape(y_true, y_pred) -> float:
    """Erreur absolue moyenne en pourcentage. Ignore les valeurs cibles nulles."""
    y_true, y_pred = _paire_valide(y_true, y_pred)
    garde = y_true != 0
    if garde.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[garde] - y_pred[garde]) / y_true[garde])) * 100)


def echelle_naive(y_train) -> float:
    """Erreur absolue moyenne d'une prevision naive sur l'echantillon d'apprentissage.

    C'est le denominateur de la MASE (Hyndman et Koehler, 2006).
    """
    y_train = np.asarray(y_train, dtype=float)
    y_train = y_train[np.isfinite(y_train)]
    if y_train.size < 2:
        raise ValueError("au moins deux observations sont necessaires")
    diffs = np.abs(np.diff(y_train))
    denom = float(np.mean(diffs))
    if denom == 0:
        raise ValueError("serie d'apprentissage constante : echelle naive nulle")
    return denom


def mase(y_true, y_pred, y_train) -> float:
    """Erreur absolue moyenne mise a l'echelle de la prevision naive.

    Vaut 1 lorsque le modele fait aussi bien que la marche aleatoire,
    moins de 1 lorsqu'il fait mieux.
    """
    return mae(y_true, y_pred) / echelle_naive(y_train)


def toutes_metriques(y_true, y_pred, y_train) -> dict[str, float]:
    """Calcule les cinq metriques du protocole d'evaluation.

    Args:
        y_true: Valeurs observees sur l'echantillon de test.
        y_pred: Valeurs predites, de meme dimension.
        y_train: Serie d'apprentissage, servant d'echelle a la MASE.

    Returns:
        Dictionnaire indexe par RMSE, MAE, R2, MAPE et MASE.
    """
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R2": r2(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train),
    }


# Protocole a origine glissante
HORIZON = HORIZON_PREVISION


def origines_glissantes(
    premiere_origine: int = ORIGINE_INITIALE, derniere_origine: int = ORIGINE_FINALE
):
    """Genere les couples (derniere annee d'apprentissage, annee predite).

    Fenetre extensible : le debut de l'echantillon d'apprentissage reste fixe,
    seule sa fin avance. Chaque annee predite est strictement posterieure a
    l'echantillon d'apprentissage, ce qui exclut toute fuite d'information.
    """
    if derniere_origine < premiere_origine:
        raise ValueError(f"intervalle vide : {premiere_origine} > {derniere_origine}")
    for annee_test in range(premiere_origine, derniere_origine + 1):
        yield (annee_test - HORIZON, annee_test)


def evaluer_en_origine_glissante(
    modele,
    df: pd.DataFrame,
    cible: str = CIBLE,
    premiere_origine: int = ORIGINE_INITIALE,
    derniere_origine: int = ORIGINE_FINALE,
) -> pd.DataFrame:
    """Reestime le modele a chaque origine et collecte les previsions.

    Retourne un DataFrame a une ligne par couple (pays, annee) predit,
    avec les colonnes iso3, annee, reel, prevu, modele.
    """
    lignes = []
    for fin_train, annee_test in origines_glissantes(premiere_origine, derniere_origine):
        train = df[df["annee"] <= fin_train]
        test = df[df["annee"] == annee_test]
        if train.empty or test.empty:
            continue
        try:
            ajuste = modele.fit(train)
            prevu = ajuste.predict(test)
        except Exception:  # noqa: BLE001 - on journalise et on poursuit
            logger.exception("%s: forecast origin %d failed", modele.name, annee_test)
            continue
        lignes.append(
            pd.DataFrame(
                {
                    "iso3": test["iso3"].to_numpy(),
                    "annee": test["annee"].to_numpy(),
                    "reel": test[cible].to_numpy(),
                    "prevu": np.asarray(prevu, dtype=float),
                    "modele": modele.name,
                }
            )
        )
    if not lignes:
        raise RuntimeError(f"aucune origine exploitable pour {modele.name}")
    return pd.concat(lignes, ignore_index=True)


# Test de Diebold-Mariano


def diebold_mariano(e1, e2, h: int = 1, perte: str = "quadratique") -> tuple[float, float]:
    """Compare la precision predictive de deux modeles.

    Hypothese nulle : les deux modeles ont la meme perte esperee.
    Une statistique negative indique que le premier modele est le meilleur.

    La variance du differentiel de perte est estimee par un noyau de Bartlett
    tronque a h-1 retards, ce qui corrige l'autocorrelation induite par un
    horizon superieur a un.

    Retourne (statistique, p-valeur bilaterale). Retourne (nan, nan) si le
    differentiel de perte est degenere - cas de deux modeles identiques.
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    if e1.shape != e2.shape:
        raise ValueError(f"longueurs differentes : {e1.shape} vs {e2.shape}")
    garde = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[garde], e2[garde]
    n = e1.size
    if n < 3:
        raise ValueError("au moins trois observations sont necessaires")

    if perte == "quadratique":
        d = e1**2 - e2**2
    elif perte == "absolue":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"perte inconnue : {perte!r}")

    d_barre = float(np.mean(d))
    gamma0 = float(np.mean((d - d_barre) ** 2))
    if gamma0 <= 0:
        return (float("nan"), float("nan"))

    variance = gamma0
    for lag in range(1, h):
        gamma = float(np.mean((d[lag:] - d_barre) * (d[:-lag] - d_barre)))
        variance += 2 * (1 - lag / h) * gamma
    if variance <= 0:
        return (float("nan"), float("nan"))

    stat = d_barre / np.sqrt(variance / n)
    # Correction de Harvey, Leybourne et Newbold (1997) pour petits echantillons.
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= correction
    p = float(2 * stats.t.sf(abs(stat), df=n - 1))
    return (float(stat), p)


# Bootstrap par blocs


def bootstrap_blocs_ic(
    y_true,
    y_pred,
    statistique,
    taille_bloc: int = BOOTSTRAP_TAILLE_BLOC,
    n_boot: int = BOOTSTRAP_N_REECHANTILLONS,
    alpha: float = BOOTSTRAP_ALPHA,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Intervalle de confiance par bootstrap par blocs mobiles.

    Le reechantillonnage porte sur des blocs contigus, ce qui preserve
    l'autocorrelation des series temporelles - un bootstrap i.i.d. la
    detruirait et produirait des intervalles trop etroits.

    L'objectif n'est pas d'agrandir l'echantillon mais de mesurer
    l'incertitude attachee a la statistique.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    garde = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[garde], y_pred[garde]
    n = y_true.size
    if taille_bloc > n:
        raise ValueError(f"taille de bloc {taille_bloc} superieure a la serie ({n})")
    if taille_bloc < 1:
        raise ValueError("la taille de bloc doit valoir au moins 1")

    rng = np.random.default_rng(seed)
    n_blocs = int(np.ceil(n / taille_bloc))
    departs_possibles = n - taille_bloc + 1

    valeurs = []
    for _ in range(n_boot):
        departs = rng.integers(0, departs_possibles, size=n_blocs)
        idx = np.concatenate([np.arange(d, d + taille_bloc) for d in departs])[:n]
        try:
            valeurs.append(statistique(y_true[idx], y_pred[idx]))
        except (ValueError, ZeroDivisionError):
            continue
    if len(valeurs) < n_boot // 2:
        raise RuntimeError("trop de reechantillons degeneres")

    bas = float(np.percentile(valeurs, 100 * alpha / 2))
    haut = float(np.percentile(valeurs, 100 * (1 - alpha / 2)))
    return (bas, haut)
