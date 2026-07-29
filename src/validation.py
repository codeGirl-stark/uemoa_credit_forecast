"""Protocole d'evaluation : metriques, origine glissante, tests de significativite."""

import numpy as np
import pandas as pd
from scipy import stats

# ── Metriques ─────────────────────────────────────────────────────────────────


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
    y_true, y_pred = _paire_valide(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _paire_valide(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred) -> float:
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
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R2": r2(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train),
    }
