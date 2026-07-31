"""Chargement et preparation des panels de credit bancaire africain."""

from pathlib import Path

import pandas as pd

from src.config import (
    ANNEE_DEBUT,
    ANNEE_FIN,
    CEMAC,
    CIBLE,
    DOSSIER_DATA,
    FICHIER_PANEL_ETENDU,
    FICHIER_PANEL_UEMOA,
    FLOTTANT,
    PANEL_ETENDU,
    REGIMES,
    UEMOA,
    ZONE_FRANC,
)

# Reexportes pour que les appelants historiques continuent de fonctionner.
__all__ = [
    "UEMOA",
    "CEMAC",
    "FLOTTANT",
    "PANEL_ETENDU",
    "ZONE_FRANC",
    "CIBLE",
    "ANNEE_DEBUT",
    "ANNEE_FIN",
    "regime_de_change",
    "load_panel",
    "add_lags",
    "split_temporal",
]


def regime_de_change(iso3: str) -> str:
    """Retourne le regime de change du pays. Leve KeyError si hors panel."""
    return REGIMES[iso3]


def load_panel(scope: str = "uemoa", data_dir: Path | None = None) -> pd.DataFrame:
    """Charge un panel.

    scope : 'uemoa' pour les 8 pays, 'etendu' pour les 21.
    """
    dossier = Path(data_dir) if data_dir is not None else DOSSIER_DATA
    fichiers = {"uemoa": FICHIER_PANEL_UEMOA, "etendu": FICHIER_PANEL_ETENDU}
    if scope not in fichiers:
        raise ValueError(f"scope inconnu : {scope!r} (attendu 'uemoa' ou 'etendu')")
    chemin = dossier / fichiers[scope]
    if not chemin.exists():
        raise FileNotFoundError(
            f"{chemin} absent. Lancer d'abord : python collects/collect_phase3.py"
        )
    df = pd.read_csv(chemin)
    return df.sort_values(["iso3", "annee"]).reset_index(drop=True)


def add_lags(
    df: pd.DataFrame,
    colonnes: list[str],
    lags: tuple[int, ...] = (1,),
    group_col: str = "iso3",
    time_col: str = "annee",
) -> pd.DataFrame:
    """Ajoute des variables retardees, sans franchir la frontiere entre pays."""
    out = df.sort_values([group_col, time_col]).copy()
    for col in colonnes:
        for k in lags:
            out[f"{col}_L{k}"] = out.groupby(group_col, observed=True)[col].shift(k)
    return out.reset_index(drop=True)


def split_temporal(
    df: pd.DataFrame, train_end: int, time_col: str = "annee"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decoupe en apprentissage (<= train_end) et test (> train_end)."""
    train = df[df[time_col] <= train_end].copy()
    test = df[df[time_col] > train_end].copy()
    return train, test
