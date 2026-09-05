"""Chargement et preparation des panels de credit bancaire africain."""

from pathlib import Path

import pandas as pd

from src.config import (
    ANCRAGE_FIXE,
    ANNEE_DEBUT,
    ANNEE_FIN,
    CEMAC,
    CIBLE,
    CODE_REGIME,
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
    "ANCRAGE_FIXE",
    "PANEL_ETENDU",
    "ZONE_FRANC",
    "CIBLE",
    "ANNEE_DEBUT",
    "ANNEE_FIN",
    "regime_de_change",
    "ajouter_regime",
    "load_panel",
    "add_lags",
    "decaler_exogenes",
    "split_temporal",
]


def regime_de_change(iso3: str) -> str:
    """Retourne le regime de change du pays. Leve KeyError si hors panel."""
    return REGIMES[iso3]


def ajouter_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute ou rafraichit les colonnes de regime de change.

    Les panels enregistres sur disque portent le classement en vigueur au
    moment de la collecte. Cette fonction le realigne sur `config.REGIMES`,
    ce qui evite qu'une reclassification exige une nouvelle collecte.

    Args:
        df: Panel comportant au moins la colonne iso3.

    Returns:
        Une copie du panel avec les colonnes regime_change, regime_code et
        zone_franc mises a jour.
    """
    out = df.copy()
    out["regime_change"] = out["iso3"].map(REGIMES)
    out["regime_code"] = out["regime_change"].map(CODE_REGIME)
    out["zone_franc"] = out["regime_change"].isin(["UEMOA", "CEMAC"]).astype(int)
    return out


def load_panel(scope: str = "uemoa", data_dir: Path | None = None) -> pd.DataFrame:
    """Charge un panel.

    Les colonnes de regime de change sont recalculees a la lecture depuis
    `config.REGIMES`, et non reprises du fichier : le classement d'un pays
    releve de la specification, pas de la collecte, et doit pouvoir etre
    revise sans relancer les appels aux API.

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
    df = ajouter_regime(df)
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


def decaler_exogenes(
    df: pd.DataFrame,
    exogenes: list[str],
    group_col: str = "iso3",
    time_col: str = "annee",
) -> tuple[pd.DataFrame, list[str]]:
    """Construit la version ex ante d'une liste de variables explicatives.

    Les modeles du projet recoivent par defaut les variables explicatives
    datees de l'annee predite. C'est une prevision conditionnelle : elle
    suppose connues des grandeurs qui ne le sont pas a la date de prevision.
    Cette fonction en produit la contrepartie strictement ex ante, ou chaque
    explicative est remplacee par sa valeur de l'annee precedente.

    Les variables deja retardees et les variables deterministes, dont l'annee
    fait partie, sont laissees telles quelles : elles sont connues d'avance.

    Args:
        df: Panel a enrichir.
        exogenes: Noms des variables explicatives a decaler.
        group_col: Colonne identifiant l'individu.
        time_col: Colonne temporelle.

    Returns:
        Le couple (panel enrichi, liste des noms a utiliser en ex ante).
    """
    a_decaler = [c for c in exogenes if not c.endswith("_L1") and c != time_col]
    out = add_lags(df, a_decaler, lags=(1,), group_col=group_col, time_col=time_col)
    noms = [c if c not in a_decaler else f"{c}_L1" for c in exogenes]
    # Deux variables distinctes ne doivent pas se retrouver sous le meme nom.
    vus: set[str] = set()
    uniques = []
    for nom in noms:
        if nom not in vus:
            uniques.append(nom)
            vus.add(nom)
    return out, uniques


def split_temporal(
    df: pd.DataFrame, train_end: int, time_col: str = "annee"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decoupe en apprentissage (<= train_end) et test (> train_end)."""
    train = df[df[time_col] <= train_end].copy()
    test = df[df[time_col] > train_end].copy()
    return train, test
