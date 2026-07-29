"""Chargement et preparation des panels de credit bancaire africain."""

from pathlib import Path

import pandas as pd

# ── Composition des panels ────────────────────────────────────────────────────

UEMOA = ["BEN", "BFA", "CIV", "GNB", "MLI", "NER", "SEN", "TGO"]
CEMAC = ["CMR", "CAF", "TCD", "COG", "GNQ", "GAB"]
FLOTTANT = ["GHA", "NGA", "GMB", "GIN", "SLE", "LBR", "CPV"]
PANEL_ETENDU = UEMOA + CEMAC + FLOTTANT

ZONE_FRANC = UEMOA + CEMAC

_REGIMES = (
    {iso3: "UEMOA" for iso3 in UEMOA}
    | {iso3: "CEMAC" for iso3 in CEMAC}
    | {iso3: "flottant" for iso3 in FLOTTANT}
)

CIBLE = "credit_prive_pib"
ANNEE_DEBUT = 1990
ANNEE_FIN = 2024

_RACINE = Path(__file__).resolve().parent.parent
_DATA = _RACINE / "data"


def regime_de_change(iso3: str) -> str:
    """Retourne le regime de change du pays. Leve KeyError si hors panel."""
    return _REGIMES[iso3]


def load_panel(scope: str = "uemoa", data_dir: Path | None = None) -> pd.DataFrame:
    """Charge un panel.

    scope : 'uemoa' pour les 8 pays, 'etendu' pour les 21.
    """
    dossier = Path(data_dir) if data_dir is not None else _DATA
    fichiers = {
        "uemoa": "panel_uemoa_1990_2024.csv",
        "etendu": "panel_afrique_1990_2024.csv",
    }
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
