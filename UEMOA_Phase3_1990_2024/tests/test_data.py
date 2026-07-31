import pandas as pd
import pytest

from src.data import (
    CEMAC,
    FLOTTANT,
    PANEL_ETENDU,
    UEMOA,
    add_lags,
    regime_de_change,
    split_temporal,
)


def _panel_jouet():
    lignes = []
    for iso3 in ["BEN", "SEN"]:
        for annee in range(2000, 2006):
            lignes.append({"iso3": iso3, "annee": annee, "credit_prive_pib": float(annee - 2000)})
    return pd.DataFrame(lignes)


def test_les_trois_groupes_forment_le_panel_etendu():
    assert len(UEMOA) == 8
    assert len(CEMAC) == 6
    assert len(FLOTTANT) == 7
    assert PANEL_ETENDU == UEMOA + CEMAC + FLOTTANT
    assert len(set(PANEL_ETENDU)) == 21


def test_regime_de_change_classe_chaque_pays():
    assert regime_de_change("BEN") == "UEMOA"
    assert regime_de_change("CMR") == "CEMAC"
    assert regime_de_change("GHA") == "flottant"
    with pytest.raises(KeyError):
        regime_de_change("FRA")


def test_add_lags_decale_a_l_interieur_de_chaque_pays():
    df = add_lags(_panel_jouet(), ["credit_prive_pib"], lags=(1,))
    ben = df[df["iso3"] == "BEN"].sort_values("annee")
    # La premiere annee de chaque pays n'a pas de retard.
    assert pd.isna(ben.iloc[0]["credit_prive_pib_L1"])
    assert ben.iloc[1]["credit_prive_pib_L1"] == 0.0
    assert ben.iloc[2]["credit_prive_pib_L1"] == 1.0
    # Le retard ne traverse pas la frontiere entre pays.
    sen = df[df["iso3"] == "SEN"].sort_values("annee")
    assert pd.isna(sen.iloc[0]["credit_prive_pib_L1"])


def test_add_lags_accepte_plusieurs_retards():
    df = add_lags(_panel_jouet(), ["credit_prive_pib"], lags=(1, 2))
    assert "credit_prive_pib_L1" in df.columns
    assert "credit_prive_pib_L2" in df.columns


def test_split_temporal_coupe_sur_l_annee():
    train, test = split_temporal(_panel_jouet(), train_end=2002)
    assert train["annee"].max() == 2002
    assert test["annee"].min() == 2003
    assert len(train) + len(test) == 12
