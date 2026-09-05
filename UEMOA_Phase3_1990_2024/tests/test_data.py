import pandas as pd
import pytest

from src.data import (
    ANCRAGE_FIXE,
    CEMAC,
    FLOTTANT,
    PANEL_ETENDU,
    UEMOA,
    add_lags,
    ajouter_regime,
    decaler_exogenes,
    regime_de_change,
    split_temporal,
)


def _panel_jouet():
    lignes = []
    for iso3 in ["BEN", "SEN"]:
        for annee in range(2000, 2006):
            lignes.append({"iso3": iso3, "annee": annee, "credit_prive_pib": float(annee - 2000)})
    return pd.DataFrame(lignes)


def test_les_quatre_groupes_forment_le_panel_etendu():
    assert len(UEMOA) == 8
    assert len(CEMAC) == 6
    assert len(ANCRAGE_FIXE) == 1
    assert len(FLOTTANT) == 6
    assert PANEL_ETENDU == UEMOA + CEMAC + ANCRAGE_FIXE + FLOTTANT
    assert len(set(PANEL_ETENDU)) == 21


def test_regime_de_change_classe_chaque_pays():
    assert regime_de_change("BEN") == "UEMOA"
    assert regime_de_change("CMR") == "CEMAC"
    assert regime_de_change("GHA") == "flottant"
    with pytest.raises(KeyError):
        regime_de_change("FRA")


def test_le_cap_vert_n_est_pas_classe_parmi_les_flottants():
    # L'escudo est ancre a parite fixe sur l'euro : le classer avec les
    # changes flottants faussait le groupe temoin de l'analyse par regime.
    assert "CPV" not in FLOTTANT
    assert regime_de_change("CPV") == "ancrage fixe"


def test_ajouter_regime_recalcule_les_colonnes_du_fichier():
    df = pd.DataFrame(
        {
            "iso3": ["BEN", "CPV", "GHA"],
            "annee": [2020, 2020, 2020],
            "regime_change": ["obsolete", "flottant", "obsolete"],
            "zone_franc": [0, 1, 1],
        }
    )
    out = ajouter_regime(df)
    assert list(out["regime_change"]) == ["UEMOA", "ancrage fixe", "flottant"]
    assert list(out["zone_franc"]) == [1, 0, 0]
    assert list(out["regime_code"]) == [0, 3, 2]


def test_decaler_exogenes_produit_une_version_ex_ante():
    df = _panel_jouet()
    df["pib_croissance"] = range(len(df))
    enrichi, noms = decaler_exogenes(df, ["credit_prive_pib_L1", "pib_croissance", "annee"])
    # La variable deja retardee et l'annee, connues d'avance, ne bougent pas.
    assert noms == ["credit_prive_pib_L1", "pib_croissance_L1", "annee"]
    ben = enrichi[enrichi["iso3"] == "BEN"].sort_values("annee")
    assert pd.isna(ben.iloc[0]["pib_croissance_L1"])
    assert ben.iloc[1]["pib_croissance_L1"] == ben.iloc[0]["pib_croissance"]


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
