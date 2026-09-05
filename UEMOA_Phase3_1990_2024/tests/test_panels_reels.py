"""Verifications sur les panels effectivement produits par la collecte.

Ces tests sont ignores tant que la collecte n'a pas ete lancee.
"""

import pytest

from src.data import UEMOA, load_panel

CIBLE = "credit_prive_pib"


@pytest.fixture(scope="module")
def etendu():
    try:
        return load_panel("etendu")
    except FileNotFoundError:
        pytest.skip("panel etendu absent : lancer collects/collect_phase3.py")


@pytest.fixture(scope="module")
def uemoa():
    try:
        return load_panel("uemoa")
    except FileNotFoundError:
        pytest.skip("panel UEMOA absent : lancer collects/collect_phase3.py")


def test_le_panel_etendu_couvre_21_pays_sur_35_ans(etendu):
    assert etendu["iso3"].nunique() == 21
    assert etendu["annee"].min() == 1990
    assert etendu["annee"].max() == 2024
    assert len(etendu) == 21 * 35


def test_le_panel_uemoa_couvre_8_pays_sur_35_ans(uemoa):
    assert sorted(uemoa["iso3"].unique()) == sorted(UEMOA)
    assert len(uemoa) == 8 * 35


def test_le_panel_uemoa_est_un_sous_ensemble_strict_de_l_etendu(etendu, uemoa):
    assert set(uemoa.columns) == set(etendu.columns)
    filtre = etendu[etendu["iso3"].isin(UEMOA)].reset_index(drop=True)
    assert len(filtre) == len(uemoa)


def test_la_cible_est_suffisamment_complete(etendu, uemoa):
    assert etendu[CIBLE].notna().mean() > 0.90
    assert uemoa[CIBLE].notna().mean() > 0.95


def test_la_cible_n_est_jamais_imputee(etendu):
    assert f"{CIBLE}_impute" not in etendu.columns


def test_les_wgi_sont_absents_avant_1996(etendu):
    avant = etendu[etendu["annee"] < 1996]
    assert avant["wgi_controle_corruption"].notna().sum() == 0


def test_le_taux_directeur_est_renseigne_pour_la_zone_franc(etendu):
    zf = etendu[etendu["zone_franc"] == 1]
    assert zf["taux_directeur"].notna().all()
    flottants = etendu[etendu["zone_franc"] == 0]
    assert flottants["taux_directeur"].isna().all()


def test_la_guinee_bissau_entre_dans_l_uemoa_en_1997(etendu):
    gnb = etendu[etendu["iso3"] == "GNB"].set_index("annee")
    assert gnb.loc[1996, "membre_uemoa"] == 0
    assert gnb.loc[1997, "membre_uemoa"] == 1
    assert gnb.loc[2024, "membre_uemoa"] == 1


def test_la_devaluation_1994_ne_touche_que_la_zone_franc(etendu):
    assert etendu[(etendu["annee"] == 1993)]["post_deval_1994"].sum() == 0
    en_1994 = etendu[etendu["annee"] == 1994]
    assert en_1994["post_deval_1994"].sum() == en_1994["zone_franc"].sum()


def test_les_quatre_regimes_sont_representes(etendu):
    assert set(etendu["regime_change"].unique()) == {
        "UEMOA",
        "CEMAC",
        "flottant",
        "ancrage fixe",
    }


def test_le_regime_du_panel_suit_la_configuration_et_non_le_fichier(etendu):
    # load_panel repose les colonnes de regime : une reclassification prend
    # effet sans nouvelle collecte.
    cap_vert = etendu[etendu["iso3"] == "CPV"]
    assert set(cap_vert["regime_change"]) == {"ancrage fixe"}
    assert set(cap_vert["zone_franc"]) == {0}
