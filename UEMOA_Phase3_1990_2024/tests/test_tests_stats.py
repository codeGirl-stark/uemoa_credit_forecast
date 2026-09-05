"""Tests du module des tests statistiques de panel."""

import numpy as np
import pandas as pd
import pytest

from src.tests_stats import (
    chow,
    im_pesaran_shin,
    maxlag_adf,
    pesaran_cd,
    tests_racine_unitaire,
)


def _panel(series: dict[str, np.ndarray], annee_debut: int = 1990) -> pd.DataFrame:
    lignes = []
    for iso3, valeurs in series.items():
        for k, v in enumerate(valeurs):
            lignes.append({"iso3": iso3, "annee": annee_debut + k, "credit_prive_pib": float(v)})
    return pd.DataFrame(lignes)


def _marches(n_pays: int, T: int, seed: int = 0, choc_commun: float = 0.0):
    rng = np.random.default_rng(seed)
    commun = rng.standard_normal(T) * choc_commun
    return {f"P{i:02d}": np.cumsum(rng.standard_normal(T) + commun) for i in range(n_pays)}


# Nombre de retards


def test_maxlag_reste_modeste_sur_serie_courte():
    # La regle par defaut de statsmodels demanderait neuf retards sur T=35,
    # ce qui ne laisse pas assez de degres de liberte.
    assert maxlag_adf(35) == 3
    assert maxlag_adf(20) == 2
    assert maxlag_adf(100) == 4


def test_maxlag_refuse_une_serie_trop_courte():
    with pytest.raises(ValueError, match="trop courte"):
        maxlag_adf(3)


# Racine unitaire


def test_une_marche_aleatoire_est_classee_i1():
    resultat = tests_racine_unitaire(_panel(_marches(4, 60, seed=1)))
    assert (resultat["ordre"] == "I(1)").sum() >= 3


def test_un_bruit_blanc_est_classe_i0():
    rng = np.random.default_rng(2)
    resultat = tests_racine_unitaire(_panel({f"P{i}": rng.standard_normal(60) for i in range(4)}))
    assert (resultat["ordre"] == "I(0)").all()


def test_les_series_trop_courtes_sont_ecartees():
    resultat = tests_racine_unitaire(_panel({"AAA": np.arange(5.0)}))
    assert resultat.empty


# Im, Pesaran et Shin


def test_les_moments_simules_sont_conformes_a_la_litterature():
    # Im, Pesaran et Shin donnent une esperance voisine de -1,5 pour le modele
    # a constante. Une valeur tres eloignee signalerait une erreur d'echelle,
    # par exemple une variance prise pour un ecart-type.
    from src.tests_stats import _moments_ips

    moyenne, ecart = _moments_ips(35, "c", 400, seed=42)
    assert -1.8 < moyenne < -1.3
    assert 0.7 < ecart < 1.4


def test_ips_ne_rejette_pas_sur_des_marches_aleatoires():
    resultat = im_pesaran_shin(_panel(_marches(8, 40, seed=3)), n_sim=300)
    assert resultat["N"] == 8
    assert resultat["p_value"] > 0.05


def test_ips_rejette_sur_des_series_stationnaires():
    rng = np.random.default_rng(4)
    stationnaires = {f"P{i}": rng.standard_normal(40) for i in range(8)}
    resultat = im_pesaran_shin(_panel(stationnaires), n_sim=300)
    assert resultat["p_value"] < 0.05


def test_le_cache_evite_de_resimuler_la_meme_longueur():
    cache: dict = {}
    panel = _panel(_marches(4, 30, seed=5))
    im_pesaran_shin(panel, n_sim=200, cache=cache)
    assert len(cache) == 1
    im_pesaran_shin(panel, n_sim=200, cache=cache)
    assert len(cache) == 1


# Dependance transversale


def test_cd_ne_rejette_pas_sur_des_series_independantes():
    resultat = pesaran_cd(_panel(_marches(10, 40, seed=6)))
    assert resultat["p_value"] > 0.05


def test_cd_rejette_en_presence_d_un_choc_commun():
    rng = np.random.default_rng(7)
    commun = rng.standard_normal(40)
    series = {f"P{i:02d}": np.cumsum(commun * 3 + rng.standard_normal(40)) for i in range(10)}
    resultat = pesaran_cd(_panel(series))
    assert resultat["p_value"] < 0.05
    assert resultat["rho_moyen"] > 0


def test_le_test_sur_niveaux_rejette_meme_sans_dependance():
    # Deux marches aleatoires independantes sont fortement correlees en niveau :
    # c'est precisement pourquoi le test doit porter sur des residus.
    panel = _panel(_marches(10, 40, seed=8))
    sur_niveaux = pesaran_cd(panel, sur_residus=False)
    sur_residus = pesaran_cd(panel, sur_residus=True)
    assert abs(sur_niveaux["CD"]) > abs(sur_residus["CD"])


# Rupture structurelle


def test_chow_detecte_une_rupture_construite():
    rng = np.random.default_rng(11)
    valeurs = np.concatenate([np.zeros(10), np.full(20, 10.0)]) + rng.normal(scale=0.3, size=30)
    resultat, ecartes = chow(_panel({"AAA": valeurs}), annee_rupture=2000)
    assert ecartes == []
    assert bool(resultat.iloc[0]["rupture"]) is True


def test_chow_ecarte_une_serie_parfaitement_ajustee():
    # Deux paliers exacts donnent des residus nuls de part et d'autre : la
    # statistique n'est pas definie et le pays doit etre ecarte, pas compte
    # comme une rupture.
    valeurs = np.concatenate([np.zeros(10), np.full(20, 10.0)])
    resultat, ecartes = chow(_panel({"AAA": valeurs}), annee_rupture=2000)
    assert ecartes == ["AAA"]
    assert resultat.empty


def test_chow_ne_detecte_rien_sur_une_serie_homogene():
    rng = np.random.default_rng(9)
    resultat, _ = chow(_panel({"AAA": rng.standard_normal(30)}), annee_rupture=2000)
    assert bool(resultat.iloc[0]["rupture"]) is False


def test_chow_rapporte_les_effectifs_de_chaque_sous_periode():
    resultat, _ = chow(_panel({"AAA": np.arange(35.0)}), annee_rupture=1994)
    ligne = resultat.iloc[0]
    assert ligne["n_avant"] == 4
    assert ligne["n_apres"] == 31


def test_chow_ecarte_les_pays_sans_observations_avant_la_rupture():
    panel = _panel({"AAA": np.arange(30.0)}, annee_debut=1994)
    resultat, ecartes = chow(panel, annee_rupture=1994)
    assert ecartes == ["AAA"]
    assert resultat.empty
