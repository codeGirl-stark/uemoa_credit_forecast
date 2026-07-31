"""Tests d'integration des sources de donnees, avec appels reseau simules.

Le canevas interdit tout appel reseau reel dans les tests. Chaque source
(World Bank, FMI, WGI) est donc testee contre une reponse simulee reproduisant
la structure exacte renvoyee par l'API correspondante.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "collects"))

import collect_phase3 as cp  # noqa: E402


class ReponseSimulee:
    """Imite l'objet retourne par requests.get, sans acces reseau."""

    def __init__(self, charge, status_code: int = 200):
        self._charge = charge
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"status {self.status_code}")

    def json(self):
        return self._charge


# Structure reelle de l'API World Bank : [metadonnees, observations].
REPONSE_WORLD_BANK = [
    {"page": 1, "pages": 1, "per_page": 4000, "total": 3},
    [
        {"countryiso3code": "BEN", "date": "2020", "value": 15.5},
        {"countryiso3code": "BEN", "date": "2021", "value": 15.6},
        {"countryiso3code": "SEN", "date": "2020", "value": 30.1},
    ],
]

# Structure reelle du DataMapper du FMI : dictionnaire values par indicateur.
REPONSE_IMF = {
    "values": {
        "NGDP_RPCH": {
            "BEN": {"2020": 3.8, "2021": 7.2},
            "SEN": {"2020": 1.3},
        }
    }
}


def test_get_json_retourne_la_charge_utile():
    with patch("collect_phase3.requests.get", return_value=ReponseSimulee({"ok": True})):
        assert cp._get_json("https://exemple.test", {}) == {"ok": True}


def test_get_json_reessaie_puis_abandonne():
    import requests

    with (
        patch("collect_phase3.requests.get", side_effect=requests.Timeout("delai depasse")) as faux,
        patch("collect_phase3.time.sleep"),
    ):
        resultat = cp._get_json("https://exemple.test", {}, retries=3, delai=0)
    assert resultat is None
    assert faux.call_count == 3


def test_get_json_reussit_apres_un_echec():
    import requests

    reponses = [requests.Timeout("delai depasse"), ReponseSimulee({"ok": True})]
    with (
        patch("collect_phase3.requests.get", side_effect=reponses),
        patch("collect_phase3.time.sleep"),
    ):
        assert cp._get_json("https://exemple.test", {}, retries=3, delai=0) == {"ok": True}


def test_collecte_world_bank_construit_le_panel(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "RAW", tmp_path)
    monkeypatch.setattr(cp, "WB_INDICATEURS", {"FD.AST.PRVT.GD.ZS": "credit_prive_pib"})
    with (
        patch("collect_phase3._get_json", return_value=REPONSE_WORLD_BANK),
        patch("collect_phase3.time.sleep"),
    ):
        df = cp.collect_wb()
    assert len(df) == 3
    assert set(df.columns) == {"iso3", "annee", "credit_prive_pib"}
    assert df["annee"].dtype.kind in "iu"
    assert (tmp_path / "wb_panel_africain.csv").exists()


def test_collecte_world_bank_ignore_un_indicateur_vide(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "RAW", tmp_path)
    monkeypatch.setattr(
        cp,
        "WB_INDICATEURS",
        {
            "BON.CODE": "credit_prive_pib",
            "MAUVAIS.CODE": "variable_absente",
        },
    )
    reponses = [REPONSE_WORLD_BANK, None]
    with (
        patch("collect_phase3._get_json", side_effect=reponses),
        patch("collect_phase3.time.sleep"),
    ):
        df = cp.collect_wb()
    assert "credit_prive_pib" in df.columns
    assert "variable_absente" not in df.columns


def test_collecte_fmi_lit_la_structure_datamapper(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "RAW", tmp_path)
    monkeypatch.setattr(cp, "IMF_INDICATEURS", {"NGDP_RPCH": "imf_pib_croissance"})
    with (
        patch("collect_phase3._get_json", return_value=REPONSE_IMF),
        patch("collect_phase3.time.sleep"),
    ):
        df = cp.collect_imf()
    assert len(df) == 3
    assert "imf_pib_croissance" in df.columns


def test_collecte_fmi_ecarte_les_annees_hors_periode(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "RAW", tmp_path)
    monkeypatch.setattr(cp, "IMF_INDICATEURS", {"NGDP_RPCH": "imf_pib_croissance"})
    charge = {"values": {"NGDP_RPCH": {"BEN": {"1975": 1.0, "2020": 3.8, "2050": 9.9}}}}
    with patch("collect_phase3._get_json", return_value=charge), patch("collect_phase3.time.sleep"):
        df = cp.collect_imf()
    assert list(df["annee"]) == [2020]


def test_collecte_wgi_bascule_sur_le_repli_si_endpoint_muet(tmp_path, monkeypatch):
    """Verifie le repli lorsque l'endpoint de gouvernance ne repond pas.

    L'endpoint source=3 de la Banque mondiale etait indisponible lors de la
    collecte. Le script doit alors reutiliser la collecte anterieure.
    """
    monkeypatch.setattr(cp, "RAW", tmp_path)
    appels = {"repli": 0}

    def faux_repli():
        appels["repli"] += 1
        import pandas as pd

        return pd.DataFrame({"iso3": ["BEN"], "annee": [2020], "wgi_controle_corruption": [-0.5]})

    monkeypatch.setattr(cp, "_wgi_repli_phase2", faux_repli)
    with patch("collect_phase3._get_json", return_value=None):
        df = cp.collect_wgi()
    assert appels["repli"] == 1
    assert "wgi_controle_corruption" in df.columns


def test_le_cache_evite_un_nouvel_appel_reseau(tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.setattr(cp, "RAW", tmp_path)
    pd.DataFrame({"iso3": ["BEN"], "annee": [2020], "credit_prive_pib": [15.5]}).to_csv(
        tmp_path / "wb_panel_africain.csv", index=False
    )
    with patch("collect_phase3._get_json") as faux:
        df = cp.collect_wb()
    faux.assert_not_called()
    assert len(df) == 1


def test_construction_du_squelette_couvre_toute_la_grille():
    squelette = cp.construire_squelette()
    n_annees = cp.ANNEE_FIN - cp.ANNEE_DEBUT + 1
    assert len(squelette) == len(cp.PAYS) * n_annees
    assert squelette["iso3"].nunique() == 21


def test_variables_construites_respectent_les_regles_de_zone():
    import pandas as pd

    grille = pd.DataFrame(
        [
            {"iso3": "BEN", "annee": 1993},
            {"iso3": "BEN", "annee": 1994},
            {"iso3": "GNB", "annee": 1996},
            {"iso3": "GNB", "annee": 1997},
            {"iso3": "GHA", "annee": 1994},
            {"iso3": "CMR", "annee": 1994},
        ]
    )
    d = cp.ajouter_variables_construites(grille).set_index(["iso3", "annee"])

    # La devaluation ne concerne que la zone franc, a partir de 1994.
    assert d.loc[("BEN", 1993), "post_deval_1994"] == 0
    assert d.loc[("BEN", 1994), "post_deval_1994"] == 1
    assert d.loc[("CMR", 1994), "post_deval_1994"] == 1
    assert d.loc[("GHA", 1994), "post_deval_1994"] == 0

    # La Guinee-Bissau rejoint l'union en 1997.
    assert d.loc[("GNB", 1996), "membre_uemoa"] == 0
    assert d.loc[("GNB", 1997), "membre_uemoa"] == 1

    # Le taux directeur n'existe que pour les zones a monnaie commune.
    assert pd.notna(d.loc[("BEN", 1994), "taux_directeur"])
    assert pd.notna(d.loc[("CMR", 1994), "taux_directeur"])
    assert pd.isna(d.loc[("GHA", 1994), "taux_directeur"])


def test_imputation_refuse_de_toucher_a_la_cible(monkeypatch):
    import pandas as pd

    monkeypatch.setattr(cp, "A_IMPUTER", [cp.CIBLE])
    grille = pd.DataFrame(
        {"iso3": ["BEN"] * 3, "annee": [1990, 1991, 1992], cp.CIBLE: [10.0, None, 12.0]}
    )
    with pytest.raises(AssertionError):
        cp.imputer(grille)


def test_imputation_comble_les_trous_sans_extrapoler():
    import pandas as pd

    grille = pd.DataFrame(
        {
            "iso3": ["BEN"] * 5,
            "annee": [1990, 1991, 1992, 1993, 1994],
            "fbcf_pib": [None, 10.0, None, 14.0, None],
        }
    )
    d = cp.imputer(grille)
    assert pd.isna(d.loc[0, "fbcf_pib"])  # borne de debut, non extrapolee
    assert d.loc[2, "fbcf_pib"] == pytest.approx(12.0)  # trou interne comble
    assert pd.isna(d.loc[4, "fbcf_pib"])  # borne de fin, non extrapolee
    assert d.loc[2, "fbcf_pib_impute"] == 1
    assert d.loc[1, "fbcf_pib_impute"] == 0
