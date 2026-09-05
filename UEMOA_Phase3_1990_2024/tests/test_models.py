import numpy as np
import pandas as pd
import pytest

from src.models import MarcheAleatoire, ModeleBase


def panel_jouet(n_pays=3, n_annees=20, seed=42):
    rng = np.random.default_rng(seed)
    lignes = []
    for i, iso3 in enumerate(["BEN", "SEN", "CIV"][:n_pays]):
        y = 10.0 + i
        for annee in range(2005, 2005 + n_annees):
            y = 0.7 * y + 3.0 + rng.normal(0, 0.5)
            lignes.append(
                {
                    "iso3": iso3,
                    "annee": annee,
                    "credit_prive_pib": y,
                    "pib_croissance": rng.normal(4, 2),
                    "inflation_ipc": rng.normal(2, 1),
                }
            )
    return pd.DataFrame(lignes)


# Tache 7 : interface et marche aleatoire


def test_modele_base_impose_fit_et_predict():
    with pytest.raises(TypeError):
        ModeleBase()


def test_marche_aleatoire_predit_la_valeur_precedente():
    df = panel_jouet()
    modele = MarcheAleatoire().fit(df[df["annee"] < 2020])
    test = df[df["annee"] == 2020]
    prevu = modele.predict(test)
    attendu = (
        df[df["annee"] == 2019]
        .set_index("iso3")
        .loc[test["iso3"].tolist(), "credit_prive_pib"]
        .to_numpy()
    )
    assert np.allclose(prevu, attendu)


def test_marche_aleatoire_a_un_nom():
    assert MarcheAleatoire().name == "Marche aleatoire"


def test_predict_retourne_une_valeur_par_ligne():
    df = panel_jouet()
    modele = MarcheAleatoire().fit(df[df["annee"] < 2020])
    test = df[df["annee"] == 2020]
    assert len(modele.predict(test)) == len(test)


def test_predict_avant_fit_leve_une_erreur():
    with pytest.raises(RuntimeError):
        MarcheAleatoire().predict(panel_jouet())


# Tache 8 : modeles a matrice de variables explicatives
from src.models import (
    FEATURES_DEFAUT,
    ElasticNetModel,
    LightGBMModel,
    RandomForestModel,
    XGBoostModel,
)

MODELES_FEATURES = [ElasticNetModel, RandomForestModel, XGBoostModel, LightGBMModel]


@pytest.mark.parametrize("classe", MODELES_FEATURES)
def test_chaque_modele_features_sajuste_et_predit(classe):
    df = panel_jouet(n_annees=30)
    features = ["credit_prive_pib_L1", "pib_croissance", "inflation_ipc"]
    df["credit_prive_pib_L1"] = df.groupby("iso3")["credit_prive_pib"].shift(1)
    df = df.dropna()
    modele = classe(features=features).fit(df[df["annee"] < 2030])
    test = df[df["annee"] == 2030]
    prevu = modele.predict(test)
    assert len(prevu) == len(test)
    assert np.all(np.isfinite(prevu))


@pytest.mark.parametrize("classe", MODELES_FEATURES)
def test_chaque_modele_features_a_un_nom_distinct(classe):
    assert isinstance(classe().name, str)
    assert len(classe().name) > 0


def test_les_noms_sont_tous_differents():
    noms = {c().name for c in MODELES_FEATURES}
    assert len(noms) == len(MODELES_FEATURES)


@pytest.mark.parametrize("classe", [RandomForestModel, XGBoostModel, LightGBMModel])
def test_les_modeles_stochastiques_sont_reproductibles(classe):
    df = panel_jouet(n_annees=30)
    df["credit_prive_pib_L1"] = df.groupby("iso3")["credit_prive_pib"].shift(1)
    df = df.dropna()
    features = ["credit_prive_pib_L1", "pib_croissance", "inflation_ipc"]
    train, test = df[df["annee"] < 2030], df[df["annee"] == 2030]
    a = classe(features=features).fit(train).predict(test)
    b = classe(features=features).fit(train).predict(test)
    assert np.allclose(a, b)


def test_features_par_defaut_contient_le_retard_de_la_cible():
    assert "credit_prive_pib_L1" in FEATURES_DEFAUT


def test_modele_features_refuse_une_colonne_absente():
    df = panel_jouet()
    with pytest.raises(KeyError):
        RandomForestModel(features=["colonne_inexistante"]).fit(df)


# Tache 9 : modeles econometriques univaries
from src.models import ArdlModel, ArimaModel


def test_arima_sajuste_et_predit_sur_un_pays():
    df = panel_jouet(n_annees=30)
    modele = ArimaModel(pays_cible="BEN").fit(df[df["annee"] < 2030])
    test = df[(df["annee"] == 2030) & (df["iso3"] == "BEN")]
    prevu = modele.predict(test)
    assert len(prevu) == 1
    assert np.isfinite(prevu[0])


def test_arima_ignore_les_lignes_hors_pays_cible():
    df = panel_jouet(n_annees=30)
    modele = ArimaModel(pays_cible="BEN").fit(df[df["annee"] < 2030])
    test = df[df["annee"] == 2030]  # trois pays
    prevu = modele.predict(test)
    assert len(prevu) == len(test)
    # Les pays hors cible recoivent NaN : ils seront ecartes par les metriques.
    hors_cible = prevu[(test["iso3"] != "BEN").to_numpy()]
    assert np.all(np.isnan(hors_cible))


def test_ardl_sajuste_et_predit():
    df = panel_jouet(n_annees=35)
    modele = ArdlModel(pays_cible="BEN", exog=["pib_croissance", "inflation_ipc"]).fit(
        df[df["annee"] < 2039]
    )
    test = df[(df["annee"] == 2039) & (df["iso3"] == "BEN")]
    prevu = modele.predict(test)
    assert len(prevu) == 1
    assert np.isfinite(prevu[0])


def test_ardl_refuse_un_echantillon_trop_court():
    df = panel_jouet(n_annees=6)
    with pytest.raises(ValueError):
        ArdlModel(pays_cible="BEN", exog=["pib_croissance"]).fit(df)


def test_les_modeles_univaries_ont_des_noms_distincts():
    assert ArimaModel().name != ArdlModel().name


# Tache 10 : modeles de panel
from src.models import AndersonHsiaoModel, PanelFEModel


def test_panel_fe_sajuste_et_predit_sur_tous_les_pays():
    df = panel_jouet(n_annees=30)
    df["credit_prive_pib_L1"] = df.groupby("iso3")["credit_prive_pib"].shift(1)
    df = df.dropna()
    modele = PanelFEModel(exog=["credit_prive_pib_L1", "pib_croissance"])
    modele.fit(df[df["annee"] < 2030])
    test = df[df["annee"] == 2030]
    prevu = modele.predict(test)
    assert len(prevu) == len(test)
    assert np.all(np.isfinite(prevu))


def test_panel_fe_predit_au_bon_niveau_pas_en_ecart_a_la_moyenne():
    # Verifie que l'effet individuel est bien reintegre : les previsions
    # doivent etre du meme ordre de grandeur que la cible, pas centrees sur zero.
    df = panel_jouet(n_annees=30)
    df["credit_prive_pib_L1"] = df.groupby("iso3")["credit_prive_pib"].shift(1)
    df = df.dropna()
    modele = PanelFEModel(exog=["credit_prive_pib_L1", "pib_croissance"])
    modele.fit(df[df["annee"] < 2030])
    test = df[df["annee"] == 2030]
    prevu = modele.predict(test)
    assert abs(prevu.mean() - test["credit_prive_pib"].mean()) < 3.0


def test_anderson_hsiao_sajuste_et_predit():
    df = panel_jouet(n_pays=3, n_annees=35)
    modele = AndersonHsiaoModel(exog=["pib_croissance", "inflation_ipc"])
    modele.fit(df[df["annee"] < 2039])
    test = df[df["annee"] == 2039]
    prevu = modele.predict(test)
    assert len(prevu) == len(test)
    assert np.all(np.isfinite(prevu))


def test_anderson_hsiao_expose_le_coefficient_de_persistance():
    df = panel_jouet(n_pays=3, n_annees=35)
    modele = AndersonHsiaoModel(exog=["pib_croissance"]).fit(df)
    assert isinstance(modele.rho, float)
    assert np.isfinite(modele.rho)


def test_anderson_hsiao_refuse_un_panel_trop_court():
    df = panel_jouet(n_pays=2, n_annees=5)
    with pytest.raises(ValueError):
        AndersonHsiaoModel(exog=["pib_croissance"]).fit(df)


# Prevision de l'ARDL


def _panel_ardl():
    """Panel ou la cible depend fortement de l'exogene contemporaine."""
    rng = np.random.default_rng(7)
    lignes = []
    y = 10.0
    for annee in range(1990, 2020):
        x = float(rng.normal(5, 3))
        y = 0.5 * y + 2.0 * x + rng.normal(0, 0.1)
        lignes.append({"iso3": "BEN", "annee": annee, "credit_prive_pib": y, "pib_croissance": x})
    return pd.DataFrame(lignes)


def test_ardl_distingue_le_terme_contemporain_de_son_retard():
    from src.models import ArdlModel

    train = _panel_ardl()
    modele = ArdlModel(pays_cible="BEN", exog=["pib_croissance"]).fit(train)
    noms = {n for n in modele._res.params.index if n.startswith("pib_croissance")}
    assert {"pib_croissance.L0", "pib_croissance.L1"} <= noms

    # Deux valeurs contemporaines tres differentes doivent donner deux
    # previsions differentes : confondre .L0 et .L1 les rendrait identiques.
    base = {"iso3": "BEN", "annee": 2020, "credit_prive_pib": np.nan}
    bas = modele.predict(pd.DataFrame([{**base, "pib_croissance": -10.0}]))[0]
    haut = modele.predict(pd.DataFrame([{**base, "pib_croissance": 20.0}]))[0]
    assert haut - bas > 10.0


def test_ardl_en_mode_ex_ante_ignore_l_exogene_de_l_annee_predite():
    from src.models import ArdlModel

    train = _panel_ardl()
    modele = ArdlModel(pays_cible="BEN", exog=["pib_croissance"], conditionnel=False)
    modele.fit(train)
    base = {"iso3": "BEN", "annee": 2020, "credit_prive_pib": np.nan}
    bas = modele.predict(pd.DataFrame([{**base, "pib_croissance": -10.0}]))[0]
    haut = modele.predict(pd.DataFrame([{**base, "pib_croissance": 20.0}]))[0]
    assert bas == pytest.approx(haut)


def test_predict_ne_modifie_pas_l_etat_du_modele():
    from src.models import ArdlModel

    train = _panel_ardl()
    modele = ArdlModel(pays_cible="BEN", exog=["pib_croissance"]).fit(train)
    test = pd.DataFrame(
        [
            {"iso3": "BEN", "annee": 2020, "credit_prive_pib": np.nan, "pib_croissance": 6.0},
            {"iso3": "BEN", "annee": 2021, "credit_prive_pib": np.nan, "pib_croissance": 4.0},
        ]
    )
    premier = modele.predict(test)
    second = modele.predict(test)
    np.testing.assert_allclose(premier, second)
