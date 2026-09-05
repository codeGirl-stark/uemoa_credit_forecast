import numpy as np
import pytest

from src.simulation import experience_nickell, simuler_panel_dynamique


def test_le_panel_simule_a_la_bonne_forme():
    df = simuler_panel_dynamique(N=10, T=20, rho=0.6, beta=0.5, seed=42)
    assert len(df) == 200
    assert df["iso3"].nunique() == 10
    assert df["annee"].nunique() == 20
    assert {"iso3", "annee", "credit_prive_pib", "x1"} <= set(df.columns)


def test_la_simulation_est_reproductible():
    a = simuler_panel_dynamique(N=8, T=15, rho=0.6, beta=0.5, seed=42)
    b = simuler_panel_dynamique(N=8, T=15, rho=0.6, beta=0.5, seed=42)
    assert a["credit_prive_pib"].equals(b["credit_prive_pib"])


def test_des_graines_differentes_donnent_des_series_differentes():
    a = simuler_panel_dynamique(N=8, T=15, rho=0.6, beta=0.5, seed=1)
    b = simuler_panel_dynamique(N=8, T=15, rho=0.6, beta=0.5, seed=2)
    assert not a["credit_prive_pib"].equals(b["credit_prive_pib"])


def test_une_persistance_plus_forte_donne_une_autocorrelation_plus_forte():
    faible = simuler_panel_dynamique(N=20, T=60, rho=0.2, beta=0.5, seed=42)
    forte = simuler_panel_dynamique(N=20, T=60, rho=0.9, beta=0.5, seed=42)

    def autocorr(df):
        g = df.groupby("iso3")["credit_prive_pib"]
        return np.mean([s.autocorr(1) for _, s in g])

    assert autocorr(forte) > autocorr(faible)


def test_experience_nickell_retourne_un_biais_par_longueur_et_estimateur():
    res = experience_nickell(N=8, longueurs=(15, 30), rho=0.6, n_rep=20, seed=42)
    assert set(res.columns) >= {"T", "estimateur", "rho_moyen", "biais", "ecart_type"}
    assert set(res["T"]) == {15, 30}
    assert set(res["estimateur"]) == {"Effets fixes", "Anderson-Hsiao"}


def test_le_biais_des_effets_fixes_est_negatif_et_decroit_avec_T():
    res = experience_nickell(N=15, longueurs=(10, 40), rho=0.7, n_rep=40, seed=42)
    fe = res[res["estimateur"] == "Effets fixes"].set_index("T")
    # Le biais de Nickell est negatif : la persistance est sous-estimee.
    assert fe.loc[10, "biais"] < 0
    # Il est d'ordre 1/T : plus faible en valeur absolue quand T augmente.
    assert abs(fe.loc[40, "biais"]) < abs(fe.loc[10, "biais"])


def test_experience_nickell_refuse_zero_replication():
    with pytest.raises(ValueError):
        experience_nickell(N=8, longueurs=(20,), rho=0.6, n_rep=0, seed=42)


def test_anderson_hsiao_restitue_le_rho_en_moyenne():
    """Validation de l'estimateur sur un processus de parametre connu.

    Le controle porte sur la moyenne d'un grand nombre de replications, et non
    sur un tirage unique : l'ecart-type de l'estimateur depasse 0,14 sur ce
    format de panel, si bien qu'une valeur isolee ne prouverait rien.
    """
    from src.simulation import _rho_anderson_hsiao, simuler_panel_dynamique

    rho_vrai = 0.6
    estimations = []
    for k in range(200):
        panel = simuler_panel_dynamique(N=20, T=35, rho=rho_vrai, beta=0.5, seed=42 + k)
        estimations.append(_rho_anderson_hsiao(panel))
    v = np.asarray(estimations, dtype=float)
    v = v[np.isfinite(v)]
    assert v.size >= 190
    assert abs(v.mean() - rho_vrai) < 0.05
    # L'imprecision individuelle est elle-meme un resultat a documenter.
    assert v.std(ddof=1) > 0.10
