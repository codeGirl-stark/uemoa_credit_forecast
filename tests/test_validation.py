import numpy as np
import pandas as pd
import pytest

from src.validation import rmse, mae, r2, mape, mase, toutes_metriques


def test_rmse_nul_sur_prevision_parfaite():
    y = np.array([1.0, 2.0, 3.0])
    assert rmse(y, y) == pytest.approx(0.0)


def test_rmse_penalise_plus_les_grosses_erreurs_que_mae():
    y = np.array([0.0, 0.0, 0.0])
    p = np.array([0.0, 0.0, 3.0])
    assert rmse(y, p) > mae(y, p)


def test_r2_vaut_un_sur_prevision_parfaite():
    y = np.array([1.0, 5.0, 3.0, 9.0])
    assert r2(y, y) == pytest.approx(1.0)


def test_r2_negatif_si_pire_que_la_moyenne():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([10.0, 10.0, 10.0])
    assert r2(y, p) < 0


def test_mape_en_pourcentage():
    y = np.array([100.0, 200.0])
    p = np.array([110.0, 180.0])
    # erreurs relatives : 10% et 10%
    assert mape(y, p) == pytest.approx(10.0)


def test_mase_vaut_un_quand_le_modele_egale_la_naive():
    # Serie d'apprentissage a increments unitaires : echelle naive = 1.
    y_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_true = np.array([6.0, 7.0])
    y_pred = np.array([5.0, 6.0])  # prevision naive : valeur precedente
    assert mase(y_true, y_pred, y_train) == pytest.approx(1.0)


def test_mase_inferieur_a_un_si_meilleur_que_la_naive():
    y_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_true = np.array([6.0, 7.0])
    y_pred = np.array([5.9, 7.1])
    assert mase(y_true, y_pred, y_train) < 1.0


def test_toutes_metriques_retourne_les_cinq_cles():
    y_train = np.arange(1.0, 11.0)
    y = np.array([11.0, 12.0])
    p = np.array([10.5, 12.5])
    res = toutes_metriques(y, p, y_train)
    assert set(res) == {"RMSE", "MAE", "R2", "MAPE", "MASE"}


def test_les_metriques_ignorent_les_valeurs_manquantes():
    y = np.array([1.0, np.nan, 3.0])
    p = np.array([1.0, 99.0, 3.0])
    assert rmse(y, p) == pytest.approx(0.0)


# ── Tache 4 : origine glissante ───────────────────────────────────────────────

from src.validation import origines_glissantes, ORIGINE_INITIALE


def test_quinze_origines_de_2010_a_2024():
    origines = list(origines_glissantes(2010, 2024))
    assert len(origines) == 15
    assert origines[0] == (2009, 2010)
    assert origines[-1] == (2023, 2024)


def test_chaque_origine_apprend_strictement_avant_de_predire():
    for fin_train, annee_test in origines_glissantes(2010, 2024):
        assert fin_train < annee_test


def test_la_fenetre_est_extensible_pas_glissante():
    origines = list(origines_glissantes(2010, 2024))
    fins = [f for f, _ in origines]
    assert fins == list(range(2009, 2024))


def test_origine_initiale_par_defaut_est_2010():
    assert ORIGINE_INITIALE == 2010


def test_origines_glissantes_refuse_un_intervalle_vide():
    with pytest.raises(ValueError):
        list(origines_glissantes(2024, 2010))


# ── Tache 5 : Diebold-Mariano ─────────────────────────────────────────────────

from src.validation import diebold_mariano


def test_diebold_mariano_detecte_un_modele_nettement_meilleur():
    rng = np.random.default_rng(42)
    e_bon = rng.normal(0, 1, 200)
    e_mauvais = rng.normal(0, 4, 200)
    stat, p = diebold_mariano(e_bon, e_mauvais)
    assert stat < 0
    assert p < 0.01


def test_diebold_mariano_ne_conclut_pas_sur_deux_modeles_equivalents():
    rng = np.random.default_rng(7)
    e1 = rng.normal(0, 1, 200)
    e2 = rng.normal(0, 1, 200)
    _, p = diebold_mariano(e1, e2)
    assert p > 0.05


def test_diebold_mariano_est_antisymetrique():
    rng = np.random.default_rng(3)
    e1 = rng.normal(0, 1, 150)
    e2 = rng.normal(0, 2, 150)
    s12, p12 = diebold_mariano(e1, e2)
    s21, p21 = diebold_mariano(e2, e1)
    assert s12 == pytest.approx(-s21)
    assert p12 == pytest.approx(p21)


def test_diebold_mariano_refuse_des_longueurs_differentes():
    with pytest.raises(ValueError):
        diebold_mariano(np.zeros(10), np.zeros(11))


def test_diebold_mariano_sur_erreurs_identiques_retourne_nan():
    e = np.array([1.0, -2.0, 3.0, -1.0])
    stat, p = diebold_mariano(e, e)
    assert np.isnan(stat)
    assert np.isnan(p)


# ── Tache 6 : bootstrap par blocs ─────────────────────────────────────────────

from src.validation import bootstrap_blocs_ic


def test_ic_bootstrap_encadre_la_valeur_ponctuelle():
    rng = np.random.default_rng(42)
    y = rng.normal(10, 2, 120)
    p = y + rng.normal(0, 1, 120)
    valeur = rmse(y, p)
    bas, haut = bootstrap_blocs_ic(y, p, rmse, taille_bloc=8, n_boot=400, seed=42)
    assert bas < valeur < haut


def test_ic_bootstrap_est_reproductible():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 80)
    p = y + rng.normal(0, 0.5, 80)
    a = bootstrap_blocs_ic(y, p, rmse, taille_bloc=5, n_boot=200, seed=42)
    b = bootstrap_blocs_ic(y, p, rmse, taille_bloc=5, n_boot=200, seed=42)
    assert a == b


def test_ic_plus_large_quand_le_bruit_augmente():
    rng = np.random.default_rng(5)
    y = rng.normal(0, 1, 150)
    faible = bootstrap_blocs_ic(y, y + rng.normal(0, 0.2, 150), rmse,
                                taille_bloc=10, n_boot=300, seed=42)
    fort = bootstrap_blocs_ic(y, y + rng.normal(0, 3.0, 150), rmse,
                              taille_bloc=10, n_boot=300, seed=42)
    assert (fort[1] - fort[0]) > (faible[1] - faible[0])


def test_bootstrap_refuse_un_bloc_plus_grand_que_la_serie():
    y = np.arange(10.0)
    with pytest.raises(ValueError):
        bootstrap_blocs_ic(y, y, rmse, taille_bloc=20, n_boot=10, seed=42)
