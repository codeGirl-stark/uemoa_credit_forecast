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
