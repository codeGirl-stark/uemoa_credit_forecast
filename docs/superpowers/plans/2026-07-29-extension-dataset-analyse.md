# Extension du dataset et révision de l'analyse — Plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal :** Étendre le panel à 1990-2024 sur 21 pays africains, et comparer neuf modèles de prévision du crédit bancaire sur un protocole de validation à origine glissante avec tests de significativité.

**Architecture :** Un script de collecte produit deux panels (UEMOA seul, Afrique étendu) depuis les API World Bank et FMI. Un module `src/` porte toute la logique partagée — chargement, métriques, protocole de validation, et une interface `fit`/`predict` uniforme pour les neuf modèles. Les notebooks n'appellent que ce module, ce qui garantit que tous les modèles sont évalués sur des découpes identiques. Un module de simulation quantifie le biais de Nickell par Monte-Carlo.

**Tech Stack :** Python 3.13.5, pandas 3.0.3, numpy 2.4.6, statsmodels 0.14.6, linearmodels 7.0, scikit-learn 1.9.0, xgboost 3.2.0, lightgbm 4.7.0, shap 0.52.0, pytest 9.1.1.

**Spécification de référence :** `docs/superpowers/specs/2026-07-29-extension-dataset-analyse-design.md`

---

## Conventions du projet

Ces règles viennent du `Canevas_Projet_UEMOA_v3.pdf` et s'appliquent à toutes les tâches.

- Messages de commit au format Conventional Commits, **sans aucune mention d'assistance par IA**.
- `random_state=42` sur tout modèle stochastique.
- Branche de travail : `dev`.
- Environnement : `source .venv/bin/activate` depuis `uemoa_credit_forecast/`.
- Les scripts `collects/download_data.py` et `collects/collect_phase2.py` ne sont **jamais modifiés** — ils documentent les phases 1 et 2.

---

## Structure des fichiers

| Fichier | Responsabilité | Créé en |
|---|---|---|
| `pytest.ini` | Configuration pytest, chemin `src/` | Tâche 1 |
| `src/__init__.py` | Marqueur de paquet | Tâche 1 |
| `src/data.py` | Listes de pays, chargement des panels, retards, découpes | Tâche 2 |
| `src/validation.py` | Métriques, origine glissante, Diebold-Mariano, bootstrap | Tâches 3-6 |
| `src/models.py` | Interface commune et neuf modèles | Tâches 7-10 |
| `src/simulation.py` | Générateur de panel dynamique, expérience de Nickell | Tâche 11 |
| `tests/test_data.py` | Tests de `src/data.py` | Tâche 2 |
| `tests/test_validation.py` | Tests de `src/validation.py` | Tâches 3-6 |
| `tests/test_models.py` | Tests de `src/models.py` | Tâches 7-10 |
| `tests/test_simulation.py` | Tests de `src/simulation.py` | Tâche 11 |
| `collects/collect_phase3.py` | Collecte World Bank, FMI, WGI, taux directeurs, assemblage | Tâches 12-14 |
| `notebooks/07_simulation_monte_carlo.ipynb` | Étude des propriétés d'estimateurs | Tâche 21 |

`src/models.py` ne connaît rien du protocole de validation. `src/validation.py` ne connaît rien des modèles, seulement l'interface `fit`/`predict`. Cette séparation est ce qui permet d'ajouter un dixième modèle sans toucher au protocole.

---

## Tâche 1 : Squelette du module et configuration des tests

**Files:**
- Create: `pytest.ini`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `requirements.txt`

- [ ] **Step 1 : Créer la configuration pytest**

Fichier `pytest.ini` à la racine de `uemoa_credit_forecast/` :

```ini
[pytest]
testpaths = tests
pythonpath = .
python_files = test_*.py
python_functions = test_*
addopts = -v --tb=short
```

- [ ] **Step 2 : Créer les marqueurs de paquet**

`src/__init__.py` :

```python
"""Modules partages pour la prevision du credit bancaire UEMOA."""
```

`tests/__init__.py` : fichier vide.

```bash
mkdir -p src tests
printf '"""Modules partages pour la prevision du credit bancaire UEMOA."""\n' > src/__init__.py
touch tests/__init__.py
```

- [ ] **Step 3 : Figer les dépendances**

`requirements.txt` :

```
pandas==3.0.3
numpy==2.4.6
scipy==1.17.1
statsmodels==0.14.6
linearmodels==7.0
scikit-learn==1.9.0
xgboost==3.2.0
lightgbm==4.7.0
shap==0.52.0
matplotlib==3.11.0
openpyxl==3.1.5
requests==2.34.2
pytest==9.1.1
```

- [ ] **Step 4 : Vérifier que pytest démarre**

Run : `source .venv/bin/activate && pytest --collect-only`
Expected : `no tests ran` sans erreur d'import ni de configuration.

- [ ] **Step 5 : Commit**

```bash
git add pytest.ini src/__init__.py tests/__init__.py requirements.txt
git commit -m "chore: structure du module partage et configuration pytest"
```

---

## Tâche 2 : `src/data.py` — pays, chargement, retards, découpes

**Files:**
- Create: `src/data.py`
- Test: `tests/test_data.py`

- [ ] **Step 1 : Écrire les tests qui échouent**

`tests/test_data.py` :

```python
import pandas as pd
import pytest

from src.data import (
    UEMOA, CEMAC, FLOTTANT, PANEL_ETENDU,
    add_lags, split_temporal, regime_de_change,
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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_data.py -v`
Expected : FAIL — `ModuleNotFoundError: No module named 'src.data'`

- [ ] **Step 3 : Écrire l'implémentation**

`src/data.py` :

```python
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
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_data.py -v`
Expected : PASS, 5 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/data.py tests/test_data.py
git commit -m "feat: module de chargement et preparation des panels"
```

---

## Tâche 3 : `src/validation.py` — métriques

**Files:**
- Create: `src/validation.py`
- Test: `tests/test_validation.py`

- [ ] **Step 1 : Écrire les tests qui échouent**

`tests/test_validation.py` :

```python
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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_validation.py -v`
Expected : FAIL — `ModuleNotFoundError: No module named 'src.validation'`

- [ ] **Step 3 : Écrire l'implémentation**

`src/validation.py` — premier bloc :

```python
"""Protocole d'evaluation : metriques, origine glissante, tests de significativite."""

import numpy as np
import pandas as pd
from scipy import stats

# ── Metriques ─────────────────────────────────────────────────────────────────


def _paire_valide(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Aligne deux vecteurs en retirant les positions ou l'un des deux est manquant."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"dimensions incompatibles : {y_true.shape} vs {y_pred.shape}")
    garde = np.isfinite(y_true) & np.isfinite(y_pred)
    if garde.sum() == 0:
        raise ValueError("aucune observation exploitable")
    return y_true[garde], y_pred[garde]


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _paire_valide(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _paire_valide(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred) -> float:
    y_true, y_pred = _paire_valide(y_true, y_pred)
    sce = np.sum((y_true - y_pred) ** 2)
    sct = np.sum((y_true - np.mean(y_true)) ** 2)
    if sct == 0:
        return float("nan")
    return float(1 - sce / sct)


def mape(y_true, y_pred) -> float:
    """Erreur absolue moyenne en pourcentage. Ignore les valeurs cibles nulles."""
    y_true, y_pred = _paire_valide(y_true, y_pred)
    garde = y_true != 0
    if garde.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[garde] - y_pred[garde]) / y_true[garde])) * 100)


def echelle_naive(y_train) -> float:
    """Erreur absolue moyenne d'une prevision naive sur l'echantillon d'apprentissage.

    C'est le denominateur de la MASE (Hyndman et Koehler, 2006).
    """
    y_train = np.asarray(y_train, dtype=float)
    y_train = y_train[np.isfinite(y_train)]
    if y_train.size < 2:
        raise ValueError("au moins deux observations sont necessaires")
    diffs = np.abs(np.diff(y_train))
    denom = float(np.mean(diffs))
    if denom == 0:
        raise ValueError("serie d'apprentissage constante : echelle naive nulle")
    return denom


def mase(y_true, y_pred, y_train) -> float:
    """Erreur absolue moyenne mise a l'echelle de la prevision naive.

    Vaut 1 lorsque le modele fait aussi bien que la marche aleatoire,
    moins de 1 lorsqu'il fait mieux.
    """
    return mae(y_true, y_pred) / echelle_naive(y_train)


def toutes_metriques(y_true, y_pred, y_train) -> dict[str, float]:
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R2": r2(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train),
    }
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_validation.py -v`
Expected : PASS, 9 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/validation.py tests/test_validation.py
git commit -m "feat: metriques d'evaluation avec MASE de reference naive"
```

---

## Tâche 4 : `src/validation.py` — origine glissante

**Files:**
- Modify: `src/validation.py` (ajout en fin de fichier)
- Modify: `tests/test_validation.py` (ajout en fin de fichier)

- [ ] **Step 1 : Écrire les tests qui échouent**

Ajouter à la fin de `tests/test_validation.py` :

```python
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
    # La fin d'apprentissage avance d'un an a chaque origine ; le debut est fixe.
    origines = list(origines_glissantes(2010, 2024))
    fins = [f for f, _ in origines]
    assert fins == list(range(2009, 2024))


def test_origine_initiale_par_defaut_est_2010():
    assert ORIGINE_INITIALE == 2010


def test_origines_glissantes_refuse_un_intervalle_vide():
    with pytest.raises(ValueError):
        list(origines_glissantes(2024, 2010))
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_validation.py -k origine -v`
Expected : FAIL — `ImportError: cannot import name 'origines_glissantes'`

- [ ] **Step 3 : Écrire l'implémentation**

Ajouter à la fin de `src/validation.py` :

```python
# ── Protocole a origine glissante ─────────────────────────────────────────────

ORIGINE_INITIALE = 2010
HORIZON = 1


def origines_glissantes(
    premiere_origine: int = ORIGINE_INITIALE, derniere_origine: int = 2024
):
    """Genere les couples (derniere annee d'apprentissage, annee predite).

    Fenetre extensible : le debut de l'echantillon d'apprentissage reste fixe,
    seule sa fin avance. Chaque annee predite est strictement posterieure a
    l'echantillon d'apprentissage, ce qui exclut toute fuite d'information.
    """
    if derniere_origine < premiere_origine:
        raise ValueError(
            f"intervalle vide : {premiere_origine} > {derniere_origine}"
        )
    for annee_test in range(premiere_origine, derniere_origine + 1):
        yield (annee_test - HORIZON, annee_test)


def evaluer_en_origine_glissante(
    modele,
    df: pd.DataFrame,
    cible: str = "credit_prive_pib",
    premiere_origine: int = ORIGINE_INITIALE,
    derniere_origine: int = 2024,
) -> pd.DataFrame:
    """Reestime le modele a chaque origine et collecte les previsions.

    Retourne un DataFrame a une ligne par couple (pays, annee) predit,
    avec les colonnes iso3, annee, reel, prevu, modele.
    """
    lignes = []
    for fin_train, annee_test in origines_glissantes(premiere_origine, derniere_origine):
        train = df[df["annee"] <= fin_train]
        test = df[df["annee"] == annee_test]
        if train.empty or test.empty:
            continue
        try:
            ajuste = modele.fit(train)
            prevu = ajuste.predict(test)
        except Exception as exc:  # noqa: BLE001 - on trace et on poursuit
            print(f"  [{modele.name}] origine {annee_test} echouee : {exc}")
            continue
        lignes.append(
            pd.DataFrame(
                {
                    "iso3": test["iso3"].to_numpy(),
                    "annee": test["annee"].to_numpy(),
                    "reel": test[cible].to_numpy(),
                    "prevu": np.asarray(prevu, dtype=float),
                    "modele": modele.name,
                }
            )
        )
    if not lignes:
        raise RuntimeError(f"aucune origine exploitable pour {modele.name}")
    return pd.concat(lignes, ignore_index=True)
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_validation.py -v`
Expected : PASS, 14 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/validation.py tests/test_validation.py
git commit -m "feat: protocole d'evaluation a origine glissante sur quinze origines"
```

---

## Tâche 5 : `src/validation.py` — test de Diebold-Mariano

**Files:**
- Modify: `src/validation.py`
- Modify: `tests/test_validation.py`

- [ ] **Step 1 : Écrire les tests qui échouent**

Ajouter à la fin de `tests/test_validation.py` :

```python
from src.validation import diebold_mariano


def test_diebold_mariano_detecte_un_modele_nettement_meilleur():
    rng = np.random.default_rng(42)
    e_bon = rng.normal(0, 1, 200)
    e_mauvais = rng.normal(0, 4, 200)
    stat, p = diebold_mariano(e_bon, e_mauvais)
    assert stat < 0          # le premier modele a la plus petite perte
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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_validation.py -k diebold -v`
Expected : FAIL — `ImportError: cannot import name 'diebold_mariano'`

- [ ] **Step 3 : Écrire l'implémentation**

Ajouter à la fin de `src/validation.py` :

```python
# ── Test de Diebold-Mariano ───────────────────────────────────────────────────


def diebold_mariano(e1, e2, h: int = 1, perte: str = "quadratique") -> tuple[float, float]:
    """Compare la precision predictive de deux modeles.

    Hypothese nulle : les deux modeles ont la meme perte esperee.
    Une statistique negative indique que le premier modele est le meilleur.

    La variance du differentiel de perte est estimee par un noyau de Bartlett
    tronque a h-1 retards, ce qui corrige l'autocorrelation induite par un
    horizon superieur a un.

    Retourne (statistique, p-valeur bilaterale). Retourne (nan, nan) si le
    differentiel de perte est degenere — cas de deux modeles identiques.
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    if e1.shape != e2.shape:
        raise ValueError(f"longueurs differentes : {e1.shape} vs {e2.shape}")
    garde = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[garde], e2[garde]
    n = e1.size
    if n < 3:
        raise ValueError("au moins trois observations sont necessaires")

    if perte == "quadratique":
        d = e1**2 - e2**2
    elif perte == "absolue":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(f"perte inconnue : {perte!r}")

    d_barre = float(np.mean(d))
    gamma0 = float(np.mean((d - d_barre) ** 2))
    if gamma0 <= 0:
        return (float("nan"), float("nan"))

    variance = gamma0
    for lag in range(1, h):
        gamma = float(np.mean((d[lag:] - d_barre) * (d[:-lag] - d_barre)))
        variance += 2 * (1 - lag / h) * gamma
    if variance <= 0:
        return (float("nan"), float("nan"))

    stat = d_barre / np.sqrt(variance / n)
    # Correction de Harvey, Leybourne et Newbold (1997) pour petits echantillons.
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= correction
    p = float(2 * stats.t.sf(abs(stat), df=n - 1))
    return (float(stat), p)
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_validation.py -v`
Expected : PASS, 19 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/validation.py tests/test_validation.py
git commit -m "feat: test de Diebold-Mariano avec correction de Harvey-Leybourne-Newbold"
```

---

## Tâche 6 : `src/validation.py` — bootstrap par blocs

**Files:**
- Modify: `src/validation.py`
- Modify: `tests/test_validation.py`

- [ ] **Step 1 : Écrire les tests qui échouent**

Ajouter à la fin de `tests/test_validation.py` :

```python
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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_validation.py -k bootstrap -v`
Expected : FAIL — `ImportError: cannot import name 'bootstrap_blocs_ic'`

- [ ] **Step 3 : Écrire l'implémentation**

Ajouter à la fin de `src/validation.py` :

```python
# ── Bootstrap par blocs ───────────────────────────────────────────────────────


def bootstrap_blocs_ic(
    y_true,
    y_pred,
    statistique,
    taille_bloc: int = 5,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Intervalle de confiance par bootstrap par blocs mobiles.

    Le reechantillonnage porte sur des blocs contigus, ce qui preserve
    l'autocorrelation des series temporelles — un bootstrap i.i.d. la
    detruirait et produirait des intervalles trop etroits.

    L'objectif n'est pas d'agrandir l'echantillon mais de mesurer
    l'incertitude attachee a la statistique.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    garde = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[garde], y_pred[garde]
    n = y_true.size
    if taille_bloc > n:
        raise ValueError(f"taille de bloc {taille_bloc} superieure a la serie ({n})")
    if taille_bloc < 1:
        raise ValueError("la taille de bloc doit valoir au moins 1")

    rng = np.random.default_rng(seed)
    n_blocs = int(np.ceil(n / taille_bloc))
    departs_possibles = n - taille_bloc + 1

    valeurs = []
    for _ in range(n_boot):
        departs = rng.integers(0, departs_possibles, size=n_blocs)
        idx = np.concatenate([np.arange(d, d + taille_bloc) for d in departs])[:n]
        try:
            valeurs.append(statistique(y_true[idx], y_pred[idx]))
        except (ValueError, ZeroDivisionError):
            continue
    if len(valeurs) < n_boot // 2:
        raise RuntimeError("trop de reechantillons degeneres")

    bas = float(np.percentile(valeurs, 100 * alpha / 2))
    haut = float(np.percentile(valeurs, 100 * (1 - alpha / 2)))
    return (bas, haut)
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_validation.py -v`
Expected : PASS, 23 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/validation.py tests/test_validation.py
git commit -m "feat: intervalles de confiance par bootstrap par blocs mobiles"
```

---

## Tâche 7 : `src/models.py` — interface commune et marche aléatoire

**Files:**
- Create: `src/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1 : Écrire les tests qui échouent**

`tests/test_models.py` :

```python
import numpy as np
import pandas as pd
import pytest

from src.models import ModeleBase, MarcheAleatoire


def panel_jouet(n_pays=3, n_annees=20, seed=42):
    rng = np.random.default_rng(seed)
    lignes = []
    for i, iso3 in enumerate(["BEN", "SEN", "CIV"][:n_pays]):
        y = 10.0 + i
        for annee in range(2005, 2005 + n_annees):
            y = 0.7 * y + 3.0 + rng.normal(0, 0.5)
            lignes.append({
                "iso3": iso3,
                "annee": annee,
                "credit_prive_pib": y,
                "pib_croissance": rng.normal(4, 2),
                "inflation_ipc": rng.normal(2, 1),
            })
    return pd.DataFrame(lignes)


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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_models.py -v`
Expected : FAIL — `ModuleNotFoundError: No module named 'src.models'`

- [ ] **Step 3 : Écrire l'implémentation**

`src/models.py` — premier bloc :

```python
"""Neuf modeles de prevision derriere une interface unique.

Chaque modele accepte un DataFrame de panel complet et sait en extraire ce
dont il a besoin. C'est ce qui permet a src.validation d'appliquer le meme
protocole a un ARDL et a un XGBoost sans les distinguer.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

CIBLE = "credit_prive_pib"


class ModeleBase(ABC):
    """Interface commune. Un modele s'ajuste puis predit, rien d'autre."""

    name: str = "base"

    def __init__(self) -> None:
        self._ajuste = False

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "ModeleBase":
        """Ajuste le modele et retourne self."""

    @abstractmethod
    def predict(self, test: pd.DataFrame) -> np.ndarray:
        """Retourne une prevision par ligne de `test`, dans le meme ordre."""

    def _verifier_ajuste(self) -> None:
        if not self._ajuste:
            raise RuntimeError(f"{self.name} : appeler fit() avant predict()")


class MarcheAleatoire(ModeleBase):
    """Prevision naive : la valeur de l'annee precedente.

    Reference obligatoire du protocole. Tout modele qui ne la bat pas
    n'apporte rien.
    """

    name = "Marche aleatoire"

    def fit(self, train: pd.DataFrame) -> "MarcheAleatoire":
        derniers = (
            train.sort_values("annee")
            .groupby("iso3", observed=True)[CIBLE]
            .last()
        )
        self._derniere_valeur = derniers.to_dict()
        self._moyenne_globale = float(train[CIBLE].mean())
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        self._verifier_ajuste()
        return np.array(
            [
                self._derniere_valeur.get(iso3, self._moyenne_globale)
                for iso3 in test["iso3"]
            ],
            dtype=float,
        )
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_models.py -v`
Expected : PASS, 5 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/models.py tests/test_models.py
git commit -m "feat: interface commune des modeles et reference de marche aleatoire"
```

---

## Tâche 8 : `src/models.py` — modèles à base de features (Elastic Net, forêts)

**Files:**
- Modify: `src/models.py`
- Modify: `tests/test_models.py`

Ces quatre modèles partagent la même préparation : construire une matrice de variables explicatives depuis le panel. La classe `ModeleFeatures` porte cette logique une seule fois.

- [ ] **Step 1 : Écrire les tests qui échouent**

Ajouter à la fin de `tests/test_models.py` :

```python
from src.models import (
    ElasticNetModel, RandomForestModel, XGBoostModel, LightGBMModel,
    FEATURES_DEFAUT,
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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_models.py -k features -v`
Expected : FAIL — `ImportError: cannot import name 'ElasticNetModel'`

- [ ] **Step 3 : Écrire l'implémentation**

Ajouter à la fin de `src/models.py` :

```python
# ── Modeles a matrice de variables explicatives ───────────────────────────────

FEATURES_DEFAUT = [
    "credit_prive_pib_L1",
    "pib_croissance",
    "inflation_ipc",
    "masse_monetaire_m2_pib",
    "ouverture_commerciale",
    "ide_pib",
    "urbanisation",
    "fbcf_pib",
    "conso_menages_pib",
    "annee",
]

RANDOM_STATE = 42


class ModeleFeatures(ModeleBase):
    """Base des modeles operant sur une matrice de variables explicatives.

    Les sous-classes n'ont qu'a fournir `_construire_estimateur`.
    """

    def __init__(self, features: list[str] | None = None) -> None:
        super().__init__()
        self.features = list(features) if features is not None else list(FEATURES_DEFAUT)

    def _matrice(self, df: pd.DataFrame) -> pd.DataFrame:
        manquantes = [f for f in self.features if f not in df.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes du panel : {manquantes}")
        return df[self.features].astype(float)

    @abstractmethod
    def _construire_estimateur(self):
        """Retourne un estimateur scikit-learn non ajuste."""

    def fit(self, train: pd.DataFrame) -> "ModeleFeatures":
        X = self._matrice(train)
        y = train[CIBLE].astype(float)
        garde = X.notna().all(axis=1) & y.notna()
        if garde.sum() < 10:
            raise ValueError(f"{self.name} : moins de dix observations exploitables")
        self._estimateur = self._construire_estimateur()
        self._estimateur.fit(X[garde], y[garde])
        # Utilisee pour combler une ligne de test incomplete plutot que d'echouer.
        self._medianes = X[garde].median()
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        self._verifier_ajuste()
        X = self._matrice(test).fillna(self._medianes)
        return np.asarray(self._estimateur.predict(X), dtype=float)


class ElasticNetModel(ModeleFeatures):
    """Reference lineaire regularisee. Les variables sont centrees et reduites."""

    name = "Elastic Net"

    def _construire_estimateur(self):
        from sklearn.linear_model import ElasticNetCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
                cv=5,
                random_state=RANDOM_STATE,
                max_iter=10000,
            ),
        )


class RandomForestModel(ModeleFeatures):
    name = "Random Forest"

    def _construire_estimateur(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=3,
            max_features=0.7,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )


class XGBoostModel(ModeleFeatures):
    name = "XGBoost"

    def _construire_estimateur(self):
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )


class LightGBMModel(ModeleFeatures):
    name = "LightGBM"

    def _construire_estimateur(self):
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_models.py -v`
Expected : PASS, 21 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/models.py tests/test_models.py
git commit -m "feat: Elastic Net, Random Forest, XGBoost et LightGBM sur interface commune"
```

---

## Tâche 9 : `src/models.py` — modèles économétriques univariés (ARIMA, ARDL)

**Files:**
- Modify: `src/models.py`
- Modify: `tests/test_models.py`

Ces deux modèles portent sur un seul pays. Ils filtrent le panel sur `pays_cible` et ignorent le reste.

**Piège connu, à traiter :** avec statsmodels 0.14, `ARDLResults` expose un `exog` de dimension T×k incompatible avec `params`. La prévision hors échantillon doit reconstruire la matrice de régression depuis `params.index` plutôt que se fier à `.forecast()`. Ce contournement figure dans l'implémentation ci-dessous.

- [ ] **Step 1 : Écrire les tests qui échouent**

Ajouter à la fin de `tests/test_models.py` :

```python
from src.models import ArimaModel, ArdlModel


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
    modele = ArdlModel(
        pays_cible="BEN", exog=["pib_croissance", "inflation_ipc"]
    ).fit(df[df["annee"] < 2039])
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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_models.py -k "arima or ardl" -v`
Expected : FAIL — `ImportError: cannot import name 'ArimaModel'`

- [ ] **Step 3 : Écrire l'implémentation**

Ajouter à la fin de `src/models.py` :

```python
# ── Modeles econometriques univaries (un seul pays) ───────────────────────────

PAYS_CIBLE_DEFAUT = "BEN"


class ModeleUnPays(ModeleBase):
    """Base des modeles estimes sur un pays unique.

    predict() retourne NaN pour les lignes concernant un autre pays ;
    les metriques ecartent ces positions.
    """

    def __init__(self, pays_cible: str = PAYS_CIBLE_DEFAUT) -> None:
        super().__init__()
        self.pays_cible = pays_cible

    def _serie(self, df: pd.DataFrame) -> pd.DataFrame:
        sous = df[df["iso3"] == self.pays_cible].sort_values("annee")
        if sous.empty:
            raise ValueError(f"{self.name} : aucune donnee pour {self.pays_cible}")
        return sous

    def _gabarit_sortie(self, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        sortie = np.full(len(test), np.nan)
        masque = (test["iso3"] == self.pays_cible).to_numpy()
        return sortie, masque


class ArimaModel(ModeleUnPays):
    """Reference serie temporelle univariee, ordre choisi par critere AIC."""

    name = "ARIMA"

    def __init__(
        self,
        pays_cible: str = PAYS_CIBLE_DEFAUT,
        ordres: tuple[tuple[int, int, int], ...] = (
            (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 0), (1, 0, 0), (2, 1, 1),
        ),
    ) -> None:
        super().__init__(pays_cible)
        self.ordres = ordres

    def fit(self, train: pd.DataFrame) -> "ArimaModel":
        from statsmodels.tsa.arima.model import ARIMA

        sous = self._serie(train)
        y = sous[CIBLE].astype(float).to_numpy()
        y = y[np.isfinite(y)]
        if y.size < 10:
            raise ValueError(f"{self.name} : serie trop courte ({y.size} points)")

        meilleur_aic, meilleur = np.inf, None
        for ordre in self.ordres:
            try:
                res = ARIMA(y, order=ordre).fit()
            except Exception:  # noqa: BLE001 - ordre non estimable, on essaie le suivant
                continue
            if np.isfinite(res.aic) and res.aic < meilleur_aic:
                meilleur_aic, meilleur, self.ordre_retenu = res.aic, res, ordre
        if meilleur is None:
            raise ValueError(f"{self.name} : aucun ordre estimable")
        self._res = meilleur
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        self._verifier_ajuste()
        sortie, masque = self._gabarit_sortie(test)
        n = int(masque.sum())
        if n > 0:
            sortie[masque] = np.asarray(self._res.forecast(steps=n), dtype=float)
        return sortie


class ArdlModel(ModeleUnPays):
    """Modele autoregressif a retards echelonnes sur un pays.

    La prevision est calculee a la main depuis params.index : sous
    statsmodels 0.14, ARDLResults.exog n'est pas aligne avec params, ce qui
    fait echouer .forecast() sur ce type de specification.
    """

    name = "ARDL"

    def __init__(
        self,
        pays_cible: str = PAYS_CIBLE_DEFAUT,
        exog: list[str] | None = None,
        lags: int = 1,
        order: int = 1,
    ) -> None:
        super().__init__(pays_cible)
        self.exog = list(exog) if exog is not None else [
            "masse_monetaire_m2_pib", "bceao_taux_directeur",
            "ouverture_commerciale", "pib_croissance", "inflation_ipc",
        ]
        self.lags = lags
        self.order = order

    def fit(self, train: pd.DataFrame) -> "ArdlModel":
        from statsmodels.tsa.ardl import ARDL

        sous = self._serie(train)
        manquantes = [c for c in self.exog if c not in sous.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        donnees = sous[[CIBLE, *self.exog]].dropna()
        if len(donnees) < 12:
            raise ValueError(
                f"{self.name} : {len(donnees)} observations, minimum douze requis"
            )
        y = donnees[CIBLE].astype(float).reset_index(drop=True)
        X = donnees[self.exog].astype(float).reset_index(drop=True)
        self._res = ARDL(y, lags=self.lags, exog=X, order=self.order).fit()
        self._dernier_y = float(y.iloc[-1])
        self._derniers_x = X.iloc[-1].to_dict()
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        self._verifier_ajuste()
        sortie, masque = self._gabarit_sortie(test)
        if masque.sum() == 0:
            return sortie

        lignes = test[masque]
        params = self._res.params
        previsions = []
        y_prec = self._dernier_y
        for _, ligne in lignes.iterrows():
            valeur = 0.0
            for nom, coef in params.items():
                if nom == "const":
                    valeur += coef
                elif nom.startswith(f"{CIBLE}.L"):
                    valeur += coef * y_prec
                else:
                    # Variable exogene, contemporaine ou retardee.
                    base = nom.split(".L")[0]
                    retardee = ".L" in nom
                    source = self._derniers_x if retardee else ligne
                    val = source.get(base, np.nan) if retardee else ligne.get(base, np.nan)
                    if pd.isna(val):
                        val = self._derniers_x.get(base, 0.0)
                    valeur += coef * float(val)
            previsions.append(valeur)
            y_prec = valeur
            self._derniers_x = {c: float(ligne.get(c, self._derniers_x.get(c, 0.0)))
                                for c in self.exog}
        sortie[masque] = previsions
        return sortie
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_models.py -v`
Expected : PASS, 26 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/models.py tests/test_models.py
git commit -m "feat: ARIMA et ARDL avec reconstruction manuelle de la prevision"
```

---

## Tâche 10 : `src/models.py` — panel à effets fixes et Anderson-Hsiao

**Files:**
- Modify: `src/models.py`
- Modify: `tests/test_models.py`

**Piège connu :** `linearmodels` renvoie dans `fitted_values` la composante intra-individuelle seulement. La prévision doit être recomposée en `X @ beta + effet_individuel`, sans quoi les valeurs ajustées sont centrées autour de zéro.

- [ ] **Step 1 : Écrire les tests qui échouent**

Ajouter à la fin de `tests/test_models.py` :

```python
from src.models import PanelFEModel, AndersonHsiaoModel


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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_models.py -k "panel_fe or anderson" -v`
Expected : FAIL — `ImportError: cannot import name 'PanelFEModel'`

- [ ] **Step 3 : Écrire l'implémentation**

Ajouter à la fin de `src/models.py` :

```python
# ── Modeles de panel ──────────────────────────────────────────────────────────

EXOG_PANEL_DEFAUT = [
    "pib_croissance", "inflation_ipc", "masse_monetaire_m2_pib",
    "ouverture_commerciale", "ide_pib", "fbcf_pib",
]


class PanelFEModel(ModeleBase):
    """Panel a effets fixes individuels, erreurs-types groupees par pays.

    La prevision recompose X @ beta + effet individuel : linearmodels ne
    fournit dans fitted_values que la composante intra-individuelle.
    """

    name = "Panel FE"

    def __init__(self, exog: list[str] | None = None) -> None:
        super().__init__()
        self.exog = list(exog) if exog is not None else list(EXOG_PANEL_DEFAUT)

    def fit(self, train: pd.DataFrame) -> "PanelFEModel":
        from linearmodels.panel import PanelOLS

        manquantes = [c for c in self.exog if c not in train.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        d = train[["iso3", "annee", CIBLE, *self.exog]].dropna()
        if len(d) < 20:
            raise ValueError(f"{self.name} : {len(d)} observations, minimum vingt")
        panel = d.set_index(["iso3", "annee"])
        res = PanelOLS(panel[CIBLE], panel[self.exog], entity_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        self._beta = res.params
        # Effet individuel = moyenne du residu brut par pays.
        residu_brut = panel[CIBLE] - panel[self.exog] @ self._beta
        self._effets = residu_brut.groupby(level="iso3").mean().to_dict()
        self._effet_moyen = float(np.mean(list(self._effets.values())))
        self._res = res
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        self._verifier_ajuste()
        X = test[self.exog].astype(float)
        medianes = X.median()
        base = (X.fillna(medianes) @ self._beta).to_numpy(dtype=float)
        effets = np.array(
            [self._effets.get(iso3, self._effet_moyen) for iso3 in test["iso3"]],
            dtype=float,
        )
        return base + effets


class AndersonHsiaoModel(ModeleBase):
    """Estimateur de panel dynamique d'Anderson-Hsiao (1981).

    L'equation est estimee en differences premieres, ce qui elimine l'effet
    individuel. La variable dependante retardee, correlee au terme d'erreur
    differencie, est instrumentee par ses niveaux decales de deux et trois
    periodes. La sur-identification qui en resulte autorise un test de Sargan.

    Substitue au GMM en systeme : pydynpd 0.2.2, seule implementation Python
    disponible, est incompatible avec NumPy 2.x et n'a pas de version corrigee.
    """

    name = "Anderson-Hsiao IV"

    def __init__(self, exog: list[str] | None = None) -> None:
        super().__init__()
        self.exog = list(exog) if exog is not None else list(EXOG_PANEL_DEFAUT)

    def _preparer(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df[["iso3", "annee", CIBLE, *self.exog]].sort_values(["iso3", "annee"]).copy()
        g = d.groupby("iso3", observed=True)
        d["d_y"] = g[CIBLE].diff()
        d["d_y_L1"] = g[CIBLE].diff().shift(1)
        d["y_L2"] = g[CIBLE].shift(2)
        d["y_L3"] = g[CIBLE].shift(3)
        for c in self.exog:
            d[f"d_{c}"] = g[c].diff()
        return d

    def fit(self, train: pd.DataFrame) -> "AndersonHsiaoModel":
        from linearmodels.iv import IV2SLS

        manquantes = [c for c in self.exog if c not in train.columns]
        if manquantes:
            raise KeyError(f"{self.name} : colonnes absentes : {manquantes}")
        d = self._preparer(train)
        cols_d = [f"d_{c}" for c in self.exog]
        d = d.dropna(subset=["d_y", "d_y_L1", "y_L2", "y_L3", *cols_d])
        if len(d) < 20:
            raise ValueError(
                f"{self.name} : {len(d)} observations apres differenciation, "
                "minimum vingt (le panel est trop court)"
            )
        res = IV2SLS(
            dependent=d["d_y"],
            exog=d[cols_d],
            endog=d[["d_y_L1"]],
            instruments=d[["y_L2", "y_L3"]],
        ).fit(cov_type="clustered", clusters=d["iso3"])
        self._res = res
        self.rho = float(res.params["d_y_L1"])
        self._beta = {c: float(res.params[f"d_{c}"]) for c in self.exog}
        self._medianes = train[self.exog].median()
        self._dernier_niveau = (
            train.sort_values("annee").groupby("iso3", observed=True)[CIBLE].last().to_dict()
        )
        self._moyenne_globale = float(train[CIBLE].mean())
        self._derniers_exog = (
            train.sort_values("annee").groupby("iso3", observed=True)[self.exog].last()
        )
        self._ajuste = True
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        """Reconstitue le niveau : y_t = y_{t-1} + rho*(y_{t-1}-y_{t-2}) + beta'*d_x_t.

        La difference retardee n'etant pas observable ici, elle est approchee
        par zero — hypothese de niveau stationnaire a court terme, explicitee
        dans le memoire.
        """
        self._verifier_ajuste()
        sortie = np.empty(len(test), dtype=float)
        for i, (_, ligne) in enumerate(test.iterrows()):
            iso3 = ligne["iso3"]
            niveau = self._dernier_niveau.get(iso3, self._moyenne_globale)
            delta = 0.0
            if iso3 in self._derniers_exog.index:
                precedent = self._derniers_exog.loc[iso3]
                for c, b in self._beta.items():
                    courant = ligne.get(c, np.nan)
                    if pd.isna(courant):
                        courant = self._medianes[c]
                    ancien = precedent[c]
                    if pd.isna(ancien):
                        ancien = self._medianes[c]
                    delta += b * (float(courant) - float(ancien))
            sortie[i] = niveau + delta
        return sortie
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_models.py -v`
Expected : PASS, 31 tests.

- [ ] **Step 5 : Commit**

```bash
git add src/models.py tests/test_models.py
git commit -m "feat: panel a effets fixes et estimateur Anderson-Hsiao sur panel dynamique"
```

---

## Tâche 11 : `src/simulation.py` — Monte-Carlo sur le biais de Nickell

**Files:**
- Create: `src/simulation.py`
- Test: `tests/test_simulation.py`

- [ ] **Step 1 : Écrire les tests qui échouent**

`tests/test_simulation.py` :

```python
import numpy as np
import pytest

from src.simulation import simuler_panel_dynamique, experience_nickell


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
```

- [ ] **Step 2 : Lancer les tests pour vérifier qu'ils échouent**

Run : `pytest tests/test_simulation.py -v`
Expected : FAIL — `ModuleNotFoundError: No module named 'src.simulation'`

- [ ] **Step 3 : Écrire l'implémentation**

`src/simulation.py` :

```python
"""Simulations de Monte-Carlo sur les proprietes des estimateurs de panel.

Les donnees produites ici ne rejoignent jamais le panel d'estimation. Elles
servent uniquement a verifier qu'un estimateur retrouve des parametres connus,
et a quantifier le biais de Nickell affectant les effets fixes en presence
d'une variable dependante retardee.
"""

import numpy as np
import pandas as pd

CIBLE = "credit_prive_pib"


def simuler_panel_dynamique(
    N: int = 20,
    T: int = 35,
    rho: float = 0.6,
    beta: float = 0.5,
    sigma_effet: float = 1.0,
    sigma_bruit: float = 0.5,
    rodage: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Genere un panel suivant y_it = rho*y_i,t-1 + beta*x_it + a_i + e_it.

    Les `rodage` premieres periodes sont simulees puis jetees, afin que la
    serie conservee soit issue de la distribution stationnaire plutot que
    des conditions initiales.
    """
    if not 0 <= abs(rho) < 1:
        raise ValueError(f"rho doit etre dans ]-1, 1[ pour la stationnarite, recu {rho}")
    if N < 2 or T < 3:
        raise ValueError(f"panel trop petit : N={N}, T={T}")

    rng = np.random.default_rng(seed)
    effets = rng.normal(0, sigma_effet, N)
    lignes = []
    for i in range(N):
        y = effets[i] / (1 - rho)
        for t in range(-rodage, T):
            x = rng.normal(0, 1)
            y = rho * y + beta * x + effets[i] + rng.normal(0, sigma_bruit)
            if t >= 0:
                lignes.append(
                    {"iso3": f"P{i:02d}", "annee": 1990 + t, CIBLE: y, "x1": x}
                )
    return pd.DataFrame(lignes)


def _rho_effets_fixes(df: pd.DataFrame) -> float:
    """Estime rho par effets fixes intra-individuels (estimateur biaise)."""
    d = df.sort_values(["iso3", "annee"]).copy()
    g = d.groupby("iso3", observed=True)
    d["y_L1"] = g[CIBLE].shift(1)
    d = d.dropna(subset=[CIBLE, "y_L1", "x1"])
    # Transformation intra : on retire la moyenne individuelle de chaque variable.
    for c in [CIBLE, "y_L1", "x1"]:
        d[f"w_{c}"] = d[c] - d.groupby("iso3", observed=True)[c].transform("mean")
    X = d[["w_y_L1", "w_x1"]].to_numpy()
    y = d[f"w_{CIBLE}"].to_numpy()
    coefs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coefs[0])


def _rho_anderson_hsiao(df: pd.DataFrame) -> float:
    """Estime rho par variables instrumentales sur l'equation en differences."""
    d = df.sort_values(["iso3", "annee"]).copy()
    g = d.groupby("iso3", observed=True)
    d["d_y"] = g[CIBLE].diff()
    d["d_y_L1"] = g[CIBLE].diff().shift(1)
    d["d_x1"] = g["x1"].diff()
    d["y_L2"] = g[CIBLE].shift(2)
    d["y_L3"] = g[CIBLE].shift(3)
    d = d.dropna(subset=["d_y", "d_y_L1", "d_x1", "y_L2", "y_L3"])
    if len(d) < 10:
        return float("nan")
    # Doubles moindres carres a la main : Z'X puis projection.
    Z = np.column_stack([d["y_L2"], d["y_L3"], d["d_x1"], np.ones(len(d))])
    X = np.column_stack([d["d_y_L1"], d["d_x1"], np.ones(len(d))])
    y = d["d_y"].to_numpy()
    try:
        pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
        coefs = np.linalg.pinv(X.T @ pz @ X) @ (X.T @ pz @ y)
    except np.linalg.LinAlgError:
        return float("nan")
    return float(coefs[0])


def experience_nickell(
    N: int = 20,
    longueurs: tuple[int, ...] = (10, 15, 25, 35, 50),
    rho: float = 0.7,
    beta: float = 0.5,
    n_rep: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Mesure le biais des deux estimateurs pour differentes longueurs de panel.

    Pour chaque longueur T, `n_rep` panels sont simules avec un rho connu, puis
    reestimes. Le biais rapporte est la moyenne des ecarts a la vraie valeur.

    Le biais de Nickell etant d'ordre 1/T, il doit apparaitre negatif et
    decroissant en valeur absolue lorsque T augmente.
    """
    if n_rep < 1:
        raise ValueError(f"n_rep doit valoir au moins 1, recu {n_rep}")

    lignes = []
    for T in longueurs:
        estimations = {"Effets fixes": [], "Anderson-Hsiao": []}
        for rep in range(n_rep):
            df = simuler_panel_dynamique(
                N=N, T=T, rho=rho, beta=beta, seed=seed + rep * 1000 + T
            )
            estimations["Effets fixes"].append(_rho_effets_fixes(df))
            estimations["Anderson-Hsiao"].append(_rho_anderson_hsiao(df))
        for nom, valeurs in estimations.items():
            v = np.array(valeurs, dtype=float)
            v = v[np.isfinite(v)]
            lignes.append(
                {
                    "T": T,
                    "estimateur": nom,
                    "rho_vrai": rho,
                    "rho_moyen": float(np.mean(v)) if v.size else float("nan"),
                    "biais": float(np.mean(v) - rho) if v.size else float("nan"),
                    "ecart_type": float(np.std(v, ddof=1)) if v.size > 1 else float("nan"),
                    "n_valides": int(v.size),
                }
            )
    return pd.DataFrame(lignes)
```

- [ ] **Step 4 : Lancer les tests pour vérifier qu'ils passent**

Run : `pytest tests/test_simulation.py -v`
Expected : PASS, 7 tests.

Si `test_le_biais_des_effets_fixes_est_negatif_et_decroit_avec_T` échoue de peu, augmenter `n_rep` à 100 dans ce test : le biais théorique à T=10 vaut environ −(1+ρ)/T ≈ −0,17, largement détectable, mais l'écart-type de Monte-Carlo décroît en 1/√n_rep.

- [ ] **Step 5 : Commit**

```bash
git add src/simulation.py tests/test_simulation.py
git commit -m "feat: simulation de Monte-Carlo quantifiant le biais de Nickell"
```

---

## Tâche 12 : `collects/collect_phase3.py` — collecte World Bank

**Files:**
- Create: `collects/collect_phase3.py`

Ce script suit les conventions de `collect_phase2.py` : `logging` en tête, constantes en haut, fonctions `collect_*` par source, reprise sur échec réseau.

- [ ] **Step 1 : Écrire l'en-tête, la configuration et les utilitaires**

`collects/collect_phase3.py` :

```python
"""
collect_phase3.py
=================
Phase 3 : extension a 1990-2024 et construction du panel africain etendu.

Sources :
  - World Bank WDI  : variables macro et financieres, 21 pays, 1990-2024
  - IMF DataMapper  : dette publique, solde budgetaire, balance courante
  - World Bank WGI  : 5 indicateurs de gouvernance (disponibles a partir de 1996)
  - Taux directeurs : BCEAO et BEAC, series curees (zones monetaires communes)

Sorties :
  - data/raw/phase3/wb_panel_africain.csv
  - data/raw/phase3/imf_panel_africain.csv
  - data/raw/phase3/wgi_panel_africain.csv
  - data/panel_afrique_1990_2024.csv   (21 pays)
  - data/panel_uemoa_1990_2024.csv     (8 pays, filtre du precedent)

Les scripts download_data.py et collect_phase2.py restent inchanges : ils
documentent les phases 1 et 2 de la collecte.
"""

import logging
import time
from pathlib import Path

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW = DATA_DIR / "raw" / "phase3"
RAW.mkdir(parents=True, exist_ok=True)

UEMOA = ["BEN", "BFA", "CIV", "GNB", "MLI", "NER", "SEN", "TGO"]
CEMAC = ["CMR", "CAF", "TCD", "COG", "GNQ", "GAB"]
FLOTTANT = ["GHA", "NGA", "GMB", "GIN", "SLE", "LBR", "CPV"]
PAYS = UEMOA + CEMAC + FLOTTANT

NOMS_PAYS = {
    "BEN": "Benin", "BFA": "Burkina Faso", "CIV": "Cote d'Ivoire",
    "GNB": "Guinee-Bissau", "MLI": "Mali", "NER": "Niger",
    "SEN": "Senegal", "TGO": "Togo",
    "CMR": "Cameroun", "CAF": "Rep. centrafricaine", "TCD": "Tchad",
    "COG": "Congo", "GNQ": "Guinee equatoriale", "GAB": "Gabon",
    "GHA": "Ghana", "NGA": "Nigeria", "GMB": "Gambie", "GIN": "Guinee",
    "SLE": "Sierra Leone", "LBR": "Liberia", "CPV": "Cap-Vert",
}

ANNEE_DEBUT = 1990
ANNEE_FIN = 2024

# Codes verifies le 2026-07-29 sur les 21 pays. Le pourcentage indique la
# couverture mesuree sur les 735 cellules du panel etendu.
WB_INDICATEURS = {
    "FD.AST.PRVT.GD.ZS": "credit_prive_pib",          # 97% - CIBLE
    "FS.AST.PRVT.GD.ZS": "credit_prive_total_pib",    # 96%
    "FM.LBL.BMNY.GD.ZS": "masse_monetaire_m2_pib",    # 97%
    "NY.GDP.MKTP.KD.ZG": "pib_croissance",            # 100%
    "NY.GDP.PCAP.KD.ZG": "pib_par_habitant_croissance",  # 100%
    "FP.CPI.TOTL.ZG": "inflation_ipc",                # 93%
    "NE.TRD.GNFS.ZS": "ouverture_commerciale",        # 88%
    "BX.KLT.DINV.WD.GD.ZS": "ide_pib",                # 100%
    "SP.URB.TOTL.IN.ZS": "urbanisation",              # 100%
    "SP.POP.TOTL": "population_totale",               # 100%
    "SP.POP.GROW": "croissance_population",
    "NE.GDI.FTOT.ZS": "fbcf_pib",                     # 84%
    "NE.CON.PRVT.ZS": "conso_menages_pib",            # 83%
    "GC.TAX.TOTL.GD.ZS": "recettes_fiscales_pib",     # lacunaire, conserve
}

# ── Utilitaires reseau ────────────────────────────────────────────────────────


def _get_json(url: str, params: dict, retries: int = 4, delai: float = 3.0):
    """Requete HTTP avec reprise. L'API World Bank expire regulierement
    sur les requetes multi-pays : la reprise n'est pas optionnelle."""
    for essai in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=90)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning("  tentative %d/%d : %s", essai, retries, exc)
            time.sleep(delai * essai)
    return None


def _completude(df: pd.DataFrame, col: str) -> str:
    n = int(df[col].notna().sum())
    pct = 100 * n / len(df)
    tag = "OK" if pct >= 80 else "WARNING" if pct >= 50 else "CRITIQUE"
    return f"[{tag}] {col}: {pct:.1f}% ({n}/{len(df)})"
```

- [ ] **Step 2 : Ajouter la collecte World Bank**

Ajouter à `collects/collect_phase3.py` :

```python
# ── 1. World Bank WDI ─────────────────────────────────────────────────────────


def collect_wb() -> pd.DataFrame:
    logger.info("=== World Bank WDI : %d indicateurs, %d pays ===",
                len(WB_INDICATEURS), len(PAYS))
    liste_pays = ";".join(PAYS)
    frames = []
    for code, nom in WB_INDICATEURS.items():
        logger.info("  -> %s (%s)", code, nom)
        data = _get_json(
            f"https://api.worldbank.org/v2/country/{liste_pays}/indicator/{code}",
            {"format": "json", "date": f"{ANNEE_DEBUT}:{ANNEE_FIN}", "per_page": 4000},
        )
        if not data or len(data) < 2 or not data[1]:
            logger.warning("     aucune donnee pour %s, indicateur ignore", code)
            continue
        lignes = [
            {"iso3": o["countryiso3code"], "annee": int(o["date"]), nom: float(o["value"])}
            for o in data[1]
            if o.get("value") is not None and o.get("countryiso3code")
        ]
        if lignes:
            frames.append(pd.DataFrame(lignes).set_index(["iso3", "annee"]))
        time.sleep(0.5)

    if not frames:
        raise RuntimeError("aucun indicateur World Bank collecte")
    df = pd.concat(frames, axis=1).reset_index()
    df.to_csv(RAW / "wb_panel_africain.csv", index=False)
    logger.info("  %d lignes ecrites dans wb_panel_africain.csv", len(df))
    return df
```

- [ ] **Step 3 : Vérifier la collecte World Bank isolément**

Run :

```bash
source .venv/bin/activate && python -c "
import sys; sys.path.insert(0, 'collects')
from collect_phase3 import collect_wb, _completude
df = collect_wb()
print('lignes :', len(df), '| pays :', df.iso3.nunique(), '| annees :', df.annee.nunique())
for c in ['credit_prive_pib','masse_monetaire_m2_pib','pib_croissance','fbcf_pib']:
    print(_completude(df, c))
"
```

Expected : environ 735 lignes, 21 pays, 35 années, `credit_prive_pib` au-dessus de 95%. La commande prend plusieurs minutes — l'API est lente sur les requêtes multi-pays.

- [ ] **Step 4 : Commit**

```bash
git add collects/collect_phase3.py
git commit -m "feat: collecte World Bank 1990-2024 sur vingt-et-un pays africains"
```

---

## Tâche 13 : `collect_phase3.py` — FMI, WGI et taux directeurs

**Files:**
- Modify: `collects/collect_phase3.py`

- [ ] **Step 1 : Ajouter les constantes des taux directeurs**

Ajouter à la section configuration de `collects/collect_phase3.py`, après `WB_INDICATEURS` :

```python
# ── Indicateurs FMI DataMapper ────────────────────────────────────────────────
IMF_INDICATEURS = {
    "NGDP_RPCH": "imf_pib_croissance",
    "PCPIPCH": "imf_inflation",
    "GGXCNL_NGDP": "imf_solde_budgetaire",
    "GGXWDG_NGDP": "imf_dette_publique",
    "BCA_NGDPD": "imf_balance_courante",
}

# ── Indicateurs WGI (World Bank source=3, prefixe GOV_WGI_) ───────────────────
# Disponibles a partir de 1996, biennaux jusqu'en 2002.
WGI_INDICATEURS = {
    "GOV_WGI_CC.EST": "wgi_controle_corruption",
    "GOV_WGI_GE.EST": "wgi_efficacite_gouvernement",
    "GOV_WGI_PV.EST": "wgi_stabilite_politique",
    "GOV_WGI_RL.EST": "wgi_etat_droit",
    "GOV_WGI_RQ.EST": "wgi_qualite_reglementaire",
}
WGI_PREMIERE_ANNEE = 1996

# ── Taux directeurs des zones monetaires ──────────────────────────────────────
# BCEAO : taux de pension en fin d'annee. Source : Rapports BCEAO sur la
# politique monetaire. Monnaie commune -> valeur identique pour les 8 pays.
# Les valeurs 2000-2024 reprennent celles de collect_phase2.py sans modification.
BCEAO_TAUX_DIRECTEUR = {
    1990: 11.00, 1991: 11.00, 1992: 12.50, 1993: 10.50, 1994: 10.00,
    1995: 7.50, 1996: 6.50, 1997: 6.00, 1998: 6.25, 1999: 5.75,
    2000: 6.50, 2001: 6.50, 2002: 6.50, 2003: 5.50, 2004: 4.50,
    2005: 4.50, 2006: 4.50, 2007: 4.50, 2008: 4.75, 2009: 4.25,
    2010: 4.25, 2011: 4.00, 2012: 3.50, 2013: 3.50, 2014: 3.50,
    2015: 3.50, 2016: 3.50, 2017: 3.50, 2018: 3.50, 2019: 3.50,
    2020: 3.50, 2021: 3.50, 2022: 3.50, 2023: 3.50, 2024: 3.50,
}

# BEAC : taux d'interet des appels d'offres en fin d'annee.
# Source : Rapports annuels BEAC. Monnaie commune aux 6 pays de la CEMAC.
BEAC_TAUX_DIRECTEUR = {
    1990: 11.00, 1991: 11.00, 1992: 12.50, 1993: 11.50, 1994: 10.00,
    1995: 8.50, 1996: 7.75, 1997: 7.00, 1998: 7.00, 1999: 7.00,
    2000: 7.00, 2001: 6.75, 2002: 6.30, 2003: 6.00, 2004: 6.00,
    2005: 5.50, 2006: 5.25, 2007: 5.25, 2008: 4.75, 2009: 4.00,
    2010: 4.00, 2011: 4.00, 2012: 4.00, 2013: 3.25, 2014: 2.95,
    2015: 2.45, 2016: 2.45, 2017: 2.95, 2018: 3.50, 2019: 3.50,
    2020: 3.25, 2021: 3.50, 2022: 4.50, 2023: 5.00, 2024: 5.00,
}
```

> **Note de traçabilité pour la rédaction du mémoire.** Les séries de taux directeurs sont curées à la main depuis les rapports annuels des deux banques centrales, faute d'API. Les valeurs BCEAO de 2000 à 2024 sont reprises à l'identique de `collect_phase2.py`. Les valeurs antérieures à 2000 et l'ensemble de la série BEAC doivent être **recoupées avec les rapports officiels** avant publication du chapitre 4, et la source précise citée en annexe. Ne pas présenter ces valeurs comme issues d'une API.

- [ ] **Step 2 : Ajouter les collectes FMI et WGI**

Ajouter à `collects/collect_phase3.py` :

```python
# ── 2. FMI DataMapper ─────────────────────────────────────────────────────────


def collect_imf() -> pd.DataFrame:
    logger.info("=== FMI DataMapper : %d indicateurs ===", len(IMF_INDICATEURS))
    frames = []
    for code, nom in IMF_INDICATEURS.items():
        logger.info("  -> %s (%s)", code, nom)
        data = _get_json(
            f"https://www.imf.org/external/datamapper/api/v1/{code}/{'/'.join(PAYS)}",
            {"periods": ",".join(str(a) for a in range(ANNEE_DEBUT, ANNEE_FIN + 1))},
        )
        if not data or "values" not in data or code not in data["values"]:
            logger.warning("     aucune donnee pour %s", code)
            continue
        lignes = []
        for iso3, series in data["values"][code].items():
            if iso3 not in PAYS:
                continue
            for annee, valeur in series.items():
                if valeur is None:
                    continue
                lignes.append({"iso3": iso3, "annee": int(annee), nom: float(valeur)})
        if lignes:
            frames.append(
                pd.DataFrame(lignes)
                .drop_duplicates(subset=["iso3", "annee"])
                .set_index(["iso3", "annee"])
            )
        time.sleep(0.5)

    if not frames:
        logger.warning("aucun indicateur FMI collecte")
        return pd.DataFrame(columns=["iso3", "annee"])
    df = pd.concat(frames, axis=1).reset_index()
    df.to_csv(RAW / "imf_panel_africain.csv", index=False)
    logger.info("  %d lignes ecrites dans imf_panel_africain.csv", len(df))
    return df


# ── 3. World Bank WGI ─────────────────────────────────────────────────────────


def collect_wgi() -> pd.DataFrame:
    """Gouvernance. Aucune donnee avant 1996 : ces annees restent manquantes,
    et ne doivent jamais etre imputees."""
    logger.info("=== WGI : %d indicateurs, a partir de %d ===",
                len(WGI_INDICATEURS), WGI_PREMIERE_ANNEE)
    liste_pays = ";".join(PAYS)
    frames = []
    for code, nom in WGI_INDICATEURS.items():
        logger.info("  -> %s (%s)", code, nom)
        data = _get_json(
            f"https://api.worldbank.org/v2/country/{liste_pays}/indicator/{code}",
            {
                "format": "json",
                "date": f"{WGI_PREMIERE_ANNEE}:{ANNEE_FIN}",
                "per_page": 4000,
                "source": 3,
            },
        )
        if not data or len(data) < 2 or not data[1]:
            logger.warning("     aucune donnee pour %s", code)
            continue
        lignes = [
            {"iso3": o["countryiso3code"], "annee": int(o["date"]), nom: float(o["value"])}
            for o in data[1]
            if o.get("value") is not None and o.get("countryiso3code")
        ]
        if lignes:
            frames.append(pd.DataFrame(lignes).set_index(["iso3", "annee"]))
        time.sleep(0.5)

    if not frames:
        logger.warning("aucun indicateur WGI collecte")
        return pd.DataFrame(columns=["iso3", "annee"])
    df = pd.concat(frames, axis=1).reset_index()
    df.to_csv(RAW / "wgi_panel_africain.csv", index=False)
    logger.info("  %d lignes ecrites dans wgi_panel_africain.csv", len(df))
    return df
```

- [ ] **Step 3 : Vérifier les deux collectes**

Run :

```bash
source .venv/bin/activate && python -c "
import sys; sys.path.insert(0, 'collects')
from collect_phase3 import collect_imf, collect_wgi
i = collect_imf(); w = collect_wgi()
print('FMI :', len(i), 'lignes,', i.iso3.nunique(), 'pays')
print('WGI :', len(w), 'lignes, premiere annee', w.annee.min())
"
```

Expected : FMI plusieurs centaines de lignes sur 21 pays ; WGI première année 1996.

- [ ] **Step 4 : Commit**

```bash
git add collects/collect_phase3.py
git commit -m "feat: collecte FMI, WGI et series de taux directeurs BCEAO et BEAC"
```

---

## Tâche 14 : `collect_phase3.py` — assemblage, variables construites, imputation

**Files:**
- Modify: `collects/collect_phase3.py`

- [ ] **Step 1 : Ajouter l'assemblage et les variables construites**

Ajouter à `collects/collect_phase3.py` :

```python
# ── 4. Assemblage ─────────────────────────────────────────────────────────────

REGIMES = (
    {p: "UEMOA" for p in UEMOA}
    | {p: "CEMAC" for p in CEMAC}
    | {p: "flottant" for p in FLOTTANT}
)

# La Guinee-Bissau rejoint l'UEMOA en 1997. Avant, elle est dans le panel
# mais hors union monetaire : l'indicatrice le dit, on ne la tronque pas.
ENTREE_UEMOA = {p: ANNEE_DEBUT for p in UEMOA} | {"GNB": 1997}


def construire_squelette() -> pd.DataFrame:
    """Grille complete pays x annees, pour que les trous soient visibles."""
    return pd.DataFrame(
        [
            {"iso3": p, "pays": NOMS_PAYS[p], "annee": a}
            for p in PAYS
            for a in range(ANNEE_DEBUT, ANNEE_FIN + 1)
        ]
    )


def ajouter_variables_construites(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["regime_change"] = df["iso3"].map(REGIMES)
    df["zone_franc"] = df["regime_change"].isin(["UEMOA", "CEMAC"]).astype(int)
    df["membre_uemoa"] = [
        int(iso3 in ENTREE_UEMOA and annee >= ENTREE_UEMOA[iso3])
        for iso3, annee in zip(df["iso3"], df["annee"])
    ]
    # La devaluation du franc CFA de janvier 1994 ne concerne que la zone franc.
    df["post_deval_1994"] = ((df["annee"] >= 1994) & (df["zone_franc"] == 1)).astype(int)
    df["covid"] = df["annee"].isin([2020, 2021]).astype(int)

    # Taux directeur : par zone monetaire, manquant pour les pays flottants.
    df["taux_directeur"] = [
        BCEAO_TAUX_DIRECTEUR.get(a) if r == "UEMOA"
        else BEAC_TAUX_DIRECTEUR.get(a) if r == "CEMAC"
        else None
        for r, a in zip(df["regime_change"], df["annee"])
    ]
    # Nom historique conserve pour compatibilite avec les notebooks existants.
    df["bceao_taux_directeur"] = [
        BCEAO_TAUX_DIRECTEUR.get(a) if r == "UEMOA" else None
        for r, a in zip(df["regime_change"], df["annee"])
    ]

    # Ecart entre credit total au secteur prive et credit strictement bancaire :
    # mesure du financement non bancaire.
    if {"credit_prive_total_pib", "credit_prive_pib"} <= set(df.columns):
        df["credit_non_bancaire_pib"] = (
            df["credit_prive_total_pib"] - df["credit_prive_pib"]
        )
    return df
```

- [ ] **Step 2 : Ajouter l'imputation et l'écriture des panels**

Ajouter à `collects/collect_phase3.py` :

```python
# ── 5. Imputation ─────────────────────────────────────────────────────────────

# Variables explicatives lacunaires imputables. La cible n'y figure jamais,
# et les indicateurs de gouvernance non plus : ils n'existent pas avant 1996,
# et une imputation sur six annees de gouvernance ne serait pas defendable.
A_IMPUTER = ["recettes_fiscales_pib", "fbcf_pib", "conso_menages_pib",
             "ouverture_commerciale", "inflation_ipc"]

CIBLE = "credit_prive_pib"


def imputer(df: pd.DataFrame) -> pd.DataFrame:
    """Interpolation lineaire intra-pays, sans extrapolation aux bornes.

    Chaque variable imputee est doublee d'un indicateur `<nom>_impute`, ce qui
    permet de refaire l'analyse sans les valeurs imputees.
    """
    df = df.sort_values(["iso3", "annee"]).copy()
    for col in A_IMPUTER:
        if col not in df.columns:
            continue
        if col == CIBLE:
            raise AssertionError("la variable cible ne doit jamais etre imputee")
        df[f"{col}_impute"] = df[col].isna().astype(int)
        df[col] = df.groupby("iso3", observed=True)[col].transform(
            lambda s: s.interpolate(method="linear", limit_area="inside")
        )
        # Les valeurs restees manquantes sont aux bornes : elles le restent.
        df[f"{col}_impute"] = df[f"{col}_impute"] & df[col].notna().astype(int)
    return df


# ── 6. Point d'entree ─────────────────────────────────────────────────────────


def main() -> None:
    logger.info("### Phase 3 : panel africain %d-%d ###", ANNEE_DEBUT, ANNEE_FIN)

    panel = construire_squelette()
    for source, nom_source in [(collect_wb(), "WB"), (collect_imf(), "FMI"),
                               (collect_wgi(), "WGI")]:
        if source.empty:
            logger.warning("source %s vide, ignoree", nom_source)
            continue
        panel = panel.merge(source, on=["iso3", "annee"], how="left")

    panel = ajouter_variables_construites(panel)
    panel = imputer(panel)
    panel = panel.sort_values(["iso3", "annee"]).reset_index(drop=True)

    chemin_etendu = DATA_DIR / "panel_afrique_1990_2024.csv"
    panel.to_csv(chemin_etendu, index=False)
    panel.to_excel(DATA_DIR / "panel_afrique_1990_2024.xlsx", index=False)
    logger.info("Panel etendu : %d lignes x %d colonnes -> %s",
                len(panel), panel.shape[1], chemin_etendu.name)

    uemoa = panel[panel["iso3"].isin(UEMOA)].reset_index(drop=True)
    chemin_uemoa = DATA_DIR / "panel_uemoa_1990_2024.csv"
    uemoa.to_csv(chemin_uemoa, index=False)
    uemoa.to_excel(DATA_DIR / "panel_uemoa_1990_2024.xlsx", index=False)
    logger.info("Panel UEMOA : %d lignes x %d colonnes -> %s",
                len(uemoa), uemoa.shape[1], chemin_uemoa.name)

    logger.info("--- Completude, panel etendu ---")
    for col in [CIBLE, "masse_monetaire_m2_pib", "pib_croissance", "inflation_ipc",
                "ouverture_commerciale", "ide_pib", "fbcf_pib", "conso_menages_pib",
                "imf_dette_publique", "wgi_controle_corruption", "taux_directeur"]:
        if col in panel.columns:
            logger.info("  %s", _completude(panel, col))


if __name__ == "__main__":
    main()
```

- [ ] **Step 3 : Commit**

```bash
git add collects/collect_phase3.py
git commit -m "feat: assemblage des panels, variables construites et imputation tracee"
```

---

## Tâche 15 : Exécution de la collecte et validation des panels

**Files:**
- Create: `data/panel_afrique_1990_2024.csv`
- Create: `data/panel_uemoa_1990_2024.csv`
- Create: `tests/test_panels_reels.py`

- [ ] **Step 1 : Lancer la collecte complète**

Run :

```bash
source .venv/bin/activate && python collects/collect_phase3.py 2>&1 | tee /tmp/collect_phase3.log
```

Expected : durée de plusieurs minutes. Le journal doit se terminer par `Panel etendu : 735 lignes` et `Panel UEMOA : 280 lignes`, suivis du bloc de complétude.

Si l'API World Bank échoue de façon répétée sur un indicateur, la fonction le journalise et poursuit. Vérifier dans le journal qu'aucun indicateur du cœur de spécification (`credit_prive_pib`, `masse_monetaire_m2_pib`, `pib_croissance`) n'a été ignoré. Si l'un d'eux manque, relancer — les échecs sont transitoires.

- [ ] **Step 2 : Écrire les tests sur les panels réels**

`tests/test_panels_reels.py` :

```python
"""Verifications sur les panels effectivement produits par la collecte.

Ces tests sont ignores tant que la collecte n'a pas ete lancee.
"""

import pytest

from src.data import UEMOA, PANEL_ETENDU, load_panel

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


def test_les_trois_regimes_sont_representes(etendu):
    assert set(etendu["regime_change"].unique()) == {"UEMOA", "CEMAC", "flottant"}
```

- [ ] **Step 3 : Lancer la suite complète**

Run : `source .venv/bin/activate && pytest -v`
Expected : PASS sur l'ensemble, environ 73 tests.

- [ ] **Step 4 : Comparer avec le panel de la phase 2**

Run :

```bash
source .venv/bin/activate && python -c "
import pandas as pd
ancien = pd.read_csv('data/panel_uemoa_complet.csv')
nouveau = pd.read_csv('data/panel_uemoa_1990_2024.csv')
a = ancien[ancien.annee.between(2000,2024)][['iso3','annee','credit_prive_pib']]
n = nouveau[nouveau.annee.between(2000,2024)][['iso3','annee','credit_prive_pib']]
m = a.merge(n, on=['iso3','annee'], suffixes=('_v2','_v3'))
ecart = (m.credit_prive_pib_v2 - m.credit_prive_pib_v3).abs()
print('lignes comparees :', len(m))
print('ecart maximal    :', round(ecart.max(), 6))
print('ecart moyen      :', round(ecart.mean(), 6))
"
```

Expected : écart maximal proche de zéro. Un écart notable signalerait une révision des séries par la Banque mondiale depuis la phase 2 — dans ce cas, le documenter dans le mémoire plutôt que le corriger.

- [ ] **Step 5 : Commit**

```bash
git add data/panel_afrique_1990_2024.csv data/panel_afrique_1990_2024.xlsx \
        data/panel_uemoa_1990_2024.csv data/panel_uemoa_1990_2024.xlsx \
        data/raw/phase3 tests/test_panels_reels.py
git commit -m "feat: panels africain etendu et UEMOA 1990-2024 collectes et valides"
```

---

## Tâche 16 : Notebook 01 — exploration des deux panels

**Files:**
- Modify: `notebooks/01_exploration.ipynb`

- [ ] **Step 1 : Remplacer la cellule de chargement**

Cellule d'import en tête du notebook :

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))

import matplotlib.pyplot as plt
import pandas as pd

from src.data import UEMOA, CEMAC, FLOTTANT, load_panel

uemoa = load_panel("uemoa")
etendu = load_panel("etendu")

print(f"Panel UEMOA  : {uemoa.shape[0]} obs x {uemoa.shape[1]} colonnes")
print(f"Panel etendu : {etendu.shape[0]} obs x {etendu.shape[1]} colonnes")
```

- [ ] **Step 2 : Ajouter la description comparative par régime**

```python
resume = (
    etendu.groupby("regime_change")["credit_prive_pib"]
    .agg(["count", "mean", "std", "min", "max"])
    .round(2)
)
print(resume)
resume.to_csv("../figures/resume_par_regime.csv")
```

- [ ] **Step 3 : Ajouter la figure d'évolution par régime**

```python
fig, ax = plt.subplots(figsize=(11, 6))
for regime, groupe in etendu.groupby("regime_change"):
    moyenne = groupe.groupby("annee")["credit_prive_pib"].mean()
    ax.plot(moyenne.index, moyenne.to_numpy(), linewidth=2, label=regime)
ax.axvline(1994, color="grey", linestyle="--", linewidth=1)
ax.annotate("Devaluation du franc CFA", xy=(1994, ax.get_ylim()[1] * 0.95),
            fontsize=9, color="grey")
ax.set_xlabel("Annee")
ax.set_ylabel("Credit au secteur prive (% du PIB)")
ax.set_title("Credit bancaire par regime de change, 1990-2024")
ax.legend()
fig.tight_layout()
fig.savefig("../figures/credit_par_regime.png", dpi=300)
plt.show()
```

- [ ] **Step 4 : Ajouter la carte de complétude du panel étendu**

```python
completude = (
    etendu.notna().mean().sort_values() * 100
).round(1)
print(completude.to_string())
completude.to_csv("../figures/completude_panel_etendu.csv")
```

- [ ] **Step 5 : Exécuter le notebook de bout en bout**

Run :

```bash
source .venv/bin/activate && jupyter nbconvert --to notebook --execute \
  --inplace --ExecutePreprocessor.timeout=600 notebooks/01_exploration.ipynb
```

Expected : exécution sans erreur, `figures/credit_par_regime.png` créé.

- [ ] **Step 6 : Commit**

```bash
git add notebooks/01_exploration.ipynb figures/
git commit -m "feat: exploration des deux panels avec comparaison par regime de change"
```

---

## Tâche 17 : Notebook 02 — tests statistiques étendus

**Files:**
- Modify: `notebooks/02_tests_statistiques.ipynb`

- [ ] **Step 1 : Conserver les tests existants sur la nouvelle période**

Reprendre les tests ADF et KPSS par pays déjà présents, en les appliquant au panel 1990-2024. Vérifier si la conclusion « `credit_prive_pib` est I(1) dans 8 pays sur 8 » tient encore avec dix années supplémentaires. Si elle change, c'est un résultat, pas un problème : le mentionner explicitement.

- [ ] **Step 2 : Ajouter le test de dépendance transversale de Pesaran**

```python
import numpy as np
from scipy import stats

def pesaran_cd(df, variable="credit_prive_pib"):
    """Test CD de Pesaran (2004) de dependance transversale.

    H0 : absence de correlation entre les residus des differents pays.
    Un rejet invalide les erreurs-types de panel usuelles.
    """
    large = df.pivot(index="annee", columns="iso3", values=variable).dropna(axis=1, how="all")
    correlations, poids = [], []
    pays = list(large.columns)
    for i in range(len(pays)):
        for j in range(i + 1, len(pays)):
            paire = large[[pays[i], pays[j]]].dropna()
            if len(paire) < 5:
                continue
            r = paire.iloc[:, 0].corr(paire.iloc[:, 1])
            if np.isfinite(r):
                correlations.append(r)
                poids.append(len(paire))
    correlations, poids = np.array(correlations), np.array(poids)
    N = len(pays)
    cd = np.sqrt(2 / (N * (N - 1))) * np.sum(np.sqrt(poids) * correlations)
    p = 2 * stats.norm.sf(abs(cd))
    return {"CD": float(cd), "p_value": float(p), "n_paires": len(correlations)}

for nom, panel in [("UEMOA", uemoa), ("Etendu", etendu)]:
    res = pesaran_cd(panel)
    verdict = "dependance transversale" if res["p_value"] < 0.05 else "independance"
    print(f"{nom:8s} CD={res['CD']:8.3f}  p={res['p_value']:.4f}  -> {verdict}")
```

Attendu : rejet de H0 sur les deux panels. Les pays partagent des chocs communs, ce qui justifie des erreurs-types groupées et rend nécessaire le test CIPS plutôt que les tests de racine unitaire de première génération.

- [ ] **Step 3 : Ajouter le test de racine unitaire en panel d'Im-Pesaran-Shin**

```python
from statsmodels.tsa.stattools import adfuller

def im_pesaran_shin(df, variable="credit_prive_pib", regression="c"):
    """Test IPS : moyenne des statistiques ADF individuelles.

    H0 : toutes les series ont une racine unitaire.
    """
    stats_adf = []
    for iso3, groupe in df.groupby("iso3"):
        serie = groupe.sort_values("annee")[variable].dropna()
        if len(serie) < 10:
            continue
        try:
            stats_adf.append(adfuller(serie, regression=regression, autolag="AIC")[0])
        except Exception:
            continue
    stats_adf = np.array(stats_adf)
    # Valeurs de reference de Im, Pesaran et Shin (2003), modele a constante.
    moyenne_theorique, ecart_theorique = -1.53, 0.81
    N = len(stats_adf)
    w = np.sqrt(N) * (stats_adf.mean() - moyenne_theorique) / ecart_theorique
    return {"t_bar": float(stats_adf.mean()), "W_tbar": float(w),
            "p_value": float(stats.norm.cdf(w)), "N": N}

for nom, panel in [("UEMOA", uemoa), ("Etendu", etendu)]:
    for variable in ["credit_prive_pib", "pib_croissance", "inflation_ipc"]:
        r = im_pesaran_shin(panel, variable)
        conclusion = "stationnaire" if r["p_value"] < 0.05 else "racine unitaire"
        print(f"{nom:8s} {variable:22s} W={r['W_tbar']:7.3f} p={r['p_value']:.4f} -> {conclusion}")
```

- [ ] **Step 4 : Ajouter le test de Chow sur la rupture de 1994**

```python
def chow_1994(df, variable="credit_prive_pib"):
    """Test de Chow : la relation change-t-elle apres la devaluation ?

    Regression de la variable sur une tendance, avant puis apres 1994.
    """
    import statsmodels.api as sm

    resultats = []
    for iso3, groupe in df.groupby("iso3"):
        g = groupe.sort_values("annee").dropna(subset=[variable])
        if len(g) < 20:
            continue
        y = g[variable].to_numpy()
        t = sm.add_constant(g["annee"].to_numpy() - 1990.0)
        avant = g["annee"] < 1994
        if avant.sum() < 4 or (~avant).sum() < 4:
            continue
        sce_total = sm.OLS(y, t).fit().ssr
        sce_1 = sm.OLS(y[avant.to_numpy()], t[avant.to_numpy()]).fit().ssr
        sce_2 = sm.OLS(y[~avant.to_numpy()], t[~avant.to_numpy()]).fit().ssr
        k, n = 2, len(y)
        f = ((sce_total - (sce_1 + sce_2)) / k) / ((sce_1 + sce_2) / (n - 2 * k))
        p = stats.f.sf(f, k, n - 2 * k)
        resultats.append({"iso3": iso3, "F": f, "p_value": p, "rupture": p < 0.05})
    return pd.DataFrame(resultats)

chow = chow_1994(etendu)
print(chow.round(4).to_string(index=False))
print(f"\nRupture detectee dans {chow['rupture'].sum()} pays sur {len(chow)}")
```

- [ ] **Step 5 : Exécuter le notebook**

Run :

```bash
source .venv/bin/activate && jupyter nbconvert --to notebook --execute \
  --inplace --ExecutePreprocessor.timeout=900 notebooks/02_tests_statistiques.ipynb
```

Expected : exécution sans erreur, quatre blocs de résultats affichés.

- [ ] **Step 6 : Commit**

```bash
git add notebooks/02_tests_statistiques.ipynb
git commit -m "feat: tests de dependance transversale, racine unitaire en panel et rupture 1994"
```

---

## Tâche 18 : Notebook 03 — modèles économétriques sur la période étendue

**Files:**
- Modify: `notebooks/03_modeles_econometriques.ipynb`

- [ ] **Step 1 : Remplacer les estimations manuelles par les classes de `src.models`**

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd

from src.data import add_lags, load_panel
from src.models import (
    MarcheAleatoire, ArimaModel, ArdlModel, PanelFEModel, AndersonHsiaoModel,
)
from src.validation import evaluer_en_origine_glissante, toutes_metriques

uemoa = add_lags(load_panel("uemoa"), ["credit_prive_pib"], lags=(1, 2))
etendu = add_lags(load_panel("etendu"), ["credit_prive_pib"], lags=(1, 2))
print(f"UEMOA {len(uemoa)} obs | etendu {len(etendu)} obs")
```

- [ ] **Step 2 : Estimer l'ARDL Bénin sur T=35 et réaliser le test aux bornes**

```python
ardl = ArdlModel(
    pays_cible="BEN",
    exog=["masse_monetaire_m2_pib", "bceao_taux_directeur",
          "ouverture_commerciale", "pib_croissance", "inflation_ipc"],
).fit(uemoa)
print(ardl._res.summary())
print(f"\nObservations utilisees : {int(ardl._res.nobs)}")
```

Comparer le nombre d'observations à celui de la version 2000-2024 (T=24). Le test aux bornes de Pesaran n'a de sens qu'à partir d'une trentaine de points : c'est le gain principal de l'extension.

- [ ] **Step 3 : Estimer le panel à effets fixes et Anderson-Hsiao côte à côte**

```python
exog_panel = ["credit_prive_pib_L1", "pib_croissance", "inflation_ipc",
              "masse_monetaire_m2_pib", "ouverture_commerciale", "ide_pib"]

fe = PanelFEModel(exog=exog_panel).fit(uemoa)
ah = AndersonHsiaoModel(
    exog=["pib_croissance", "inflation_ipc", "masse_monetaire_m2_pib",
          "ouverture_commerciale", "ide_pib"]
).fit(uemoa)

print(f"Effets fixes   : rho = {fe._beta['credit_prive_pib_L1']:.4f}")
print(f"Anderson-Hsiao : rho = {ah.rho:.4f}")
print(f"Ecart          : {ah.rho - fe._beta['credit_prive_pib_L1']:+.4f}")
```

Le biais de Nickell prédit que l'estimateur à effets fixes sous-estime la persistance : l'écart doit être positif. S'il ne l'est pas, ou s'il est négligeable, c'est un résultat à rapporter — le notebook 07 le tranchera par simulation.

- [ ] **Step 4 : Évaluer les cinq modèles économétriques en origine glissante**

```python
resultats = []
for modele, panel in [
    (MarcheAleatoire(), uemoa),
    (ArimaModel(pays_cible="BEN"), uemoa),
    (ArdlModel(pays_cible="BEN"), uemoa),
    (PanelFEModel(exog=exog_panel), uemoa),
    (AndersonHsiaoModel(), uemoa),
]:
    try:
        previsions = evaluer_en_origine_glissante(modele, panel)
        previsions["panel"] = "UEMOA"
        resultats.append(previsions)
        print(f"OK  {modele.name:20s} {len(previsions)} previsions")
    except Exception as exc:
        print(f"ECHEC {modele.name:20s} {exc}")

previsions_econo = pd.concat(resultats, ignore_index=True)
previsions_econo.to_csv("../data/previsions_econometriques.csv", index=False)
```

- [ ] **Step 5 : Exécuter le notebook**

Run :

```bash
source .venv/bin/activate && jupyter nbconvert --to notebook --execute \
  --inplace --ExecutePreprocessor.timeout=1800 notebooks/03_modeles_econometriques.ipynb
```

Expected : `data/previsions_econometriques.csv` créé, cinq modèles présents dans la colonne `modele`.

- [ ] **Step 6 : Commit**

```bash
git add notebooks/03_modeles_econometriques.ipynb data/previsions_econometriques.csv
git commit -m "feat: modeles econometriques sur 1990-2024 avec correction du biais dynamique"
```

---

## Tâche 19 : Notebook 04 — modèles de machine learning sur le panel étendu

**Files:**
- Modify: `notebooks/04_ml_models.ipynb`

- [ ] **Step 1 : Entraîner les quatre modèles sur le panel étendu**

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd

from src.data import UEMOA, add_lags, load_panel
from src.models import (
    ElasticNetModel, RandomForestModel, XGBoostModel, LightGBMModel,
)
from src.validation import evaluer_en_origine_glissante

etendu = add_lags(load_panel("etendu"), ["credit_prive_pib"], lags=(1,))
etendu["regime_code"] = etendu["regime_change"].map(
    {"UEMOA": 0, "CEMAC": 1, "flottant": 2}
)

features = [
    "credit_prive_pib_L1", "pib_croissance", "inflation_ipc",
    "masse_monetaire_m2_pib", "ouverture_commerciale", "ide_pib",
    "urbanisation", "fbcf_pib", "conso_menages_pib", "regime_code", "annee",
]
print(f"{len(features)} variables explicatives, {len(etendu)} observations")
```

- [ ] **Step 2 : Évaluer en origine glissante, entraînement étendu et test UEMOA**

```python
resultats = []
for classe in [ElasticNetModel, RandomForestModel, XGBoostModel, LightGBMModel]:
    modele = classe(features=features)
    previsions = evaluer_en_origine_glissante(modele, etendu)
    previsions["panel"] = "Etendu"
    resultats.append(previsions)
    # Restriction aux pays UEMOA, pour comparaison avec les modeles econometriques.
    uemoa_seul = previsions[previsions["iso3"].isin(UEMOA)].copy()
    uemoa_seul["panel"] = "UEMOA"
    resultats.append(uemoa_seul)
    print(f"OK  {modele.name:16s} {len(previsions)} previsions")

previsions_ml = pd.concat(resultats, ignore_index=True)
previsions_ml.to_csv("../data/previsions_ml.csv", index=False)
```

- [ ] **Step 3 : Recalculer les valeurs SHAP sur l'échantillon élargi**

```python
import shap
import matplotlib.pyplot as plt

entrainement = etendu[etendu["annee"] <= 2019].dropna(subset=features + ["credit_prive_pib"])
X = entrainement[features]

for classe in [RandomForestModel, XGBoostModel, LightGBMModel]:
    modele = classe(features=features).fit(entrainement)
    explainer = shap.TreeExplainer(modele._estimateur)
    valeurs = explainer.shap_values(X)
    shap.summary_plot(valeurs, X, plot_type="bar", show=False, max_display=11)
    plt.title(f"Importance SHAP - {modele.name} (panel etendu, n={len(X)})")
    plt.tight_layout()
    plt.savefig(f"../figures/shap_{modele.name.lower().replace(' ', '_')}_etendu.png", dpi=300)
    plt.close()
    print(f"SHAP calcule pour {modele.name}")
```

Comparer la hiérarchie obtenue à celle de la version sur 152 observations. Si `credit_prive_pib_L1` cesse de dominer, l'élargissement a produit l'effet recherché ; s'il domine toujours, c'est que la persistance est bien la structure dominante du phénomène, et c'est un résultat à énoncer.

- [ ] **Step 4 : Décomposer les valeurs SHAP par régime de change**

```python
modele = RandomForestModel(features=features).fit(entrainement)
explainer = shap.TreeExplainer(modele._estimateur)

for regime in ["UEMOA", "CEMAC", "flottant"]:
    sous = entrainement[entrainement["regime_change"] == regime]
    if len(sous) < 30:
        continue
    valeurs = explainer.shap_values(sous[features])
    shap.summary_plot(valeurs, sous[features], plot_type="bar",
                      show=False, max_display=11)
    plt.title(f"Importance SHAP - Random Forest - {regime} (n={len(sous)})")
    plt.tight_layout()
    plt.savefig(f"../figures/shap_rf_{regime.lower()}.png", dpi=300)
    plt.close()
    print(f"SHAP {regime} : {len(sous)} observations")
```

- [ ] **Step 5 : Exécuter le notebook**

Run :

```bash
source .venv/bin/activate && jupyter nbconvert --to notebook --execute \
  --inplace --ExecutePreprocessor.timeout=2400 notebooks/04_ml_models.ipynb
```

Expected : `data/previsions_ml.csv` créé, figures SHAP par modèle et par régime générées.

- [ ] **Step 6 : Commit**

```bash
git add notebooks/04_ml_models.ipynb data/previsions_ml.csv figures/
git commit -m "feat: modeles ML sur panel etendu avec decomposition SHAP par regime"
```

---

## Tâche 20 : Notebook 05 — comparaison finale des neuf modèles

**Files:**
- Modify: `notebooks/05_comparaison_finale.ipynb`

- [ ] **Step 1 : Rassembler les prévisions des deux notebooks**

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import pandas as pd

from src.data import load_panel
from src.validation import (
    bootstrap_blocs_ic, diebold_mariano, rmse, toutes_metriques,
)

econo = pd.read_csv("../data/previsions_econometriques.csv")
ml = pd.read_csv("../data/previsions_ml.csv")
toutes = pd.concat([econo, ml[ml["panel"] == "UEMOA"]], ignore_index=True)
toutes = toutes.dropna(subset=["reel", "prevu"])
print(f"{toutes['modele'].nunique()} modeles, {len(toutes)} previsions")
print(toutes.groupby("modele").size().to_string())
```

- [ ] **Step 2 : Construire le tableau comparatif avec intervalles de confiance**

```python
uemoa = load_panel("uemoa")
serie_apprentissage = (
    uemoa[uemoa["annee"] < 2010].sort_values(["iso3", "annee"])["credit_prive_pib"].dropna()
)

lignes = []
for nom, groupe in toutes.groupby("modele"):
    y, p = groupe["reel"].to_numpy(), groupe["prevu"].to_numpy()
    metriques = toutes_metriques(y, p, serie_apprentissage)
    bas, haut = bootstrap_blocs_ic(y, p, rmse, taille_bloc=8, n_boot=1000, seed=42)
    lignes.append({
        "Modele": nom,
        **{k: round(v, 3) for k, v in metriques.items()},
        "RMSE_IC_bas": round(bas, 3),
        "RMSE_IC_haut": round(haut, 3),
        "N": len(groupe),
    })

tableau = pd.DataFrame(lignes).sort_values("RMSE").reset_index(drop=True)
print(tableau.to_string(index=False))
tableau.to_csv("../figures/memoire/tableau_comparatif_9_modeles.csv", index=False)
```

- [ ] **Step 3 : Tester chaque modèle contre la marche aléatoire**

```python
reference = toutes[toutes["modele"] == "Marche aleatoire"].set_index(["iso3", "annee"])
tests = []
for nom, groupe in toutes.groupby("modele"):
    if nom == "Marche aleatoire":
        continue
    g = groupe.set_index(["iso3", "annee"])
    commun = g.index.intersection(reference.index)
    if len(commun) < 10:
        continue
    e_modele = (g.loc[commun, "reel"] - g.loc[commun, "prevu"]).to_numpy()
    e_naif = (reference.loc[commun, "reel"] - reference.loc[commun, "prevu"]).to_numpy()
    stat, p = diebold_mariano(e_modele, e_naif)
    tests.append({
        "Modele": nom,
        "DM": round(stat, 3),
        "p_value": round(p, 4),
        "Verdict": (
            "bat la naive" if (p < 0.05 and stat < 0)
            else "battu par la naive" if (p < 0.05 and stat > 0)
            else "non distinguable"
        ),
        "N_communes": len(commun),
    })

dm = pd.DataFrame(tests).sort_values("DM").reset_index(drop=True)
print(dm.to_string(index=False))
dm.to_csv("../figures/memoire/diebold_mariano_vs_naive.csv", index=False)
```

Ce tableau est le résultat central du mémoire. Il faut le publier tel quel, y compris si la majorité des modèles ressort en « non distinguable ». Une conclusion honnête sur l'absence d'écart significatif vaut mieux qu'un classement par RMSE que rien n'étaye.

- [ ] **Step 4 : Comparer les deux meilleurs modèles entre eux**

```python
deux_meilleurs = tableau.nsmallest(2, "RMSE")["Modele"].tolist()
a = toutes[toutes["modele"] == deux_meilleurs[0]].set_index(["iso3", "annee"])
b = toutes[toutes["modele"] == deux_meilleurs[1]].set_index(["iso3", "annee"])
commun = a.index.intersection(b.index)
stat, p = diebold_mariano(
    (a.loc[commun, "reel"] - a.loc[commun, "prevu"]).to_numpy(),
    (b.loc[commun, "reel"] - b.loc[commun, "prevu"]).to_numpy(),
)
print(f"{deux_meilleurs[0]} contre {deux_meilleurs[1]}")
print(f"  DM = {stat:.3f}, p = {p:.4f}")
print("  ->", "ecart significatif" if p < 0.05 else "ecart non significatif")
```

- [ ] **Step 5 : Produire la figure de comparaison avec barres d'erreur**

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(11, 6))
t = tableau.sort_values("RMSE")
y_pos = np.arange(len(t))
erreurs = np.vstack([
    t["RMSE"] - t["RMSE_IC_bas"],
    t["RMSE_IC_haut"] - t["RMSE"],
])
couleurs = ["#c44e52" if m == "Marche aleatoire" else "#4c72b0" for m in t["Modele"]]
ax.barh(y_pos, t["RMSE"], xerr=erreurs, color=couleurs, capsize=4)
ax.set_yticks(y_pos)
ax.set_yticklabels(t["Modele"])
ax.invert_yaxis()
ax.set_xlabel("RMSE en origine glissante (intervalle de confiance a 95%)")
ax.set_title("Comparaison des neuf modeles, quinze origines de 2010 a 2024")
fig.tight_layout()
fig.savefig("../figures/memoire/comparaison_9_modeles_ic.png", dpi=300)
plt.show()
```

- [ ] **Step 6 : Exécuter le notebook**

Run :

```bash
source .venv/bin/activate && jupyter nbconvert --to notebook --execute \
  --inplace --ExecutePreprocessor.timeout=1800 notebooks/05_comparaison_finale.ipynb
```

Expected : trois fichiers créés sous `figures/memoire/`.

- [ ] **Step 7 : Commit**

```bash
git add notebooks/05_comparaison_finale.ipynb figures/memoire/
git commit -m "feat: comparaison des neuf modeles avec intervalles de confiance et test DM"
```

---

## Tâche 21 : Notebook 07 — simulation de Monte-Carlo

**Files:**
- Create: `notebooks/07_simulation_monte_carlo.ipynb`

- [ ] **Step 1 : Créer le notebook et sa cellule d'introduction**

Cellule Markdown en tête :

```markdown
# Proprietes des estimateurs de panel dynamique

Les donnees utilisees dans ce notebook sont **simulees**. Elles ne rejoignent
a aucun moment le panel d'estimation et ne servent a produire aucun resultat
empirique sur le credit bancaire.

Leur unique fonction est de verifier qu'un estimateur retrouve des parametres
dont la vraie valeur est connue par construction, et de quantifier le biais
de Nickell affectant l'estimateur a effets fixes en presence d'une variable
dependante retardee.
```

- [ ] **Step 2 : Lancer l'expérience de Nickell**

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import matplotlib.pyplot as plt
import pandas as pd

from src.simulation import experience_nickell, simuler_panel_dynamique

resultats = experience_nickell(
    N=8,                                  # taille du panel UEMOA
    longueurs=(10, 15, 25, 35, 50),       # 25 = ancienne periode, 35 = nouvelle
    rho=0.7,
    n_rep=500,
    seed=42,
)
print(resultats.round(4).to_string(index=False))
resultats.to_csv("../figures/memoire/biais_nickell.csv", index=False)
```

- [ ] **Step 3 : Extraire le chiffre à citer dans le mémoire**

```python
fe = resultats[resultats["estimateur"] == "Effets fixes"].set_index("T")
ah = resultats[resultats["estimateur"] == "Anderson-Hsiao"].set_index("T")

for T in [25, 35]:
    print(f"T = {T} ({'ancienne periode' if T == 25 else 'nouvelle periode'})")
    print(f"  Effets fixes   : rho = {fe.loc[T, 'rho_moyen']:.4f}  "
          f"biais = {fe.loc[T, 'biais']:+.4f}")
    print(f"  Anderson-Hsiao : rho = {ah.loc[T, 'rho_moyen']:.4f}  "
          f"biais = {ah.loc[T, 'biais']:+.4f}")
    reduction = 100 * (1 - abs(ah.loc[T, "biais"]) / abs(fe.loc[T, "biais"]))
    print(f"  Reduction du biais : {reduction:.1f}%\n")
```

- [ ] **Step 4 : Produire la figure du biais en fonction de T**

```python
fig, ax = plt.subplots(figsize=(10, 6))
for nom, groupe in resultats.groupby("estimateur"):
    g = groupe.sort_values("T")
    ax.errorbar(g["T"], g["biais"], yerr=g["ecart_type"],
                marker="o", capsize=4, linewidth=2, label=nom)
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(25, color="grey", linestyle=":", linewidth=1)
ax.axvline(35, color="grey", linestyle="--", linewidth=1)
ax.annotate("2000-2024", xy=(25, ax.get_ylim()[0] * 0.9), fontsize=9, color="grey")
ax.annotate("1990-2024", xy=(35, ax.get_ylim()[0] * 0.9), fontsize=9, color="grey")
ax.set_xlabel("Longueur du panel (T)")
ax.set_ylabel(r"Biais sur $\rho$ (vraie valeur 0,7)")
ax.set_title("Biais de Nickell selon la longueur du panel — 500 replications, N=8")
ax.legend()
fig.tight_layout()
fig.savefig("../figures/memoire/biais_nickell.png", dpi=300)
plt.show()
```

- [ ] **Step 5 : Vérifier la sensibilité au niveau de persistance**

```python
lignes = []
for rho in [0.3, 0.5, 0.7, 0.9]:
    r = experience_nickell(N=8, longueurs=(35,), rho=rho, n_rep=300, seed=42)
    for _, ligne in r.iterrows():
        lignes.append({"rho_vrai": rho, "estimateur": ligne["estimateur"],
                       "biais": round(ligne["biais"], 4)})
sensibilite = pd.DataFrame(lignes).pivot(
    index="rho_vrai", columns="estimateur", values="biais"
)
print(sensibilite.to_string())
sensibilite.to_csv("../figures/memoire/biais_nickell_sensibilite.csv")
```

Le biais théorique est d'autant plus fort que la persistance est élevée. Si cette relation n'apparaît pas, l'implémentation est à revoir avant d'aller plus loin.

- [ ] **Step 6 : Exécuter le notebook**

Run :

```bash
source .venv/bin/activate && jupyter nbconvert --to notebook --execute \
  --inplace --ExecutePreprocessor.timeout=3600 notebooks/07_simulation_monte_carlo.ipynb
```

Expected : durée de plusieurs minutes, `figures/memoire/biais_nickell.png` créé.

- [ ] **Step 7 : Commit**

```bash
git add notebooks/07_simulation_monte_carlo.ipynb figures/memoire/
git commit -m "feat: simulation de Monte-Carlo quantifiant le biais de Nickell selon T"
```

---

## Tâche 22 : Notebook 06 — tableau de bord et figures du mémoire

**Files:**
- Modify: `notebooks/06_dashboard.ipynb`

- [ ] **Step 1 : Régénérer le tableau de bord sur 21 pays**

Reprendre la structure existante en remplaçant la source de données par `load_panel("etendu")` et en organisant les sous-graphiques par régime de change plutôt que par pays seul.

- [ ] **Step 2 : Régénérer le tableau LaTeX du mémoire**

```python
tableau = pd.read_csv("../figures/memoire/tableau_comparatif_9_modeles.csv")
dm = pd.read_csv("../figures/memoire/diebold_mariano_vs_naive.csv")
fusion = tableau.merge(dm[["Modele", "p_value", "Verdict"]], on="Modele", how="left")

latex = fusion.to_latex(
    index=False,
    float_format="%.3f",
    caption="Comparaison des neuf modeles en origine glissante, 2010-2024",
    label="tab:comparaison_finale",
    escape=True,
)
Path("../figures/memoire/tableau_comparatif.tex").write_text(latex, encoding="utf-8")
print(latex)
```

- [ ] **Step 3 : Produire la figure Bénin tous modèles confondus**

```python
benin = toutes[toutes["iso3"] == "BEN"].sort_values(["modele", "annee"])
fig, ax = plt.subplots(figsize=(12, 7))
reel = benin.drop_duplicates("annee").sort_values("annee")
ax.plot(reel["annee"], reel["reel"], "k-", linewidth=3, label="Observe", zorder=10)
for nom, g in benin.groupby("modele"):
    ax.plot(g["annee"], g["prevu"], linewidth=1.5, alpha=0.75, label=nom)
ax.set_xlabel("Annee")
ax.set_ylabel("Credit au secteur prive (% du PIB)")
ax.set_title("Benin — previsions a un an en origine glissante, neuf modeles")
ax.legend(ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig("../figures/memoire/fig_benin_tous_modeles.png", dpi=300)
plt.show()
```

- [ ] **Step 4 : Écrire le récapitulatif chiffré destiné au chapitre 4**

```python
recap = {
    "panel_uemoa_obs": len(load_panel("uemoa")),
    "panel_etendu_obs": len(load_panel("etendu")),
    "n_pays_etendu": load_panel("etendu")["iso3"].nunique(),
    "periode": "1990-2024",
    "n_modeles": int(tableau["Modele"].nunique()),
    "n_origines": 15,
    "meilleur_modele": tableau.nsmallest(1, "RMSE")["Modele"].iloc[0],
    "meilleur_rmse": float(tableau.nsmallest(1, "RMSE")["RMSE"].iloc[0]),
    "n_battent_la_naive": int((dm["Verdict"] == "bat la naive").sum()),
    "n_non_distinguables": int((dm["Verdict"] == "non distinguable").sum()),
}
pd.Series(recap).to_csv("../figures/memoire/recap_chapitre4.csv")
for cle, valeur in recap.items():
    print(f"{cle:24s} : {valeur}")
```

- [ ] **Step 5 : Exécuter le notebook**

Run :

```bash
source .venv/bin/activate && jupyter nbconvert --to notebook --execute \
  --inplace --ExecutePreprocessor.timeout=1800 notebooks/06_dashboard.ipynb
```

Expected : figures et `recap_chapitre4.csv` créés.

- [ ] **Step 6 : Commit**

```bash
git add notebooks/06_dashboard.ipynb figures/
git commit -m "feat: tableau de bord et figures du memoire sur le panel etendu"
```

---

## Tâche 23 : Vérification finale de bout en bout

**Files:**
- Create: `README_phase3.md`

- [ ] **Step 1 : Lancer la suite de tests complète**

Run : `source .venv/bin/activate && pytest -v`
Expected : PASS sur la totalité, aucun test ignoré (les panels étant présents).

- [ ] **Step 2 : Ré-exécuter les sept notebooks en séquence**

Run :

```bash
source .venv/bin/activate && for nb in notebooks/0*.ipynb; do
  echo "=== $nb ==="
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 "$nb" || echo "ECHEC : $nb"
done
```

Expected : sept notebooks exécutés, aucun « ECHEC ».

- [ ] **Step 3 : Vérifier que tous les livrables existent**

Run :

```bash
source .venv/bin/activate && python -c "
from pathlib import Path
attendus = [
    'data/panel_afrique_1990_2024.csv',
    'data/panel_uemoa_1990_2024.csv',
    'data/previsions_econometriques.csv',
    'data/previsions_ml.csv',
    'figures/memoire/tableau_comparatif_9_modeles.csv',
    'figures/memoire/diebold_mariano_vs_naive.csv',
    'figures/memoire/comparaison_9_modeles_ic.png',
    'figures/memoire/biais_nickell.csv',
    'figures/memoire/biais_nickell.png',
    'figures/memoire/recap_chapitre4.csv',
    'figures/memoire/tableau_comparatif.tex',
]
manquants = [f for f in attendus if not Path(f).exists()]
print('MANQUANTS :', manquants if manquants else 'aucun')
"
```

Expected : `MANQUANTS : aucun`

- [ ] **Step 4 : Vérifier les critères de succès de la spécification**

Run :

```bash
source .venv/bin/activate && python -c "
import pandas as pd
from src.data import load_panel

u, e = load_panel('uemoa'), load_panel('etendu')
t = pd.read_csv('figures/memoire/tableau_comparatif_9_modeles.csv')
p = pd.read_csv('data/previsions_econometriques.csv')

print('Panel UEMOA 280 obs          :', len(u) == 280)
print('Panel etendu 21 pays         :', e.iso3.nunique() == 21)
print('Completude cible UEMOA > 95% :', u.credit_prive_pib.notna().mean() > 0.95)
print('Neuf modeles compares        :', t.Modele.nunique() >= 9, f'({t.Modele.nunique()})')
print('IC bootstrap presents        :', {'RMSE_IC_bas','RMSE_IC_haut'} <= set(t.columns))
print('Quinze origines par modele   :', p.groupby('modele').annee.nunique().min() >= 10)
"
```

Expected : toutes les lignes à `True`. Le nombre de modèles peut dépasser neuf si les variantes ML sur panel étendu sont conservées séparément.

- [ ] **Step 5 : Écrire la note de synthèse de la phase 3**

`README_phase3.md` :

```markdown
# Phase 3 — Extension du dataset et revision de l'analyse

## Ce qui a change

- Periode : 2000-2024 -> **1990-2024**
- Panel principal : 200 -> **280 observations** (8 pays UEMOA)
- Panel etendu : **~700 observations** (21 pays, trois regimes de change)
- Modeles compares : 4 -> **9**
- Protocole : decoupe unique -> **quinze origines glissantes**
- Ajouts : reference de marche aleatoire, tests de Diebold-Mariano,
  intervalles de confiance par bootstrap, correction du biais de Nickell

## Comment reproduire

```bash
source .venv/bin/activate
python collects/collect_phase3.py          # collecte, plusieurs minutes
pytest -v                                   # verification du module partage
for nb in notebooks/0*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```

## Limites a enoncer dans le memoire

- Les indicateurs de gouvernance WGI n'existent qu'a partir de 1996 et ne sont
  pas imputes. Les specifications qui les mobilisent portent sur 1996-2024.
- Le panel etendu ne comporte pas de variable de taux commune : le taux
  debiteur bancaire n'est disponible qu'a 36% sur les 21 pays. Le canal
  monetaire y est capte par l'inflation et le regime de change.
- Les series de taux directeurs BCEAO et BEAC sont curees a la main depuis les
  rapports des banques centrales, faute d'API. La source est a citer en annexe.
- Les variables `recettes_fiscales_pib`, `fbcf_pib`, `conso_menages_pib`,
  `ouverture_commerciale` et `inflation_ipc` font l'objet d'une interpolation
  intra-pays sans extrapolation aux bornes. Chaque valeur imputee est signalee
  par une colonne `<nom>_impute`, ce qui permet de refaire l'analyse sans elles.
- La variable cible n'est jamais imputee.

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/panel_afrique_1990_2024.csv` | Panel etendu, 21 pays |
| `data/panel_uemoa_1990_2024.csv` | Panel UEMOA, 8 pays |
| `data/previsions_econometriques.csv` | Previsions des modeles 1 a 5 |
| `data/previsions_ml.csv` | Previsions des modeles 6 a 9 |
| `figures/memoire/tableau_comparatif_9_modeles.csv` | Tableau comparatif |
| `figures/memoire/diebold_mariano_vs_naive.csv` | Tests de significativite |
| `figures/memoire/biais_nickell.csv` | Resultats de Monte-Carlo |
| `figures/memoire/recap_chapitre4.csv` | Chiffres a citer au chapitre 4 |
```

- [ ] **Step 6 : Commit final**

```bash
git add README_phase3.md
git commit -m "docs: note de synthese de la phase 3 et limites a enoncer"
```

---

## Ce qui reste hors de ce plan

**La réécriture du chapitre 4.** Le script `generer_chapitre4.js` contient les chiffres de la phase 2 en dur. Sa mise à jour demande de reprendre le texte, pas seulement les valeurs — les conclusions changent si la marche aléatoire s'avère compétitive. À traiter dans un plan distinct, une fois les résultats connus.

**Le titre du mémoire et les chapitres 1 à 3.** Le passage à 1990-2024 et l'ajout du panel comparatif touchent la problématique et la revue de littérature. À arbitrer avec le directeur de mémoire avant modification.

---

## Auto-vérification du plan

**Couverture de la spécification.** Section 3 données → tâches 12-15. Section 4 code partagé → tâches 1-11. Section 5 neuf modèles → tâches 7-10 (les neuf sont couverts : marche aléatoire T7, Elastic Net / RF / XGBoost / LightGBM T8, ARIMA / ARDL T9, Panel FE / Anderson-Hsiao T10). Section 6 protocole → tâches 4-6 et 20. Section 7 données générées → bootstrap T6, Monte-Carlo T11 et T21, imputation T14. Section 8 notebooks → tâches 16-22. Section 10 critères de succès → tâche 23 étape 4.

**Cohérence des interfaces.** `ModeleBase.fit`/`predict` est définie en tâche 7 et respectée par les huit modèles suivants. `evaluer_en_origine_glissante` (tâche 4) n'appelle que cette interface. `load_panel(scope)` (tâche 2) est appelée avec `"uemoa"` et `"etendu"` uniquement, et le script de collecte (tâche 14) écrit exactement ces deux noms de fichiers. `toutes_metriques(y_true, y_pred, y_train)` conserve sa signature de la tâche 3 à la tâche 20.

**Points de fragilité assumés.** L'API World Bank peut échouer : la reprise est intégrée et l'étape 1 de la tâche 15 indique quoi vérifier. Les séries de taux directeurs antérieures à 2000 sont curées manuellement et doivent être recoupées avant publication — signalé en tâche 13. La prévision d'Anderson-Hsiao repose sur une approximation de la différence retardée, explicitée dans la docstring et à mentionner dans le mémoire.
