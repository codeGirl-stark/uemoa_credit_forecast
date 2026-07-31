"""Tests de fumee du pipeline complet.

Le canevas impose un test de fumee couvrant l'enchainement integral des etapes
en mode dry-run, sans effet de bord ni appel reseau.
"""

import json
import sys
from pathlib import Path

import pytest

from src import config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import run_pipeline  # noqa: E402


def test_le_pipeline_complet_passe_en_dry_run():
    assert run_pipeline.main(["--step", "all", "--dry-run"]) == 0


@pytest.mark.parametrize("etape", ["collect", "prepare", "train", "evaluate"])
def test_chaque_etape_passe_isolement_en_dry_run(etape):
    assert run_pipeline.main(["--step", etape, "--dry-run"]) == 0


def test_le_pipeline_refuse_une_etape_inconnue():
    with pytest.raises(SystemExit):
        run_pipeline.main(["--step", "inexistante"])


def test_les_etapes_declarees_correspondent_aux_routines():
    routines = {"collect", "prepare", "train", "evaluate"}
    assert set(run_pipeline.ETAPES) == routines | {"all"}


def test_prepare_signale_un_panel_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOSSIER_DATA", tmp_path)
    assert run_pipeline.etape_prepare(dry_run=True) is False


def test_collect_signale_un_script_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RACINE_PROJET", tmp_path)
    assert run_pipeline.etape_collect(dry_run=True) is False


def test_le_journal_des_transformations_est_alimente(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOSSIER_PROCESSED", tmp_path)
    run_pipeline._journaliser_transformation("test", "a.csv", "b.csv")
    contenu = (tmp_path / config.FICHIER_LOG_TRANSFORMATIONS).read_text(encoding="utf-8")
    assert "test" in contenu
    assert "source=a.csv" in contenu
    assert "cible=b.csv" in contenu


def test_les_hyperparametres_extraits_sont_serialisables():
    from src.models import ElasticNetModel, MarcheAleatoire, RandomForestModel

    for classe in (MarcheAleatoire, RandomForestModel, ElasticNetModel):
        modele = classe()
        # Sans ajustement, _estimateur est absent : le cas doit etre gere.
        hp = run_pipeline._hyperparametres_de(modele)
        assert "type" in hp
        json.dumps(hp)


def test_les_hyperparametres_du_pipeline_elastic_net_sont_serialisables():
    """Verifie la serialisation des hyperparametres d'un pipeline sklearn.

    Un pipeline expose des listes contenant des estimateurs, que le seul
    controle de type laisserait passer vers json.dumps.
    """
    import numpy as np
    import pandas as pd

    from src.models import ElasticNetModel

    rng = np.random.default_rng(config.RANDOM_STATE)
    df = pd.DataFrame(
        {
            "iso3": ["BEN"] * 40,
            "annee": range(1990, 2030),
            config.CIBLE: rng.normal(15, 3, 40),
            "pib_croissance": rng.normal(4, 2, 40),
        }
    )
    modele = ElasticNetModel(features=["pib_croissance", "annee"]).fit(df)
    hp = run_pipeline._hyperparametres_de(modele)
    json.dumps(hp)
    assert hp["type"] == "Elastic Net"


def test_la_graine_est_unique_dans_le_projet():
    """Le canevas impose une seule constante de graine, jamais redefinie."""
    racine = Path(__file__).resolve().parent.parent
    fautifs = []
    for chemin in (racine / "src").glob("*.py"):
        if chemin.name == "config.py":
            continue
        texte = chemin.read_text(encoding="utf-8")
        if "random_state=42" in texte or "seed=42" in texte or "seed: int = 42" in texte:
            fautifs.append(chemin.name)
    assert not fautifs, f"graine ecrite en dur dans : {fautifs}"


def test_aucun_print_dans_les_modules_de_production():
    """Le canevas reserve print() aux carnets et au debogage temporaire.

    Les collecteurs des phases 1 et 2 sont exclus : ils sont conserves en
    l'etat comme trace historique de la demarche et ne sont plus modifies.
    """
    racine = Path(__file__).resolve().parent.parent
    heritage = {"download_data.py", "collect_phase2.py"}
    fautifs = []
    for dossier in ("src", "collects"):
        for chemin in (racine / dossier).glob("*.py"):
            if chemin.name in heritage:
                continue
            for numero, ligne in enumerate(
                chemin.read_text(encoding="utf-8").splitlines(), start=1
            ):
                nu = ligne.strip()
                if nu.startswith("print(") or (" print(" in nu and not nu.startswith("#")):
                    fautifs.append(f"{chemin.name}:{numero}")
    assert not fautifs, f"print() trouve dans : {fautifs}"


def test_aucun_chemin_absolu_dans_le_code():
    """Le canevas impose pathlib et des chemins relatifs depuis la racine."""
    racine = Path(__file__).resolve().parent.parent
    heritage = {"download_data.py", "collect_phase2.py"}
    fautifs = []
    for dossier in ("src", "collects"):
        for chemin in (racine / dossier).glob("*.py"):
            if chemin.name in heritage:
                continue
            texte = chemin.read_text(encoding="utf-8")
            if "/home/" in texte or "C:\\" in texte:
                fautifs.append(chemin.name)
    assert not fautifs, f"chemin absolu trouve dans : {fautifs}"
