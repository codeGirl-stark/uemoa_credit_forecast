"""Orchestrateur en ligne de commande du pipeline complet.

Enchaine la collecte des donnees, l'entrainement des modeles et l'evaluation
comparative. Chaque etape est isolee et peut etre lancee separement, ce qui
permet de reprendre le traitement sans tout rejouer.

Usage :
    python src/run_pipeline.py --step all
    python src/run_pipeline.py --step collect
    python src/run_pipeline.py --step all --dry-run

Le mode dry-run verifie l'enchainement des etapes et la presence des entrees
sans lancer aucun appel reseau ni aucune estimation. Il sert de test de fumee.
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ETAPES = ("collect", "prepare", "train", "evaluate", "all")


def _journaliser_transformation(operation: str, source: str, cible: str) -> None:
    """Ajoute une ligne au journal des transformations de donnees.

    Args:
        operation: Nature de la transformation appliquee.
        source: Chemin du fichier lu.
        cible: Chemin du fichier ecrit.
    """
    config.DOSSIER_PROCESSED.mkdir(parents=True, exist_ok=True)
    journal = config.DOSSIER_PROCESSED / config.FICHIER_LOG_TRANSFORMATIONS
    horodatage = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with journal.open("a", encoding="utf-8") as f:
        f.write(f"{horodatage} | {operation} | source={source} | cible={cible}\n")


def etape_collect(dry_run: bool = False) -> bool:
    """Collecte les donnees depuis les API publiques.

    Args:
        dry_run: Si vrai, verifie seulement que le script de collecte existe.

    Returns:
        Vrai si l'etape est consideree comme reussie.
    """
    script = config.RACINE_PROJET / "collects" / "collect_phase3.py"
    if not script.exists():
        logger.error("collect script not found: %s", script)
        return False
    if dry_run:
        logger.info("[dry-run] collect: %s", script.name)
        return True

    sys.path.insert(0, str(script.parent))
    import collect_phase3

    collect_phase3.main()
    return True


def etape_prepare(dry_run: bool = False) -> bool:
    """Copie les panels bruts vers data/processed avant toute transformation.

    Le canevas impose que data/raw reste immuable : toute transformation
    ulterieure opere sur la copie, et chaque copie est journalisee.

    Args:
        dry_run: Si vrai, verifie seulement la presence des panels.

    Returns:
        Vrai si les deux panels sont disponibles.
    """
    import shutil

    attendus = [config.FICHIER_PANEL_UEMOA, config.FICHIER_PANEL_ETENDU]
    manquants = [n for n in attendus if not (config.DOSSIER_DATA / n).exists()]
    if manquants:
        logger.error("missing panels: %s", ", ".join(manquants))
        return False
    if dry_run:
        logger.info("[dry-run] prepare: %d panels available", len(attendus))
        return True

    config.DOSSIER_PROCESSED.mkdir(parents=True, exist_ok=True)
    for nom in attendus:
        src = config.DOSSIER_DATA / nom
        dst = config.DOSSIER_PROCESSED / nom
        shutil.copy2(src, dst)
        _journaliser_transformation("copie raw vers processed", str(src), str(dst))
        logger.info("copied %s to processed", nom)
    return True


def etape_train(dry_run: bool = False) -> bool:
    """Entraine les neuf modeles et enregistre les artefacts dans models/.

    Chaque modele est sauvegarde avec un horodatage, et les hyperparametres
    correspondants sont ecrits dans un fichier JSON lisible.

    Args:
        dry_run: Si vrai, verifie seulement que les modeles s'instancient.

    Returns:
        Vrai si l'etape est consideree comme reussie.
    """
    from src import models

    catalogue = [
        models.MarcheAleatoire,
        models.ArimaModel,
        models.ArdlModel,
        models.PanelFEModel,
        models.AndersonHsiaoModel,
        models.ElasticNetModel,
        models.RandomForestModel,
        models.XGBoostModel,
        models.LightGBMModel,
    ]
    if dry_run:
        noms = [c().name for c in catalogue]
        logger.info("[dry-run] train: %d models instantiated", len(noms))
        return True

    import joblib

    from src.data import add_lags, load_panel

    config.DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Le regime de change est pose par load_panel, qui le tire de config.
    uemoa = add_lags(load_panel("uemoa"), [config.CIBLE], lags=(1,))
    etendu = add_lags(load_panel("etendu"), [config.CIBLE], lags=(1,))
    features = [f for f in config.FEATURES_DEFAUT if f in etendu.columns]

    hyperparametres: dict[str, dict] = {}
    for classe in catalogue:
        sur_features = issubclass(classe, models.ModeleFeatures)
        modele = classe(features=features) if sur_features else classe()
        panel = etendu if sur_features else uemoa
        try:
            modele.fit(panel)
        except Exception:  # noqa: BLE001 - un modele en echec ne bloque pas les autres
            logger.exception("training failed for %s", modele.name)
            continue
        cle = modele.name.lower().replace(" ", "_").replace("-", "_")
        chemin = config.DOSSIER_MODELES / f"{cle}_{horodatage}.joblib"
        joblib.dump(modele, chemin)
        hyperparametres[modele.name] = _hyperparametres_de(modele)
        logger.info("saved %s", chemin.name)

    fichier_hp = config.DOSSIER_MODELES / f"hyperparametres_{horodatage}.json"
    fichier_hp.write_text(
        json.dumps(hyperparametres, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("saved %s", fichier_hp.name)
    return True


def _hyperparametres_de(modele) -> dict:
    """Extrait les hyperparametres d'un modele ajuste, sous forme serialisable.

    Args:
        modele: Instance de ModeleBase deja ajustee.

    Returns:
        Dictionnaire des hyperparametres, vide si le modele n'en expose pas.
    """
    estimateur = getattr(modele, "_estimateur", None)
    if estimateur is None:
        return {"type": modele.name, "parametres": {}}
    params = estimateur.get_params() if hasattr(estimateur, "get_params") else {}

    def serialisable(valeur) -> bool:
        """Teste la serialisabilite effective de la valeur.

        Un pipeline expose des listes contenant des estimateurs, que le seul
        controle de type laisserait passer.
        """
        try:
            json.dumps(valeur)
        except (TypeError, ValueError):
            return False
        return True

    retenus = {k: v for k, v in params.items() if serialisable(v)}
    return {"type": modele.name, "parametres": retenus}


def etape_evaluate(dry_run: bool = False) -> bool:
    """Verifie la presence des sorties d'evaluation attendues.

    L'evaluation elle-meme est conduite dans les carnets 03 a 06, qui produisent
    les fichiers de previsions et les tableaux comparatifs.

    Args:
        dry_run: Si vrai, ne fait que lister les fichiers attendus.

    Returns:
        Vrai si toutes les sorties attendues sont presentes.
    """
    attendus = [
        config.DOSSIER_DATA / "previsions_econometriques.csv",
        config.DOSSIER_DATA / "previsions_ml.csv",
        config.DOSSIER_FIGURES_MEMOIRE / "tableau_comparatif_benin.csv",
        config.DOSSIER_FIGURES_MEMOIRE / "tableau_comparatif_uemoa.csv",
        # Un fichier de tests par perimetre : metriques et p-valeurs doivent
        # porter sur les memes observations.
        config.DOSSIER_FIGURES_MEMOIRE / "diebold_mariano_benin.csv",
        config.DOSSIER_FIGURES_MEMOIRE / "diebold_mariano_uemoa.csv",
    ]
    manquants = [p.name for p in attendus if not p.exists()]
    if dry_run:
        logger.info(
            "[dry-run] evaluate: %d/%d outputs present",
            len(attendus) - len(manquants),
            len(attendus),
        )
        return True
    if manquants:
        logger.warning("missing outputs: %s", ", ".join(manquants))
        return False
    logger.info("all %d evaluation outputs present", len(attendus))
    return True


def main(argv: list[str] | None = None) -> int:
    """Point d'entree en ligne de commande.

    Args:
        argv: Arguments de la ligne de commande, sys.argv[1:] par defaut.

    Returns:
        Code de sortie du processus : 0 en cas de succes.
    """
    parser = argparse.ArgumentParser(description="Pipeline de prevision du credit bancaire UEMOA")
    parser.add_argument(
        "--step", choices=ETAPES, default="all", help="etape a executer (defaut : all)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="verifie l'enchainement sans effet de bord"
    )
    args = parser.parse_args(argv)

    config.creer_dossiers()

    routines = {
        "collect": etape_collect,
        "prepare": etape_prepare,
        "train": etape_train,
        "evaluate": etape_evaluate,
    }
    a_lancer = list(routines) if args.step == "all" else [args.step]

    logger.info("pipeline start: step=%s dry_run=%s", args.step, args.dry_run)
    for nom in a_lancer:
        logger.info("--- step %s ---", nom)
        if not routines[nom](dry_run=args.dry_run):
            logger.error("step %s failed", nom)
            return 1
    logger.info("pipeline finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
