"""Protocole d'evaluation : metriques, origine glissante, tests de significativite."""

import logging

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_N_REECHANTILLONS,
    BOOTSTRAP_TAILLE_BLOC,
    CIBLE,
    HORIZON_PREVISION,
    ORIGINE_FINALE,
    ORIGINE_INITIALE,
    RANDOM_STATE,
    SEUIL_SIGNIFICATIVITE,
)

logger = logging.getLogger(__name__)

# Metriques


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
    """Racine de l'erreur quadratique moyenne.

    Args:
        y_true: Valeurs observees.
        y_pred: Valeurs predites, de meme dimension.

    Returns:
        La racine de la moyenne des carres des ecarts.
    """
    y_true, y_pred = _paire_valide(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    """Erreur absolue moyenne.

    Moins sensible aux valeurs extremes que le RMSE.

    Args:
        y_true: Valeurs observees.
        y_pred: Valeurs predites, de meme dimension.

    Returns:
        La moyenne des ecarts en valeur absolue.
    """
    y_true, y_pred = _paire_valide(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred) -> float:
    """Coefficient de determination.

    Args:
        y_true: Valeurs observees.
        y_pred: Valeurs predites, de meme dimension.

    Returns:
        La part de variance expliquee, negative si le modele fait moins bien
        que la moyenne de l'echantillon. Retourne NaN si la cible est constante.
    """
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


def echelle_naive_panel(
    df: pd.DataFrame, cible: str = CIBLE, group_col: str = "iso3", time_col: str = "annee"
) -> float:
    """Echelle de la MASE calculee a l'interieur de chaque pays.

    Concatener les series nationales avant de les differencier ferait passer
    la difference d'un pays au suivant pour une variation annuelle, ce qui
    gonfle le denominateur et flatte toutes les MASE du tableau. Les
    differences sont donc prises pays par pays, puis mises en commun.

    Args:
        df: Panel d'apprentissage.
        cible: Colonne dont on mesure les variations.
        group_col: Colonne identifiant le pays.
        time_col: Colonne temporelle.

    Returns:
        La moyenne des variations annuelles en valeur absolue.
    """
    ordonne = df.sort_values([group_col, time_col])
    diffs = ordonne.groupby(group_col, observed=True)[cible].diff().abs()
    diffs = diffs[np.isfinite(diffs)]
    if diffs.empty:
        raise ValueError("aucune variation annuelle exploitable")
    denom = float(diffs.mean())
    if denom == 0:
        raise ValueError("serie d'apprentissage constante : echelle naive nulle")
    return denom


def _echelle(y_train) -> float:
    """Accepte soit une serie d'apprentissage, soit une echelle deja calculee."""
    if np.isscalar(y_train):
        valeur = float(y_train)
        if valeur <= 0:
            raise ValueError(f"echelle naive non positive : {valeur}")
        return valeur
    return echelle_naive(y_train)


def mase(y_true, y_pred, y_train) -> float:
    """Erreur absolue moyenne mise a l'echelle de la prevision naive.

    Vaut 1 lorsque le modele fait aussi bien que la marche aleatoire,
    moins de 1 lorsqu'il fait mieux.

    `y_train` peut etre une serie d'apprentissage, dont l'echelle est alors
    calculee sur place, ou directement une echelle deja obtenue par
    `echelle_naive_panel`.
    """
    return mae(y_true, y_pred) / _echelle(y_train)


def toutes_metriques(y_true, y_pred, y_train) -> dict[str, float]:
    """Calcule les cinq metriques du protocole d'evaluation.

    Args:
        y_true: Valeurs observees sur l'echantillon de test.
        y_pred: Valeurs predites, de meme dimension.
        y_train: Serie d'apprentissage, servant d'echelle a la MASE.

    Returns:
        Dictionnaire indexe par RMSE, MAE, R2, MAPE et MASE.
    """
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R2": r2(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train),
    }


# Protocole a origine glissante
HORIZON = HORIZON_PREVISION


def origines_glissantes(
    premiere_origine: int = ORIGINE_INITIALE, derniere_origine: int = ORIGINE_FINALE
):
    """Genere les couples (derniere annee d'apprentissage, annee predite).

    Fenetre extensible : le debut de l'echantillon d'apprentissage reste fixe,
    seule sa fin avance. Chaque annee predite est strictement posterieure a
    l'echantillon d'apprentissage, ce qui exclut toute fuite d'information.
    """
    if derniere_origine < premiere_origine:
        raise ValueError(f"intervalle vide : {premiere_origine} > {derniere_origine}")
    for annee_test in range(premiere_origine, derniere_origine + 1):
        yield (annee_test - HORIZON, annee_test)


def evaluer_en_origine_glissante(
    modele,
    df: pd.DataFrame,
    cible: str = CIBLE,
    premiere_origine: int = ORIGINE_INITIALE,
    derniere_origine: int = ORIGINE_FINALE,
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
        except Exception:  # noqa: BLE001 - on journalise et on poursuit
            logger.exception("%s: forecast origin %d failed", modele.name, annee_test)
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


# Test de Diebold-Mariano


def diebold_mariano(e1, e2, h: int = 1, perte: str = "quadratique") -> tuple[float, float]:
    """Compare la precision predictive de deux modeles.

    Hypothese nulle : les deux modeles ont la meme perte esperee.
    Une statistique negative indique que le premier modele est le meilleur.

    La variance du differentiel de perte est estimee par un noyau de Bartlett
    tronque a h-1 retards, ce qui corrige l'autocorrelation induite par un
    horizon superieur a un.

    Retourne (statistique, p-valeur bilaterale). Retourne (nan, nan) si le
    differentiel de perte est degenere - cas de deux modeles identiques.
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

    return _statistique_dm(_differentiel_perte(e1, e2, perte), h)


def _differentiel_perte(e1: np.ndarray, e2: np.ndarray, perte: str) -> np.ndarray:
    """Differentiel de perte entre deux vecteurs d'erreurs."""
    if perte == "quadratique":
        return e1**2 - e2**2
    if perte == "absolue":
        return np.abs(e1) - np.abs(e2)
    raise ValueError(f"perte inconnue : {perte!r}")


def _statistique_dm(d: np.ndarray, h: int) -> tuple[float, float]:
    """Statistique de Diebold-Mariano a partir du differentiel de perte."""
    n = d.size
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


def diebold_mariano_panel(
    e1,
    e2,
    periodes,
    h: int = 1,
    perte: str = "quadratique",
) -> tuple[float, float, int]:
    """Test de Diebold-Mariano adapte a un panel.

    Applique tel quel a un panel empile, le test traite chaque couple
    (pays, annee) comme une observation independante. Les pays d'une meme
    union monetaire subissent des chocs communs, ce que le test CD de Pesaran
    etablit sur ce panel : la variance du differentiel de perte est alors
    sous-estimee et la p-valeur trop favorable au rejet.

    Le differentiel de perte est donc d'abord moyenne sur les pays a
    l'interieur de chaque annee. La statistique porte ensuite sur la serie
    temporelle ainsi obtenue, dont les termes sont bien independants sous
    l'hypothese nulle.

    Args:
        e1: Erreurs du premier modele.
        e2: Erreurs du second modele, meme ordre.
        periodes: Annee de chaque observation, meme ordre.
        h: Horizon de prevision.
        perte: 'quadratique' ou 'absolue'.

    Returns:
        Le triplet (statistique, p-valeur bilaterale, nombre de periodes).
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    periodes = np.asarray(periodes)
    if not (e1.shape == e2.shape == periodes.shape):
        raise ValueError(f"dimensions incompatibles : {e1.shape}, {e2.shape}, {periodes.shape}")
    garde = np.isfinite(e1) & np.isfinite(e2)
    e1, e2, periodes = e1[garde], e2[garde], periodes[garde]

    d = _differentiel_perte(e1, e2, perte)
    par_periode = pd.Series(d).groupby(periodes).mean().sort_index()
    if par_periode.size < 3:
        raise ValueError("au moins trois periodes sont necessaires")

    stat, p = _statistique_dm(par_periode.to_numpy(), h)
    return (stat, p, int(par_periode.size))


def tests_dm_contre_reference(
    previsions: pd.DataFrame,
    nom_reference: str = "Marche aleatoire",
    seuil: float = SEUIL_SIGNIFICATIVITE,
    h: int = HORIZON_PREVISION,
) -> pd.DataFrame:
    """Confronte chaque modele a la reference sur un perimetre unique.

    Le perimetre est celui du tableau passe en argument : la fonction refuse
    de comparer des modeles qui ne couvrent pas les memes couples
    (pays, annee) que la reference. C'est la garantie qu'un RMSE calcule sur
    un pays ne sera jamais teste contre un RMSE calcule sur huit.

    Args:
        previsions: Table longue aux colonnes iso3, annee, reel, prevu, modele.
        nom_reference: Modele servant de reference, la prevision naive.
        seuil: Seuil de significativite du verdict.
        h: Horizon de prevision.

    Returns:
        Un tableau par modele, avec la statistique et la p-valeur du test
        empile, celles du test agrege par annee, le verdict et l'effectif.
    """
    colonnes = {"iso3", "annee", "reel", "prevu", "modele"}
    manquantes = colonnes - set(previsions.columns)
    if manquantes:
        raise KeyError(f"colonnes absentes : {sorted(manquantes)}")

    donnees = previsions.dropna(subset=["reel", "prevu"])
    reference = donnees[donnees.modele == nom_reference].set_index(["iso3", "annee"])
    if reference.empty:
        raise ValueError(f"reference absente du tableau : {nom_reference!r}")

    lignes = []
    for nom, groupe in donnees.groupby("modele"):
        if nom == nom_reference:
            continue
        g = groupe.set_index(["iso3", "annee"])
        commun = g.index.intersection(reference.index)
        if len(commun) < 3:
            continue
        if len(commun) != len(reference):
            raise ValueError(
                f"{nom} ne couvre que {len(commun)} des {len(reference)} observations "
                "de la reference : construire un tableau par perimetre avant d'appeler "
                "cette fonction"
            )
        e_modele = (g.loc[commun, "reel"] - g.loc[commun, "prevu"]).to_numpy()
        e_naif = (reference.loc[commun, "reel"] - reference.loc[commun, "prevu"]).to_numpy()
        annees = np.array([annee for _, annee in commun])

        stat, p = diebold_mariano(e_modele, e_naif, h=h)
        n_pays = len({iso3 for iso3, _ in commun})
        if n_pays > 1:
            stat_a, p_a, n_periodes = diebold_mariano_panel(e_modele, e_naif, annees, h=h)
        else:
            stat_a, p_a, n_periodes = stat, p, len(commun)

        # Le verdict s'appuie sur le test agrege des qu'il y a plusieurs pays :
        # c'est le seul des deux qui tienne compte de la dependance transversale.
        stat_retenue, p_retenue = (stat_a, p_a) if n_pays > 1 else (stat, p)
        if not np.isfinite(stat_retenue):
            verdict = "indetermine"
        elif p_retenue < seuil and stat_retenue < 0:
            verdict = "bat la naive"
        elif p_retenue < seuil and stat_retenue > 0:
            verdict = "battu par la naive"
        else:
            verdict = "non distinguable"

        lignes.append(
            {
                "Modele": nom,
                "DM_empile": round(stat, 3),
                "p_empile": round(p, 4),
                "DM_agrege": round(stat_a, 3),
                "p_agrege": round(p_a, 4),
                "Verdict": verdict,
                "N_obs": len(commun),
                "N_pays": n_pays,
                "N_periodes": n_periodes,
            }
        )
    if not lignes:
        raise RuntimeError("aucun modele comparable a la reference")
    return pd.DataFrame(lignes).sort_values("DM_agrege").reset_index(drop=True)


# Bootstrap par blocs


def bootstrap_blocs_ic(
    y_true,
    y_pred,
    statistique,
    taille_bloc: int = BOOTSTRAP_TAILLE_BLOC,
    n_boot: int = BOOTSTRAP_N_REECHANTILLONS,
    alpha: float = BOOTSTRAP_ALPHA,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Intervalle de confiance par bootstrap par blocs mobiles.

    Le reechantillonnage porte sur des blocs contigus, ce qui preserve
    l'autocorrelation des series temporelles - un bootstrap i.i.d. la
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


def bootstrap_annees_ic(
    y_true,
    y_pred,
    periodes,
    statistique,
    n_boot: int = BOOTSTRAP_N_REECHANTILLONS,
    alpha: float = BOOTSTRAP_ALPHA,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Intervalle de confiance par reechantillonnage des annees entieres.

    Sur un panel, l'unite de reechantillonnage pertinente est l'annee et non
    l'observation : les pays d'une meme annee subissent des chocs communs, et
    les tirer separement reviendrait a les traiter comme independants. Chaque
    tirage retient donc toutes les observations des annees tirees au sort.

    Args:
        y_true: Valeurs observees.
        y_pred: Valeurs predites.
        periodes: Annee de chaque observation.
        statistique: Fonction (y_true, y_pred) a rechantillonner.
        n_boot: Nombre de reechantillons.
        alpha: Niveau de l'intervalle.
        seed: Graine du generateur.

    Returns:
        Les bornes basse et haute de l'intervalle de confiance.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    periodes = np.asarray(periodes)
    garde = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred, periodes = y_true[garde], y_pred[garde], periodes[garde]

    annees = np.unique(periodes)
    if annees.size < 3:
        raise ValueError(f"au moins trois annees sont necessaires, recu {annees.size}")
    positions = {a: np.flatnonzero(periodes == a) for a in annees}

    rng = np.random.default_rng(seed)
    valeurs = []
    for _ in range(n_boot):
        tirage = rng.choice(annees, size=annees.size, replace=True)
        idx = np.concatenate([positions[a] for a in tirage])
        try:
            valeurs.append(statistique(y_true[idx], y_pred[idx]))
        except (ValueError, ZeroDivisionError):
            continue
    if len(valeurs) < n_boot // 2:
        raise RuntimeError("trop de reechantillons degeneres")

    bas = float(np.percentile(valeurs, 100 * alpha / 2))
    haut = float(np.percentile(valeurs, 100 * (1 - alpha / 2)))
    return (bas, haut)


def tableau_comparatif(
    previsions: pd.DataFrame,
    echelle_mase: float,
    n_min: int = 5,
    taille_bloc: int | None = None,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Construit le tableau de metriques d'un perimetre donne.

    L'intervalle de confiance du RMSE est obtenu par reechantillonnage des
    annees entieres lorsque le perimetre comporte plusieurs pays, et par
    blocs mobiles lorsqu'il n'en comporte qu'un.

    Args:
        previsions: Table longue aux colonnes iso3, annee, reel, prevu, modele.
        echelle_mase: Denominateur de la MASE, issu de `echelle_naive_panel`.
        n_min: Effectif minimal pour qu'un modele figure au tableau.
        taille_bloc: Taille de bloc du bootstrap en perimetre mono-pays.
        seed: Graine du generateur.

    Returns:
        Un tableau trie par RMSE croissant.
    """
    donnees = previsions.dropna(subset=["reel", "prevu"])
    lignes = []
    for nom, groupe in donnees.groupby("modele"):
        y = groupe["reel"].to_numpy()
        p = groupe["prevu"].to_numpy()
        if len(y) < n_min:
            continue
        metriques = toutes_metriques(y, p, echelle_mase)
        if groupe["iso3"].nunique() > 1:
            bas, haut = bootstrap_annees_ic(y, p, groupe["annee"].to_numpy(), rmse, seed=seed)
        else:
            bloc = taille_bloc or max(2, len(y) // 4)
            bas, haut = bootstrap_blocs_ic(y, p, rmse, taille_bloc=bloc, seed=seed)
        lignes.append(
            {
                "Modele": nom,
                **{k: round(v, 3) for k, v in metriques.items()},
                "RMSE_IC_bas": round(bas, 3),
                "RMSE_IC_haut": round(haut, 3),
                "N": len(groupe),
            }
        )
    if not lignes:
        raise RuntimeError("aucun modele exploitable")
    return pd.DataFrame(lignes).sort_values("RMSE").reset_index(drop=True)
