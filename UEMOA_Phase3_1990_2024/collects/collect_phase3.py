"""Collecte de phase 3 : panel africain etendu sur 1990-2024.

Construit deux panels annuels emboites a partir des sources publiques, puis
les consolide en un fichier unique par perimetre.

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

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW = DATA_DIR / "raw" / "phase3"
RAW.mkdir(parents=True, exist_ok=True)

UEMOA = ["BEN", "BFA", "CIV", "GNB", "MLI", "NER", "SEN", "TGO"]
CEMAC = ["CMR", "CAF", "TCD", "COG", "GNQ", "GAB"]
FLOTTANT = ["GHA", "NGA", "GMB", "GIN", "SLE", "LBR", "CPV"]
PAYS = UEMOA + CEMAC + FLOTTANT

NOMS_PAYS = {
    "BEN": "Benin",
    "BFA": "Burkina Faso",
    "CIV": "Cote d'Ivoire",
    "GNB": "Guinee-Bissau",
    "MLI": "Mali",
    "NER": "Niger",
    "SEN": "Senegal",
    "TGO": "Togo",
    "CMR": "Cameroun",
    "CAF": "Rep. centrafricaine",
    "TCD": "Tchad",
    "COG": "Congo",
    "GNQ": "Guinee equatoriale",
    "GAB": "Gabon",
    "GHA": "Ghana",
    "NGA": "Nigeria",
    "GMB": "Gambie",
    "GIN": "Guinee",
    "SLE": "Sierra Leone",
    "LBR": "Liberia",
    "CPV": "Cap-Vert",
}

ANNEE_DEBUT = 1990
ANNEE_FIN = 2024
CIBLE = "credit_prive_pib"

# Codes verifies le 2026-07-29 sur les 21 pays. Le pourcentage indique la
# couverture mesuree sur les 735 cellules du panel etendu.
WB_INDICATEURS = {
    "FD.AST.PRVT.GD.ZS": "credit_prive_pib",  # 97% - CIBLE
    "FS.AST.PRVT.GD.ZS": "credit_prive_total_pib",  # 96%
    "FM.LBL.BMNY.GD.ZS": "masse_monetaire_m2_pib",  # 97%
    "NY.GDP.MKTP.KD.ZG": "pib_croissance",  # 100%
    "NY.GDP.PCAP.KD.ZG": "pib_par_habitant_croissance",  # 100%
    "FP.CPI.TOTL.ZG": "inflation_ipc",  # 93%
    "NE.TRD.GNFS.ZS": "ouverture_commerciale",  # 88%
    "BX.KLT.DINV.WD.GD.ZS": "ide_pib",  # 100%
    "SP.URB.TOTL.IN.ZS": "urbanisation",  # 100%
    "SP.POP.TOTL": "population_totale",  # 100%
    "SP.POP.GROW": "croissance_population",
    "NE.GDI.FTOT.ZS": "fbcf_pib",  # 84%
    "NE.CON.PRVT.ZS": "conso_menages_pib",  # 83%
    "GC.TAX.TOTL.GD.ZS": "recettes_fiscales_pib",  # lacunaire, conserve
}

# Indicateurs FMI DataMapper
IMF_INDICATEURS = {
    "NGDP_RPCH": "imf_pib_croissance",
    "PCPIPCH": "imf_inflation",
    "GGXCNL_NGDP": "imf_solde_budgetaire",
    "GGXWDG_NGDP": "imf_dette_publique",
    "BCA_NGDPD": "imf_balance_courante",
}

# Indicateurs WGI (World Bank source=3, prefixe GOV_WGI_)
# Disponibles a partir de 1996, biennaux jusqu'en 2002.
WGI_INDICATEURS = {
    "GOV_WGI_CC.EST": "wgi_controle_corruption",
    "GOV_WGI_GE.EST": "wgi_efficacite_gouvernement",
    "GOV_WGI_PV.EST": "wgi_stabilite_politique",
    "GOV_WGI_RL.EST": "wgi_etat_droit",
    "GOV_WGI_RQ.EST": "wgi_qualite_reglementaire",
}
WGI_PREMIERE_ANNEE = 1996

# Taux directeurs des zones monetaires
# ATTENTION : series curees a la main depuis les rapports des banques centrales,
# faute d'API. Les valeurs BCEAO 2000-2024 sont reprises a l'identique de
# collect_phase2.py. Les valeurs anterieures a 2000 et l'ensemble de la serie
# BEAC doivent etre RECOUPEES avec les rapports officiels avant publication du
# chapitre 4, et la source citee en annexe. Ne pas les presenter comme issues
# d'une API.
BCEAO_TAUX_DIRECTEUR = {
    1990: 11.00,
    1991: 11.00,
    1992: 12.50,
    1993: 10.50,
    1994: 10.00,
    1995: 7.50,
    1996: 6.50,
    1997: 6.00,
    1998: 6.25,
    1999: 5.75,
    2000: 6.50,
    2001: 6.50,
    2002: 6.50,
    2003: 5.50,
    2004: 4.50,
    2005: 4.50,
    2006: 4.50,
    2007: 4.50,
    2008: 4.75,
    2009: 4.25,
    2010: 4.25,
    2011: 4.00,
    2012: 3.50,
    2013: 3.50,
    2014: 3.50,
    2015: 3.50,
    2016: 3.50,
    2017: 3.50,
    2018: 3.50,
    2019: 3.50,
    2020: 3.50,
    2021: 3.50,
    2022: 3.50,
    2023: 3.50,
    2024: 3.50,
}

BEAC_TAUX_DIRECTEUR = {
    1990: 11.00,
    1991: 11.00,
    1992: 12.50,
    1993: 11.50,
    1994: 10.00,
    1995: 8.50,
    1996: 7.75,
    1997: 7.00,
    1998: 7.00,
    1999: 7.00,
    2000: 7.00,
    2001: 6.75,
    2002: 6.30,
    2003: 6.00,
    2004: 6.00,
    2005: 5.50,
    2006: 5.25,
    2007: 5.25,
    2008: 4.75,
    2009: 4.00,
    2010: 4.00,
    2011: 4.00,
    2012: 4.00,
    2013: 3.25,
    2014: 2.95,
    2015: 2.45,
    2016: 2.45,
    2017: 2.95,
    2018: 3.50,
    2019: 3.50,
    2020: 3.25,
    2021: 3.50,
    2022: 4.50,
    2023: 5.00,
    2024: 5.00,
}

# Utilitaires reseau


def _get_json(
    url: str, params: dict | None = None, retries: int = 4, delai: float = 3.0, timeout: int = 90
):
    """Execute une requete HTTP avec reprise sur echec.

    L'API World Bank depasse regulierement le delai d'attente sur les requetes
    multi-pays : la reprise n'est pas optionnelle.

    Args:
        url: Adresse interrogee.
        params: Parametres de la requete.
        retries: Nombre de tentatives avant abandon.
        delai: Delai de base entre tentatives, croissant a chaque essai.
        timeout: Delai d'attente maximal par tentative, en secondes.

    Returns:
        La charge utile JSON, ou None si toutes les tentatives ont echoue.
    """
    for essai in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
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


def _cache(nom_fichier: str) -> pd.DataFrame | None:
    """Relit une collecte deja effectuee.

    Les API World Bank et FMI sont lentes et sujettes aux delais d'attente.
    Reprendre la collecte ne doit pas retelecharger ce qui est deja sur disque.
    Supprimer le fichier force une nouvelle collecte.
    """
    chemin = RAW / nom_fichier
    if chemin.exists():
        df = pd.read_csv(chemin)
        logger.info(
            "  cache : %s (%d lignes), suppression du fichier pour recollecter",
            nom_fichier,
            len(df),
        )
        return df
    return None


# 1. World Bank WDI


def collect_wb() -> pd.DataFrame:
    """Collecte les indicateurs de la Banque mondiale pour les 21 pays.

    Returns:
        Panel indexe par iso3 et annee, une colonne par indicateur.

    Raises:
        RuntimeError: Si aucun indicateur n'a pu etre collecte.
    """
    logger.info("=== World Bank WDI : %d indicateurs, %d pays ===", len(WB_INDICATEURS), len(PAYS))
    en_cache = _cache("wb_panel_africain.csv")
    if en_cache is not None:
        return en_cache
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
            frames.append(
                pd.DataFrame(lignes)
                .drop_duplicates(subset=["iso3", "annee"])
                .set_index(["iso3", "annee"])
            )
            logger.info("     %d observations", len(lignes))
        time.sleep(0.5)

    if not frames:
        raise RuntimeError("aucun indicateur World Bank collecte")
    df = pd.concat(frames, axis=1).reset_index()
    df.to_csv(RAW / "wb_panel_africain.csv", index=False)
    logger.info("  %d lignes ecrites dans wb_panel_africain.csv", len(df))
    return df


# 2. FMI DataMapper


def collect_imf() -> pd.DataFrame:
    """Collecte les indicateurs du DataMapper du FMI.

    Returns:
        Panel indexe par iso3 et annee, vide si la source est injoignable.
    """
    logger.info("=== FMI DataMapper : %d indicateurs ===", len(IMF_INDICATEURS))
    en_cache = _cache("imf_panel_africain.csv")
    if en_cache is not None:
        return en_cache
    liste_pays = "/".join(PAYS)
    frames = []
    for code, nom in IMF_INDICATEURS.items():
        logger.info("  -> %s (%s)", code, nom)
        data = _get_json(f"https://www.imf.org/external/datamapper/api/v1/{code}/{liste_pays}")
        if not data or "values" not in data or code not in data.get("values", {}):
            logger.warning("     aucune donnee pour %s", code)
            continue
        lignes = []
        for iso3, series in data["values"][code].items():
            if iso3 not in PAYS:
                continue
            for annee_str, valeur in series.items():
                try:
                    annee = int(annee_str)
                except ValueError:
                    continue
                if valeur is None or not (ANNEE_DEBUT <= annee <= ANNEE_FIN):
                    continue
                lignes.append({"iso3": iso3, "annee": annee, nom: float(valeur)})
        if lignes:
            frames.append(
                pd.DataFrame(lignes)
                .drop_duplicates(subset=["iso3", "annee"])
                .set_index(["iso3", "annee"])
            )
            logger.info("     %d observations", len(lignes))
        time.sleep(0.5)

    if not frames:
        logger.warning("aucun indicateur FMI collecte")
        return pd.DataFrame(columns=["iso3", "annee"])
    df = pd.concat(frames, axis=1).reset_index()
    df.to_csv(RAW / "imf_panel_africain.csv", index=False)
    logger.info("  %d lignes ecrites dans imf_panel_africain.csv", len(df))
    return df


# 3. World Bank WGI
WGI_PHASE2 = (
    BASE_DIR.parent / "uemoa_credit_forecast" / "data" / "raw" / "wgi" / "wgi_uemoa_annual.csv"
)


def _wgi_repli_phase2() -> pd.DataFrame:
    """Repli lorsque l'endpoint WGI de la Banque mondiale ne repond pas.

    Reutilise la collecte de la phase 2, qui couvre les 8 pays UEMOA sur
    2000-2024. Les 13 pays comparateurs restent alors sans indicateurs de
    gouvernance, et les annees 1990-1999 aussi.

    LIMITE A ENONCER DANS LE MEMOIRE : dans ce cas de figure, les
    specifications mobilisant les WGI portent sur l'UEMOA et sur 2000-2024
    seulement. Relancer la collecte quand l'API redevient disponible ;
    supprimer data/raw/phase3/wgi_panel_africain.csv pour forcer une
    nouvelle tentative.
    """
    if not WGI_PHASE2.exists():
        logger.error("Repli WGI impossible : %s introuvable", WGI_PHASE2)
        return pd.DataFrame(columns=["iso3", "annee"])
    df = pd.read_csv(WGI_PHASE2)
    logger.warning(
        "REPLI WGI : reutilisation de la phase 2 (%d lignes, %d pays, %d-%d). "
        "Les pays comparateurs n'ont pas d'indicateurs de gouvernance.",
        len(df),
        df["iso3"].nunique(),
        int(df["annee"].min()),
        int(df["annee"].max()),
    )
    df.to_csv(RAW / "wgi_panel_africain.csv", index=False)
    return df


def collect_wgi() -> pd.DataFrame:
    """Collecte les indicateurs de gouvernance mondiale.

    Aucune donnee n'existe avant 1996 : ces annees restent manquantes et ne
    doivent jamais etre imputees.

    La collecte se fait pays par pays. L'endpoint source=3 depasse
    systematiquement le delai d'attente sur une requete groupant les 21 pays,
    alors qu'il repond normalement sur des requetes unitaires.
    """
    logger.info(
        "=== WGI : %d indicateurs, a partir de %d (requetes par pays) ===",
        len(WGI_INDICATEURS),
        WGI_PREMIERE_ANNEE,
    )
    en_cache = _cache("wgi_panel_africain.csv")
    if en_cache is not None:
        return en_cache

    # Sondage rapide : inutile d'enchainer 105 requetes avec reprise si
    # l'endpoint source=3 est indisponible. Constate le 2026-07-29.
    sonde = _get_json(
        "https://api.worldbank.org/v2/country/BEN/indicator/GOV_WGI_CC.EST",
        {"format": "json", "date": "2020:2022", "per_page": 10, "source": 3},
        retries=1,
        delai=0,
        timeout=25,
    )
    if not sonde or len(sonde) < 2 or not sonde[1]:
        logger.warning("  endpoint WGI (source=3) injoignable, passage au repli")
        return _wgi_repli_phase2()

    frames = []
    for code, nom in WGI_INDICATEURS.items():
        logger.info("  -> %s (%s)", code, nom)
        lignes = []
        echecs = []
        for iso3 in PAYS:
            data = _get_json(
                f"https://api.worldbank.org/v2/country/{iso3}/indicator/{code}",
                {
                    "format": "json",
                    "date": f"{WGI_PREMIERE_ANNEE}:{ANNEE_FIN}",
                    "per_page": 200,
                    "source": 3,
                },
                retries=3,
                delai=2.0,
            )
            if not data or len(data) < 2 or not data[1]:
                echecs.append(iso3)
                continue
            lignes.extend(
                {"iso3": iso3, "annee": int(o["date"]), nom: float(o["value"])}
                for o in data[1]
                if o.get("value") is not None
            )
            time.sleep(0.2)
        if echecs:
            logger.warning("     pays sans donnees : %s", ", ".join(echecs))
        if lignes:
            frames.append(
                pd.DataFrame(lignes)
                .drop_duplicates(subset=["iso3", "annee"])
                .set_index(["iso3", "annee"])
            )
            logger.info("     %d observations sur %d pays", len(lignes), len(PAYS) - len(echecs))
        else:
            logger.warning("     aucune donnee pour %s", code)

    if not frames:
        return _wgi_repli_phase2()

    if not frames:
        logger.warning("aucun indicateur WGI collecte")
        return pd.DataFrame(columns=["iso3", "annee"])
    df = pd.concat(frames, axis=1).reset_index()
    df.to_csv(RAW / "wgi_panel_africain.csv", index=False)
    logger.info("  %d lignes ecrites dans wgi_panel_africain.csv", len(df))
    return df


# 4. Assemblage
REGIMES = (
    {p: "UEMOA" for p in UEMOA} | {p: "CEMAC" for p in CEMAC} | {p: "flottant" for p in FLOTTANT}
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
    """Ajoute les variables derivees du regime monetaire et des chocs connus.

    Args:
        df: Panel comportant au minimum les colonnes iso3 et annee.

    Returns:
        Le panel enrichi du regime de change, des indicatrices de zone,
        d'appartenance a l'union, de devaluation et de pandemie, ainsi que des
        taux directeurs de zone.
    """
    df = df.copy()
    df["regime_change"] = df["iso3"].map(REGIMES)
    df["zone_franc"] = df["regime_change"].isin(["UEMOA", "CEMAC"]).astype(int)
    df["membre_uemoa"] = [
        int(iso3 in ENTREE_UEMOA and annee >= ENTREE_UEMOA[iso3])
        for iso3, annee in zip(df["iso3"], df["annee"], strict=True)
    ]
    # La devaluation du franc CFA de janvier 1994 ne concerne que la zone franc.
    df["post_deval_1994"] = ((df["annee"] >= 1994) & (df["zone_franc"] == 1)).astype(int)
    df["covid"] = df["annee"].isin([2020, 2021]).astype(int)

    # Taux directeur : par zone monetaire, manquant pour les pays flottants.
    df["taux_directeur"] = [
        (
            BCEAO_TAUX_DIRECTEUR.get(a)
            if r == "UEMOA"
            else BEAC_TAUX_DIRECTEUR.get(a) if r == "CEMAC" else None
        )
        for r, a in zip(df["regime_change"], df["annee"], strict=True)
    ]
    # Nom historique conserve pour compatibilite avec les notebooks existants.
    df["bceao_taux_directeur"] = [
        BCEAO_TAUX_DIRECTEUR.get(a) if r == "UEMOA" else None
        for r, a in zip(df["regime_change"], df["annee"], strict=True)
    ]

    # Ecart entre credit total au secteur prive et credit strictement bancaire :
    # mesure du financement non bancaire.
    if {"credit_prive_total_pib", "credit_prive_pib"} <= set(df.columns):
        df["credit_non_bancaire_pib"] = df["credit_prive_total_pib"] - df["credit_prive_pib"]
    return df


# 5. Imputation
# Variables explicatives lacunaires imputables. La cible n'y figure jamais,
# et les indicateurs de gouvernance non plus : ils n'existent pas avant 1996,
# et une imputation sur six annees de gouvernance ne serait pas defendable.
A_IMPUTER = [
    "recettes_fiscales_pib",
    "fbcf_pib",
    "conso_menages_pib",
    "ouverture_commerciale",
    "inflation_ipc",
]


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
        manquant_avant = df[col].isna()
        df[col] = df.groupby("iso3", observed=True)[col].transform(
            lambda s: s.interpolate(method="linear", limit_area="inside")
        )
        # Vaut 1 uniquement la ou une valeur absente a effectivement ete comblee.
        df[f"{col}_impute"] = (manquant_avant & df[col].notna()).astype(int)
    return df


# 6. Point d'entree


def main() -> None:
    """Execute la collecte complete et ecrit les deux panels sur disque."""
    logger.info("### Phase 3 : panel africain %d-%d ###", ANNEE_DEBUT, ANNEE_FIN)

    panel = construire_squelette()
    for source, nom_source in [
        (collect_wb(), "WB"),
        (collect_imf(), "FMI"),
        (collect_wgi(), "WGI"),
    ]:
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
    logger.info(
        "Panel etendu : %d lignes x %d colonnes -> %s",
        len(panel),
        panel.shape[1],
        chemin_etendu.name,
    )

    uemoa = panel[panel["iso3"].isin(UEMOA)].reset_index(drop=True)
    chemin_uemoa = DATA_DIR / "panel_uemoa_1990_2024.csv"
    uemoa.to_csv(chemin_uemoa, index=False)
    uemoa.to_excel(DATA_DIR / "panel_uemoa_1990_2024.xlsx", index=False)
    logger.info(
        "Panel UEMOA : %d lignes x %d colonnes -> %s", len(uemoa), uemoa.shape[1], chemin_uemoa.name
    )

    logger.info("--- Completude, panel etendu ---")
    for col in [
        CIBLE,
        "masse_monetaire_m2_pib",
        "pib_croissance",
        "inflation_ipc",
        "ouverture_commerciale",
        "ide_pib",
        "fbcf_pib",
        "conso_menages_pib",
        "imf_dette_publique",
        "wgi_controle_corruption",
        "taux_directeur",
    ]:
        if col in panel.columns:
            logger.info("  %s", _completude(panel, col))


if __name__ == "__main__":
    main()
