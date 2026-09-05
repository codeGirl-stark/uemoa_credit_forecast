#!/usr/bin/env python3
"""Genere les notebooks de la phase 3.

Les notebooks n'appellent que src/ : toute la logique d'estimation et
d'evaluation vit dans le module partage, pas dans les cellules.
"""

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def md(texte):
    """Cellule de texte."""
    return {"cell_type": "markdown", "metadata": {}, "source": texte.strip().split("\n")}


def code(texte):
    """Cellule de code."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": texte.strip().split("\n"),
    }


def ecrire(nom, cellules):
    """Ecrit un carnet sur disque a partir de ses cellules."""
    # Les sources doivent se terminer par \n sauf la derniere ligne.
    for c in cellules:
        c["source"] = [ligne + "\n" for ligne in c["source"][:-1]] + [c["source"][-1]]
    nb = {
        "cells": cellules,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.13.5"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    chemin = NB_DIR / nom
    chemin.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  ecrit : {nom} ({len(cellules)} cellules)")


PREAMBULE = """
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"
FIG = Path("../figures")
FIG_MEM = FIG / "memoire"
FIG_MEM.mkdir(parents=True, exist_ok=True)
"""


# 01 - Exploration

NB01 = [
    md("""
# Notebook 01, Exploration des deux panels

**Projet :** Prévision du crédit bancaire dans la zone UEMOA, application au Bénin (1990-2024)

Ce notebook explore les deux panels construits en phase 3 :

- **Panel A, UEMOA** : 8 pays, 1990-2024, 280 observations
- **Panel B, Afrique étendu** : 21 pays (UEMOA, CEMAC, régimes flottants), ~700 observations

Le panel A est un sous-ensemble strict du panel B. Le panel B sert à l'entraînement
des modèles de machine learning et à la comparaison entre régimes de change.
"""),
    code(PREAMBULE + """
from src.data import UEMOA, CEMAC, FLOTTANT, load_panel

uemoa = load_panel("uemoa")
etendu = load_panel("etendu")

print(f"Panel UEMOA  : {uemoa.shape[0]:4d} obs x {uemoa.shape[1]} colonnes")
print(f"Panel etendu : {etendu.shape[0]:4d} obs x {etendu.shape[1]} colonnes")
print(f"\\nPeriode : {etendu.annee.min()}-{etendu.annee.max()}")
print(f"Pays    : {etendu.iso3.nunique()}")
"""),
    md("## 1. Composition du panel étendu"),
    code("""
composition = (
    etendu.groupby(["regime_change", "pays"])["annee"]
    .agg(["min", "max", "count"])
    .rename(columns={"min": "debut", "max": "fin", "count": "annees"})
)
print(composition.to_string())
"""),
    md("""
## 2. Description comparative par régime de change

C'est la dimension neuve du travail : opposer les deux unions monétaires à change
fixe (UEMOA sous BCEAO, CEMAC sous BEAC) aux pays à change flottant.
"""),
    code("""
resume = (
    etendu.groupby("regime_change")["credit_prive_pib"]
    .agg(["count", "mean", "std", "min", "max"])
    .round(2)
)
print(resume.to_string())
resume.to_csv(FIG / "resume_par_regime.csv")
"""),
    md("## 3. Évolution du crédit par régime de change"),
    code("""
fig, ax = plt.subplots(figsize=(11, 6))
for regime, groupe in etendu.groupby("regime_change"):
    moyenne = groupe.groupby("annee")["credit_prive_pib"].mean()
    ax.plot(moyenne.index, moyenne.to_numpy(), linewidth=2, label=regime)

ax.axvline(1994, color="grey", linestyle="--", linewidth=1)
ax.annotate("Devaluation du franc CFA", xy=(1994.4, ax.get_ylim()[1] * 0.93),
            fontsize=9, color="grey")
ax.set_xlabel("Annee")
ax.set_ylabel("Credit au secteur prive (% du PIB)")
ax.set_title("Credit bancaire par regime de change, 1990-2024")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(FIG / "credit_par_regime.png", dpi=300)
plt.show()
"""),
    md("## 4. Le gain de l'extension temporelle"),
    code("""
# Ce que les dix annees supplementaires apportent, pays par pays.
avant = uemoa[uemoa.annee < 2000].groupby("pays")["credit_prive_pib"].agg(["count", "mean"])
apres = uemoa[uemoa.annee >= 2000].groupby("pays")["credit_prive_pib"].agg(["count", "mean"])
comparaison = pd.DataFrame({
    "obs_1990_1999": avant["count"],
    "moyenne_1990_1999": avant["mean"].round(2),
    "obs_2000_2024": apres["count"],
    "moyenne_2000_2024": apres["mean"].round(2),
})
comparaison["ecart"] = (
    comparaison["moyenne_2000_2024"] - comparaison["moyenne_1990_1999"]
).round(2)
print(comparaison.to_string())
gain = 100 * avant["count"].sum() / apres["count"].sum()
print(f"\\nObservations gagnees : {int(avant['count'].sum())} (+{gain:.0f}%)")
"""),
    md("## 5. Évolution par pays UEMOA"),
    code("""
fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
for ax, (pays, groupe) in zip(axes.flatten(), uemoa.groupby("pays")):
    g = groupe.sort_values("annee")
    ax.plot(g["annee"], g["credit_prive_pib"], linewidth=1.8, color="#4c72b0")
    ax.axvline(1994, color="grey", linestyle="--", linewidth=0.8)
    ax.set_title(pays, fontsize=10)
    ax.grid(alpha=0.3)
fig.suptitle("Credit au secteur prive (% du PIB), UEMOA 1990-2024", fontsize=13)
fig.supxlabel("Annee")
fig.supylabel("% du PIB")
fig.tight_layout()
fig.savefig(FIG / "credit_prive_par_pays.png", dpi=300)
plt.show()
"""),
    md("## 6. Complétude du panel étendu"),
    code("""
completude = (etendu.notna().mean() * 100).round(1).sort_values()
seuil_bas = completude[completude < 80]
print("=== Variables sous 80% de completude ===")
print(seuil_bas.to_string())
print("\\n=== Variables du coeur de specification ===")
coeur = ["credit_prive_pib", "masse_monetaire_m2_pib", "pib_croissance",
         "inflation_ipc", "ouverture_commerciale", "ide_pib",
         "fbcf_pib", "conso_menages_pib"]
print(completude[coeur].to_string())
completude.to_csv(FIG / "completude_panel_etendu.csv")
"""),
    md("## 7. Focus Bénin"),
    code("""
benin = uemoa[uemoa.iso3 == "BEN"].sort_values("annee")
print(f"Observations : {len(benin)} | Periode : {benin.annee.min()}-{benin.annee.max()}")
print(f"Credit prive/PIB : moyenne {benin.credit_prive_pib.mean():.2f}%, "
      f"min {benin.credit_prive_pib.min():.2f}%, max {benin.credit_prive_pib.max():.2f}%")

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(benin["annee"], benin["credit_prive_pib"], "o-", linewidth=2, markersize=4)
ax.axvline(1994, color="red", linestyle="--", linewidth=1, label="Devaluation 1994")
ax.axvspan(2020, 2021, color="orange", alpha=0.2, label="COVID")
ax.set_xlabel("Annee")
ax.set_ylabel("Credit au secteur prive (% du PIB)")
ax.set_title("Benin, credit bancaire, 1990-2024 (T=35)")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(FIG / "credit_benin.png", dpi=300)
plt.show()
"""),
    md("## 8. Corrélations avec la variable cible"),
    code("""
vars_corr = ["credit_prive_pib", "pib_croissance", "inflation_ipc",
             "masse_monetaire_m2_pib", "ouverture_commerciale", "ide_pib",
             "fbcf_pib", "conso_menages_pib", "urbanisation", "imf_dette_publique"]
vars_corr = [v for v in vars_corr if v in uemoa.columns]

corr = uemoa[vars_corr].corr()
cible = corr["credit_prive_pib"].drop("credit_prive_pib").sort_values(key=abs, ascending=False)
print("=== Correlations avec credit_prive_pib (panel UEMOA) ===")
print(cible.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(vars_corr)))
ax.set_xticklabels(vars_corr, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(vars_corr)))
ax.set_yticklabels(vars_corr, fontsize=8)
for i in range(len(vars_corr)):
    for j in range(len(vars_corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Matrice de correlations, panel UEMOA 1990-2024")
fig.savefig(FIG / "correlation_matrix.png", dpi=300)
plt.show()
"""),
    md("""
## 9. Synthèse

L'extension du panel apporte deux choses distinctes :

1. **Temporelle**, le passage de T=25 à T=35 sur l'UEMOA rend possibles les tests
   de cointégration et de rupture structurelle, hors de portée sur 25 points.
2. **Transversale**, les 21 pays du panel étendu portent l'échantillon
   d'entraînement du machine learning au-delà du seuil où les modèles à base
   d'arbres ont un sens.

La dévaluation de 1994 apparaît nettement sur les séries de la zone franc. Elle est
traitée comme choc identifiant, non comme anomalie à écarter.
"""),
]


# 02 - Tests statistiques

NB02 = [
    md("""
# Notebook 02, Tests statistiques

Quatre familles de tests, dans cet ordre :

1. **Racine unitaire individuelle** (ADF, KPSS), l'ordre d'intégration justifie l'ARDL
2. **Dépendance transversale** (CD de Pesaran), un rejet impose des erreurs-types groupées
3. **Racine unitaire en panel** (Im-Pesaran-Shin)
4. **Rupture structurelle** (Chow sur 1994)

Les quatre tests sont implémentés dans `src/tests_stats.py` et couverts par les
tests unitaires du projet. Ce carnet ne fait que les appeler et commenter leurs
sorties.
"""),
    code(PREAMBULE + """
from src.data import load_panel
from src.tests_stats import chow, im_pesaran_shin, pesaran_cd, tests_racine_unitaire

uemoa = load_panel("uemoa")
etendu = load_panel("etendu")
print(f"UEMOA {len(uemoa)} obs | etendu {len(etendu)} obs")
print(etendu.groupby("regime_change")["iso3"].nunique().to_string())
"""),
    md("""
## 1. Tests de racine unitaire par pays (ADF et KPSS)

Le nombre de retards de la régression ADF est plafonné par la règle de Schwert
en racine quatrième, et non par la valeur par défaut de statsmodels : sur des
séries de trente-cinq points annuels, cette dernière laisse trop peu de degrés
de liberté et rend la statistique instable.
"""),
    code("""
for nom, panel in [("UEMOA", uemoa), ("Etendu", etendu)]:
    res = tests_racine_unitaire(panel)
    n_i1 = (res["ordre"] == "I(1)").sum()
    print(f"=== {nom} : credit_prive_pib ===")
    print(res.to_string(index=False))
    print(f"Bilan : I(1) dans {n_i1}/{len(res)} pays\\n")
"""),
    md("""
## 2. Test CD de Pesaran, dépendance transversale

Hypothèse nulle : absence de corrélation entre les résidus des différents pays.

Le test porte sur les **résidus d'une régression ADF individuelle**, et non sur
la série en niveau. Appliqué à des niveaux non stationnaires, il mesurerait
surtout la présence de tendances communes et rejetterait mécaniquement. La
version sur niveaux est affichée à côté, uniquement pour montrer l'écart.
"""),
    code("""
print("=== Test CD de Pesaran ===")
lignes_cd = []
for nom, panel in [("UEMOA", uemoa), ("Etendu", etendu)]:
    sur_residus = pesaran_cd(panel, sur_residus=True)
    sur_niveaux = pesaran_cd(panel, sur_residus=False)
    verdict = "DEPENDANCE transversale" if sur_residus["p_value"] < 0.05 else "independance"
    print(f"{nom:8s} residus  CD={sur_residus['CD']:7.3f}  p={sur_residus['p_value']:.3g}  "
          f"rho moyen={sur_residus['rho_moyen']:+.3f}  "
          f"({sur_residus['n_paires']} paires)  {verdict}")
    print(f"{nom:8s} niveaux  CD={sur_niveaux['CD']:7.3f}  "
          f"rho moyen={sur_niveaux['rho_moyen']:+.3f}   (pour memoire, non retenu)")
    lignes_cd.append({"Panel": nom, "CD_residus": round(sur_residus["CD"], 3),
                      "p_residus": sur_residus["p_value"],
                      "rho_moyen_residus": round(sur_residus["rho_moyen"], 3),
                      "CD_niveaux": round(sur_niveaux["CD"], 3),
                      "n_paires": sur_residus["n_paires"]})

pd.DataFrame(lignes_cd).to_csv(FIG_MEM / "pesaran_cd.csv", index=False)
print()
print("La conclusion ne change pas, mais la statistique est divisee par trois environ :")
print("la dependance est reelle, elle n'est pas aussi ecrasante que le test sur niveaux")
print("le laissait croire.")
"""),
    md("""
## 3. Test de racine unitaire en panel, Im-Pesaran-Shin

Hypothèse nulle : toutes les séries du panel ont une racine unitaire.

Les moments de la statistique moyenne sous l'hypothèse nulle sont **simulés**
pour la longueur de série réellement observée et pour la procédure de sélection
de retard effectivement employée, au lieu d'être lus dans une table tabulée
pour un cas de figure particulier.
"""),
    code("""
# Le cache evite de refaire la meme simulation pour chaque variable.
cache_moments = {}

print("=== Test IPS de racine unitaire en panel ===")
lignes_ips = []
for nom, panel in [("UEMOA", uemoa), ("Etendu", etendu)]:
    for variable in ["credit_prive_pib", "pib_croissance", "inflation_ipc",
                     "masse_monetaire_m2_pib"]:
        if variable not in panel.columns:
            continue
        r = im_pesaran_shin(panel, variable, cache=cache_moments)
        conclusion = "stationnaire" if r["p_value"] < 0.05 else "racine unitaire"
        print(f"{nom:8s} {variable:24s} t_bar={r['t_bar']:6.3f} W={r['W_tbar']:7.3f} "
              f"p={r['p_value']:.4f}  {conclusion}")
        lignes_ips.append({"Panel": nom, "Variable": variable,
                           "t_bar": round(r["t_bar"], 3), "W": round(r["W_tbar"], 3),
                           "p_value": round(r["p_value"], 4), "Conclusion": conclusion})
    print()

pd.DataFrame(lignes_ips).to_csv(FIG_MEM / "im_pesaran_shin.csv", index=False)
print("Moments simules sous l'hypothese nulle, par longueur de serie :")
for (T, regression, _), (moyenne, ecart) in sorted(cache_moments.items()):
    print(f"  T={T:3d}  E[t]={moyenne:6.3f}  ecart-type={ecart:5.3f}")
"""),
    md("""
## 4. Test de Chow, rupture structurelle en 1994

La dévaluation du franc CFA de janvier 1994 est le seul choc exogène majeur de la
période. Sur 2000-2024, il était hors échantillon ; l'extension le rend exploitable.

**Réserve à porter au mémoire.** L'échantillon commençant en 1990, la sous-période
antérieure à la rupture ne compte que quatre observations pour deux paramètres.
Le test est calculable mais peu puissant, et le nombre d'observations de chaque
côté figure désormais dans le tableau.
"""),
    code("""
print("=== Test de Chow sur 1994, zone franc ===")
chow_zf, ecartes_zf = chow(etendu[etendu["zone_franc"] == 1])
print(chow_zf.to_string(index=False))
print(f"Bilan : rupture detectee dans {chow_zf['rupture'].sum()}/{len(chow_zf)} "
      "pays de la zone franc")
if ecartes_zf:
    print(f"   Pays ecartes faute d'observations avant 1994 : {', '.join(ecartes_zf)}")

print()
print("=== Test de Chow sur 1994, pays hors zone franc (temoin) ===")
hors_zone = etendu[etendu["zone_franc"] == 0].copy()
chow_hz, ecartes_hz = chow(hors_zone)
regimes = hors_zone.drop_duplicates("iso3").set_index("iso3")["regime_change"]
chow_hz.insert(1, "regime", chow_hz["iso3"].map(regimes))
print(chow_hz.to_string(index=False))
print(f"Bilan : rupture detectee dans {chow_hz['rupture'].sum()}/{len(chow_hz)} "
      "pays hors zone franc")
if ecartes_hz:
    print(f"   Pays ecartes faute d'observations avant 1994 : {', '.join(ecartes_hz)}")

chow_zf.to_csv(FIG_MEM / "chow_1994_zone_franc.csv", index=False)
chow_hz.to_csv(FIG_MEM / "chow_1994_hors_zone_franc.csv", index=False)
"""),
    md("""
Le groupe hors zone franc sert de témoin : la dévaluation ne le concerne pas. Si des
ruptures y apparaissent en proportion comparable, elles relèvent de causes communes
plutôt que de la dévaluation elle-même.

Le Cap-Vert y figure au titre de sa non-appartenance à la zone franc, mais son
escudo est ancré à parité fixe sur l'euro : il n'appartient pas au groupe des
changes flottants, et sa colonne `regime` le signale.
"""),
    md("## 5. Synthèse des tests"),
    code("""
synthese = {
    "Periode": "1990-2024",
    "Obs UEMOA": len(uemoa),
    "Obs etendu": len(etendu),
    "CD Pesaran UEMOA (residus)": round(pesaran_cd(uemoa)["CD"], 3),
    "CD Pesaran etendu (residus)": round(pesaran_cd(etendu)["CD"], 3),
    "Chow 1994 zone franc": f"{chow_zf['rupture'].sum()}/{len(chow_zf)}",
    "Chow 1994 hors zone franc": f"{chow_hz['rupture'].sum()}/{len(chow_hz)}",
    "Obs avant rupture": int(chow_zf["n_avant"].max()),
}
pd.Series(synthese).to_csv(FIG_MEM / "synthese_tests_statistiques.csv")
for cle, valeur in synthese.items():
    print(f"{cle:30s} : {valeur}")
"""),
]


NB03 = [
    md("""
# Notebook 03, Modèles économétriques

Cinq modèles, tous évalués via le même protocole à origine glissante défini dans
`src/validation.py` :

| Modèle | Panel | Rôle |
|---|---|---|
| Marche aléatoire | UEMOA | Référence obligatoire |
| ARIMA | Bénin | Référence série temporelle |
| ARDL | Bénin | T=35, test aux bornes possible |
| Panel à effets fixes | UEMOA | Modèle de la phase 2, prolongé |
| Anderson-Hsiao IV | UEMOA | Correction du biais de Nickell |
"""),
    code(PREAMBULE + """
from src.data import add_lags, load_panel
from src.models import (
    MarcheAleatoire, ArimaModel, ArdlModel, PanelFEModel, AndersonHsiaoModel,
)
from src.validation import (
    echelle_naive_panel,
    evaluer_en_origine_glissante,
    toutes_metriques,
)

uemoa = add_lags(load_panel("uemoa"), ["credit_prive_pib"], lags=(1, 2))
print(f"Panel UEMOA : {len(uemoa)} obs, {uemoa.annee.min()}-{uemoa.annee.max()}")
"""),
    md("""
## 1. ARDL Bénin sur T=35

Le gain principal de l'extension. Sur 2000-2024, l'ARDL disposait de 24 points :
le test de cointégration aux bornes de Pesaran n'avait à cette longueur quasiment
aucune puissance.
"""),
    code("""
exog_ardl = ["masse_monetaire_m2_pib", "bceao_taux_directeur",
             "ouverture_commerciale", "pib_croissance", "inflation_ipc"]

ardl = ArdlModel(pays_cible="BEN", exog=exog_ardl).fit(uemoa)
print(ardl._res.summary())
print(f"\\nObservations utilisees : {int(ardl._res.nobs)}  (phase 2 : 24)")
"""),
    code("""
# Diagnostics des residus
residus = np.asarray(ardl._res.resid, dtype=float)
from statsmodels.stats.stattools import durbin_watson, jarque_bera

dw = durbin_watson(residus)
jb_stat, jb_p = jarque_bera(residus)[:2]
print(f"Durbin-Watson  : {dw:.3f}  ({'autocorrelation' if dw < 1.5 else 'acceptable'})")
print(f"Jarque-Bera    : stat={jb_stat:.3f}  p={jb_p:.4f}  "
      f"({'non normal' if jb_p < 0.05 else 'normalite acceptee'})")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(residus, "o-", markersize=3)
axes[0].axhline(0, color="red", linewidth=0.8)
axes[0].set_title("Residus ARDL Benin")
axes[1].hist(residus, bins=12, edgecolor="black")
axes[1].set_title("Distribution des residus")
from statsmodels.graphics.gofplots import qqplot
qqplot(residus, line="s", ax=axes[2])
axes[2].set_title("QQ-plot")
fig.tight_layout()
fig.savefig(FIG / "ardl_residus.png", dpi=300)
plt.show()
"""),
    md("""
## 2. Panel à effets fixes et Anderson-Hsiao, côte à côte

Le modèle Panel FE inclut `credit_prive_pib_L1`. En présence d'une variable
dépendante retardée, l'estimateur à effets fixes souffre du **biais de Nickell** :
il sous-estime la persistance. L'estimateur d'Anderson-Hsiao corrige ce biais en
estimant l'équation en différences premières et en instrumentant la variable
retardée par ses niveaux décalés.
"""),
    code("""
exog_panel = ["credit_prive_pib_L1", "pib_croissance", "inflation_ipc",
              "masse_monetaire_m2_pib", "ouverture_commerciale", "ide_pib"]
exog_ah = [c for c in exog_panel if c != "credit_prive_pib_L1"]

fe = PanelFEModel(exog=exog_panel).fit(uemoa)
ah = AndersonHsiaoModel(exog=exog_ah).fit(uemoa)

rho_fe = float(fe._beta["credit_prive_pib_L1"])
print("=== Coefficient de persistance ===")
print(f"Effets fixes   : rho = {rho_fe:.4f}")
print(f"Anderson-Hsiao : rho = {ah.rho:.4f}")
print(f"Ecart          : {ah.rho - rho_fe:+.4f}")
print()
print("Le biais de Nickell predit un ecart POSITIF (les effets fixes sous-estiment).")
print("Le notebook 07 quantifie ce biais par simulation.")
"""),
    code("""
print("=== Panel a effets fixes ===")
print(fe._res)
"""),
    code("""
print("=== Anderson-Hsiao IV (equation en differences) ===")
print(ah._res)
print()
# Test de Sargan : la sur-identification (deux instruments, une variable endogene)
# permet de tester la validite des instruments.
try:
    print("Test de sur-identification :", ah._res.sargan)
except Exception as exc:
    print(f"Test de Sargan indisponible : {exc}")
"""),
    md("""
## 3. Évaluation des cinq modèles en origine glissante

Chaque modèle est ré-estimé à quinze origines successives (2010 à 2024) et prédit
l'année suivante. Le choc COVID devient une origine parmi quinze au lieu de
constituer l'intégralité de l'échantillon de test.
"""),
    code("""
modeles = [
    MarcheAleatoire(),
    ArimaModel(pays_cible="BEN"),
    ArdlModel(pays_cible="BEN", exog=exog_ardl),
    PanelFEModel(exog=exog_panel),
    AndersonHsiaoModel(exog=exog_ah),
]

resultats = []
for modele in modeles:
    try:
        previsions = evaluer_en_origine_glissante(modele, uemoa)
        previsions["panel"] = "UEMOA"
        resultats.append(previsions)
        n_ok = previsions["prevu"].notna().sum()
        print(f"OK    {modele.name:20s} {len(previsions):4d} lignes, {n_ok} previsions")
    except Exception as exc:
        print(f"ECHEC {modele.name:20s} {exc}")

previsions_econo = pd.concat(resultats, ignore_index=True)
previsions_econo.to_csv("../data/previsions_econometriques.csv", index=False)
print(f"\\n{previsions_econo['modele'].nunique()} modeles, "
      f"{len(previsions_econo)} lignes ecrites")
"""),
    md("## 4. Métriques provisoires (comparaison complète au notebook 05)"),
    code("""
# Echelle de la MASE calculee a l'interieur de chaque pays.
echelle = echelle_naive_panel(uemoa[uemoa.annee < 2010])

lignes = []
for nom, groupe in previsions_econo.groupby("modele"):
    g = groupe.dropna(subset=["reel", "prevu"])
    if len(g) < 5:
        continue
    m = toutes_metriques(g["reel"], g["prevu"], echelle)
    lignes.append({"Modele": nom, **{k: round(v, 3) for k, v in m.items()}, "N": len(g)})

tableau = pd.DataFrame(lignes).sort_values("RMSE").reset_index(drop=True)
print(tableau.to_string(index=False))
print()
print("Lecture de la MASE : elle rapporte l'erreur du modele a celle d'une")
print("prevision naive calculee SUR L'ECHANTILLON D'APPRENTISSAGE (Hyndman et")
print("Koehler, 2006). Une MASE inferieure a 1 ne signifie donc pas que le")
print("modele bat la marche aleatoire hors echantillon : seule la comparaison")
print("directe avec le modele 'Marche aleatoire', et le test de Diebold-Mariano")
print("du notebook 05, permettent de conclure sur ce point.")
"""),
    md("## 5. Figure, Bénin, modèles économétriques"),
    code("""
benin = previsions_econo[previsions_econo.iso3 == "BEN"].dropna(subset=["prevu"])
fig, ax = plt.subplots(figsize=(11, 6))
reel = benin.drop_duplicates("annee").sort_values("annee")
ax.plot(reel["annee"], reel["reel"], "k-", linewidth=3, label="Observe", zorder=10)
for nom, g in benin.groupby("modele"):
    g = g.sort_values("annee")
    ax.plot(g["annee"], g["prevu"], "o--", linewidth=1.5, markersize=4, alpha=0.8, label=nom)
ax.set_xlabel("Annee")
ax.set_ylabel("Credit au secteur prive (% du PIB)")
ax.set_title("Benin, previsions a un an en origine glissante, modeles econometriques")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.savefig(FIG / "econometrie_synthese_metriques.png", dpi=300)
plt.show()
"""),
]


# 04 - Machine learning

NB04 = [
    md("""
# Notebook 04, Modèles de machine learning

Quatre modèles entraînés sur le **panel étendu** (21 pays), là où la phase 2
n'en avait que 152 observations d'entraînement sur 8 pays.

Les prévisions sont conservées deux fois : sur l'ensemble du panel étendu, et
restreintes aux pays UEMOA pour être comparables aux modèles économétriques.
"""),
    code(PREAMBULE + """
import shap

from src.config import FEATURES_DEFAUT
from src.data import UEMOA, add_lags, load_panel
from src.models import ElasticNetModel, RandomForestModel, XGBoostModel, LightGBMModel
from src.validation import evaluer_en_origine_glissante

# Le regime de change et son codage numerique sont poses par load_panel.
etendu = add_lags(load_panel("etendu"), ["credit_prive_pib"], lags=(1,))

FEATURES = [f for f in FEATURES_DEFAUT if f in etendu.columns]

exploitable = etendu.dropna(subset=FEATURES + ["credit_prive_pib"])
print(f"{len(FEATURES)} variables explicatives")
print(f"{len(etendu)} observations, dont {len(exploitable)} completes")
print(f"Phase 2 : 152 observations d'entrainement, phase 3 : "
      f"{len(exploitable[exploitable.annee <= 2009])}")
print()
print("Observations completes par regime de change :")
print(exploitable.groupby("regime_change").size().to_string())
"""),
    md("""
Le Cap-Vert n'a **aucune observation complète** : au moins une variable
explicative lui manque chaque année. Ses prévisions ne reposent donc que sur
des valeurs médianes de substitution, ce que la section 5 quantifie.
"""),
    md("## 1. Évaluation en origine glissante"),
    code("""
resultats = []
for classe in [ElasticNetModel, RandomForestModel, XGBoostModel, LightGBMModel]:
    modele = classe(features=FEATURES)
    try:
        previsions = evaluer_en_origine_glissante(modele, etendu)
    except Exception as exc:
        print(f"ECHEC {modele.name}: {exc}")
        continue
    previsions["panel"] = "Etendu"
    resultats.append(previsions)
    # Restriction UEMOA, pour comparaison avec les modeles econometriques.
    sous = previsions[previsions.iso3.isin(UEMOA)].copy()
    sous["panel"] = "UEMOA"
    resultats.append(sous)
    print(f"OK    {modele.name:16s} {len(previsions):4d} previsions "
          f"(dont {len(sous)} UEMOA)")

previsions_ml = pd.concat(resultats, ignore_index=True)
previsions_ml.to_csv("../data/previsions_ml.csv", index=False)
print(f"\\n{len(previsions_ml)} lignes ecrites")
"""),
    md("## 2. Valeurs SHAP sur l'échantillon élargi"),
    code("""
entrainement = exploitable[exploitable.annee <= 2019]
X = entrainement[FEATURES]
print(f"Echantillon SHAP : {len(X)} observations")

modeles_arbres = {}
for classe in [RandomForestModel, XGBoostModel, LightGBMModel]:
    modele = classe(features=FEATURES).fit(entrainement)
    modeles_arbres[modele.name] = modele
    explainer = shap.TreeExplainer(modele._estimateur)
    valeurs = explainer.shap_values(X)
    shap.summary_plot(valeurs, X, plot_type="bar", show=False, max_display=len(FEATURES))
    plt.title(f"Importance SHAP, {modele.name} (panel etendu, n={len(X)})")
    plt.tight_layout()
    nom_fichier = modele.name.lower().replace(" ", "_")
    plt.savefig(FIG / f"shap_{nom_fichier}_etendu.png", dpi=300)
    plt.close()
    print(f"  SHAP calcule : {modele.name}")
"""),
    code("""
# Hierarchie chiffree des variables, pour comparaison avec la phase 2.
rf = modeles_arbres["Random Forest"]
explainer = shap.TreeExplainer(rf._estimateur)
valeurs = explainer.shap_values(X)
importance = pd.Series(np.abs(valeurs).mean(axis=0), index=FEATURES).sort_values(ascending=False)
importance_pct = (100 * importance / importance.sum()).round(1)
print("=== Importance SHAP moyenne, Random Forest (% du total) ===")
print(importance_pct.to_string())
importance_pct.to_csv(FIG_MEM / "shap_importance_rf.csv")

part_persistance = importance_pct.get("credit_prive_pib_L1", 0)
print(f"\\nPart de credit_prive_pib_L1 : {part_persistance}%")
print("Si cette part reste dominante, la persistance est bien la structure")
print("principale du phenomene, c'est un resultat, pas un defaut du modele.")
"""),
    md("""
## 3. Décomposition SHAP par régime de change

**Point de méthode.** Appliquer un modèle unique à trois sous-échantillons ne
renseigne pas sur la stabilité des déterminants : les importances obtenues sont
proches par construction, puisque ce sont les mêmes arbres qui les produisent.
Un modèle est donc **estimé séparément sur chaque régime**, et la comparaison
porte sur ces trois modèles indépendants.

La décomposition du modèle global est conservée à côté, uniquement pour montrer
ce que la première méthode aurait laissé croire.
"""),
    code("""
REGIMES_ETUDIES = ["UEMOA", "CEMAC", "flottant"]
MIN_OBS_REGIME = 50

# a) Modeles estimes separement sur chaque regime.
importances_propres = {}
for regime in REGIMES_ETUDIES:
    sous = entrainement[entrainement.regime_change == regime]
    if len(sous) < MIN_OBS_REGIME:
        print(f"  {regime} : {len(sous)} obs, insuffisant pour une estimation separee")
        continue
    modele_regime = RandomForestModel(features=FEATURES).fit(sous)
    v = shap.TreeExplainer(modele_regime._estimateur).shap_values(sous[FEATURES])
    imp = pd.Series(np.abs(v).mean(axis=0), index=FEATURES)
    importances_propres[regime] = (100 * imp / imp.sum()).round(1)

    shap.summary_plot(v, sous[FEATURES], plot_type="bar", show=False,
                      max_display=len(FEATURES))
    plt.title(f"Importance SHAP, modele propre au regime {regime} (n={len(sous)})")
    plt.tight_layout()
    plt.savefig(FIG / f"shap_rf_{regime.lower()}.png", dpi=300)
    plt.close()
    print(f"  Modele estime sur {regime} : {len(sous)} observations")

# b) Modele global applique aux memes sous-echantillons, pour comparaison.
importances_globales = {}
for regime in importances_propres:
    sous = entrainement[entrainement.regime_change == regime]
    v = explainer.shap_values(sous[FEATURES])
    imp = pd.Series(np.abs(v).mean(axis=0), index=FEATURES)
    importances_globales[regime] = (100 * imp / imp.sum()).round(1)
"""),
    code("""
tableau_propres = pd.DataFrame(importances_propres)
tableau_propres = tableau_propres.sort_values(by=list(tableau_propres)[0], ascending=False)
print("=== Importance SHAP, un modele estime par regime (% du total) ===")
print(tableau_propres.to_string())
tableau_propres.to_csv(FIG_MEM / "shap_par_regime.csv")

print()
print("=== Pour comparaison : modele global applique aux memes sous-echantillons ===")
print(pd.DataFrame(importances_globales).loc[tableau_propres.index].to_string())
pd.DataFrame(importances_globales).to_csv(FIG_MEM / "shap_par_regime_modele_global.csv")

ecart = (tableau_propres.max(axis=1) - tableau_propres.min(axis=1)).sort_values(ascending=False)
print()
print("Amplitude entre regimes, modeles estimes separement (points de pourcentage) :")
print(ecart.head(5).to_string())
"""),
    md("## 4. Beeswarm, Random Forest"),
    code("""
shap.summary_plot(valeurs, X, show=False, max_display=len(FEATURES))
plt.title("SHAP beeswarm, Random Forest, panel etendu")
plt.tight_layout()
plt.savefig(FIG / "shap_rf_beeswarm.png", dpi=300)
plt.close()
print("Beeswarm enregistre.")
"""),
    md("""
## 5. Domaine de validité des modèles

Deux diagnostics conditionnent la lecture des résultats par régime de change.

Le premier est le **plafond d'extrapolation**. Un ensemble d'arbres prédit une
moyenne de valeurs observées dans ses feuilles : il ne peut donc jamais sortir
de l'intervalle de la cible d'apprentissage. Un pays dont le crédit dépasse tout
ce que le panel contient sera systématiquement sous-prédit, quelle que soit la
qualité du modèle.

Le second est la **complétude des variables explicatives** sur les lignes à
prédire. Une ligne incomplète est complétée par les médianes d'apprentissage :
la prévision porte alors sur un pays fictif, proche de la médiane du panel.
"""),
    code("""
etendu_test = etendu[etendu.annee >= 2010]
observe_max = etendu_test["credit_prive_pib"].max()

print("=== Plafond d'extrapolation, panel etendu ===")
print(f"Maximum observe sur la periode de test : {observe_max:.1f} % du PIB")
lignes_plafond = []
for nom, groupe in previsions_ml[previsions_ml.panel == "Etendu"].groupby("modele"):
    lignes_plafond.append({
        "Modele": nom,
        "Prevision maximale": round(groupe["prevu"].max(), 1),
        "Reel maximal": round(groupe["reel"].max(), 1),
        "Ecart au sommet": round(groupe["reel"].max() - groupe["prevu"].max(), 1),
    })
plafond = pd.DataFrame(lignes_plafond).sort_values("Prevision maximale")
print(plafond.to_string(index=False))
plafond.to_csv(FIG_MEM / "plafond_extrapolation.csv", index=False)
print()
print("Les trois methodes a base d'arbres ne depassent jamais un plafond situe bien")
print("au-dessous du maximum observe. La regression penalisee, lineaire, l'atteint.")
"""),
    code("""
print("=== Part des lignes de test completees par des medianes ===")
incompletes = etendu_test[FEATURES].isna().any(axis=1)
detail = (
    pd.DataFrame({"regime": etendu_test["regime_change"],
                  "iso3": etendu_test["iso3"],
                  "incomplete": incompletes})
    .groupby("regime")["incomplete"]
    .agg(["mean", "size"])
)
detail.columns = ["part_incompletes", "n_lignes"]
detail["part_incompletes"] = (100 * detail["part_incompletes"]).round(1)
print(detail.to_string())

par_pays = (
    pd.DataFrame({"iso3": etendu_test["iso3"], "incomplete": incompletes})
    .groupby("iso3")["incomplete"].mean().mul(100).round(1).sort_values(ascending=False)
)
print()
print("Pays dont plus de la moitie des lignes de test sont incompletes :")
print(par_pays[par_pays > 50].to_string())
detail.to_csv(FIG_MEM / "completude_lignes_test.csv")
"""),
    md("""
## 6. Synthèse

Le point à vérifier est la hiérarchie des variables. En phase 2, sur 152 observations,
`credit_L1` écrasait tout : c'est le comportement attendu d'un arbre entraîné sur un
échantillon trop court, qui n'apprend que la persistance.

Si l'élargissement à environ 500 observations d'entraînement fait remonter les variables
macroéconomiques, l'objectif est atteint. Si `credit_L1` domine toujours, la conclusion
est que la persistance est la structure dominante du crédit bancaire dans la zone, ce qui
doit alors être énoncé comme résultat, et confronté à la performance de la marche
aléatoire au notebook 05.

Les deux diagnostics de la section 5 commandent, eux, la lecture de toute comparaison
entre régimes de change : un écart de performance entre groupes de pays peut refléter
le régime, mais aussi le seul fait qu'un pays sorte du domaine d'apprentissage des
modèles. Le notebook 05 tranche entre les deux.
"""),
]


NB05 = [
    md("""
# Notebook 05, Comparaison finale des neuf modèles

Tous les modèles ont été évalués sur les mêmes quinze origines glissantes, via
la même interface. Ce notebook les compare et teste la **significativité** des
écarts, ce qui manquait à la phase 2.

Quatre sorties destinées au chapitre 4 :

1. Les tableaux comparatifs avec intervalles de confiance bootstrap, un par périmètre
2. Les tests de Diebold-Mariano contre la marche aléatoire, **un par périmètre également**
3. L'analyse des performances par régime de change
4. La comparaison entre prévision conditionnelle et prévision strictement ex ante
"""),
    code(PREAMBULE + """
from src.data import UEMOA, add_lags, decaler_exogenes, load_panel
from src.validation import (
    bootstrap_annees_ic,
    diebold_mariano,
    echelle_naive_panel,
    rmse,
    tableau_comparatif,
    tests_dm_contre_reference,
)

econo = pd.read_csv("../data/previsions_econometriques.csv")
ml = pd.read_csv("../data/previsions_ml.csv")

toutes = pd.concat([econo, ml[ml.panel == "UEMOA"]], ignore_index=True)
toutes = toutes.dropna(subset=["reel", "prevu"])

print(f"{toutes['modele'].nunique()} modeles, {len(toutes)} previsions exploitables")
print()
print(toutes.groupby("modele").size().sort_values(ascending=False).to_string())
"""),
    md("""
## 1. Deux périmètres, deux tableaux, deux séries de tests

**Point méthodologique décisif.** ARIMA et ARDL sont estimés sur le Bénin seul :
ils produisent 15 prévisions. Les modèles de panel et de machine learning en
produisent 120, sur les 8 pays de l'UEMOA. Leurs RMSE **ne sont pas comparables** :
un RMSE calculé sur un seul pays et un RMSE calculé sur huit pays hétérogènes ne
mesurent pas la même chose.

Deux périmètres sont donc traités séparément, **de bout en bout** :

- **Périmètre Bénin.** Tous les modèles restreints aux mêmes 15 observations.
  C'est la seule comparaison strictement valide, et celle à citer dans le mémoire.
- **Périmètre UEMOA.** Les modèles capables de couvrir les 8 pays. ARIMA et ARDL
  en sont absents par construction.

La distinction vaut pour les métriques **et pour les tests**. Confronter un RMSE
béninois à une p-valeur calculée sur huit pays reviendrait à reproduire, au stade
du test, l'erreur que la séparation des tableaux avait pour objet de corriger.
"""),
    code("""
uemoa = load_panel("uemoa")
apprentissage = uemoa[uemoa.annee < 2010]
# Echelle de la MASE calculee a l'interieur de chaque pays : concatener les
# series nationales ferait passer un changement de pays pour une variation.
echelle_uemoa = echelle_naive_panel(apprentissage)
echelle_benin = echelle_naive_panel(apprentissage[apprentissage.iso3 == "BEN"])
print(f"Echelle MASE, panel UEMOA : {echelle_uemoa:.3f}")
print(f"Echelle MASE, Benin seul  : {echelle_benin:.3f}")

print()
print("=" * 78)
print("TABLEAU A, perimetre BENIN (comparaison stricte, memes observations)")
print("=" * 78)
benin = toutes[toutes.iso3 == "BEN"]
tableau_benin = tableau_comparatif(benin, echelle_benin, n_min=5, taille_bloc=4)
print(tableau_benin.to_string(index=False))
tableau_benin.to_csv(FIG_MEM / "tableau_comparatif_benin.csv", index=False)

print()
print("=" * 78)
print("TABLEAU B, perimetre UEMOA, 8 pays (ARIMA et ARDL exclus par construction)")
print("=" * 78)
panel_complet = toutes[toutes.groupby("modele")["iso3"].transform("nunique") > 1]
tableau_uemoa = tableau_comparatif(panel_complet, echelle_uemoa)
print(tableau_uemoa.to_string(index=False))
tableau_uemoa.to_csv(FIG_MEM / "tableau_comparatif_uemoa.csv", index=False)

# Tableau de reference pour le reste du notebook et le chapitre 4.
tableau = tableau_benin
tableau.to_csv(FIG_MEM / "tableau_comparatif_9_modeles.csv", index=False)
"""),
    md("""
## 2. Test de Diebold-Mariano contre la marche aléatoire

**C'est le résultat central du mémoire.** Un modèle qui ne bat pas significativement
une simple marche aléatoire n'apporte rien, quel que soit son RMSE.

Ce tableau doit être publié tel quel, y compris si la plupart des modèles ressortent
en « non distinguable ». Une conclusion honnête sur l'absence d'écart significatif
vaut mieux qu'un classement par RMSE que rien n'étaye.

Sur le périmètre UEMOA, deux versions du test sont produites. La version **empilée**
traite les 120 couples pays-année comme indépendants ; la version **agrégée** moyenne
d'abord le différentiel de perte sur les pays de chaque année, ce qui neutralise la
dépendance transversale que le test CD de Pesaran met en évidence sur ce panel. C'est
la version agrégée qui fonde le verdict.
"""),
    code("""
print("=" * 78)
print("TESTS SUR LE PERIMETRE BENIN (15 observations, un seul pays)")
print("=" * 78)
dm_benin = tests_dm_contre_reference(benin)
print(dm_benin[["Modele", "DM_empile", "p_empile", "Verdict", "N_obs"]].to_string(index=False))
dm_benin.to_csv(FIG_MEM / "diebold_mariano_benin.csv", index=False)

def compter(table):
    return (
        int((table.Verdict == "bat la naive").sum()),
        int((table.Verdict == "non distinguable").sum()),
        int((table.Verdict == "battu par la naive").sum()),
    )

bat, egal, battu = compter(dm_benin)
print(f"\\nBattent la naive : {bat}   Non distinguables : {egal}   Battus : {battu}")
"""),
    code("""
print("=" * 78)
print("TESTS SUR LE PERIMETRE UEMOA (120 observations, 8 pays)")
print("=" * 78)
dm_uemoa = tests_dm_contre_reference(panel_complet)
print(dm_uemoa.to_string(index=False))
dm_uemoa.to_csv(FIG_MEM / "diebold_mariano_uemoa.csv", index=False)

bat_u, egal_u, battu_u = compter(dm_uemoa)
print(f"\\nBattent la naive : {bat_u}   Non distinguables : {egal_u}   Battus : {battu_u}")
print()
print("Ecart entre les deux versions du test, en p-valeur :")
comparaison_tests = dm_uemoa[["Modele", "p_empile", "p_agrege"]].copy()
comparaison_tests["rapport"] = (comparaison_tests.p_agrege / comparaison_tests.p_empile).round(1)
print(comparaison_tests.to_string(index=False))
print()
print("Le test empile conclut plus souvent au rejet : ignorer la dependance")
print("transversale revient a se croire en possession de 120 observations")
print("independantes alors que le panel n'en fournit que quinze de vraiment telles.")
"""),
    md("""
**Lecture.** Sur le périmètre Bénin comme sur le périmètre UEMOA, aucune statistique
de Diebold-Mariano n'est négative et significative : aucun modèle ne bat la prévision
naïve. Les deux périmètres diffèrent en revanche sur le nombre de modèles
significativement **battus** par elle, ce qui est attendu, puisqu'ils ne portent ni
sur le même nombre d'observations ni sur la même population de pays.
"""),
    md("## 3. Comparaison des deux meilleurs modèles entre eux"),
    code("""
deux = tableau.nsmallest(2, "RMSE")["Modele"].tolist()
a = benin[benin.modele == deux[0]].set_index(["iso3", "annee"])
b = benin[benin.modele == deux[1]].set_index(["iso3", "annee"])
commun = a.index.intersection(b.index)

stat, p = diebold_mariano(
    (a.loc[commun, "reel"] - a.loc[commun, "prevu"]).to_numpy(),
    (b.loc[commun, "reel"] - b.loc[commun, "prevu"]).to_numpy(),
)
print(f"{deux[0]} contre {deux[1]}, perimetre Benin ({len(commun)} observations)")
print(f"  DM = {stat:.3f}, p = {p:.4f}")
print(" ", "ecart SIGNIFICATIF" if p < 0.05 else "ecart NON significatif")
"""),
    md("## 4. Figure de comparaison avec barres d'erreur"),
    code("""
t = tableau.sort_values("RMSE")
fig, ax = plt.subplots(figsize=(11, 6))
y_pos = np.arange(len(t))
erreurs = np.vstack([t["RMSE"] - t["RMSE_IC_bas"], t["RMSE_IC_haut"] - t["RMSE"]])
couleurs = ["#c44e52" if m == "Marche aleatoire" else "#4c72b0" for m in t["Modele"]]

ax.barh(y_pos, t["RMSE"], xerr=erreurs, color=couleurs, capsize=4)
ax.set_yticks(y_pos)
ax.set_yticklabels(t["Modele"])
ax.invert_yaxis()
ax.set_xlabel("RMSE en origine glissante (intervalle de confiance a 95%)")
ax.set_title("Comparaison des modeles, perimetre Benin, quinze origines, 2010-2024")
ax.grid(alpha=0.3, axis="x")
fig.savefig(FIG_MEM / "comparaison_9_modeles_ic.png", dpi=300)
plt.show()

print("En rouge : la marche aleatoire. Tout modele dont l'intervalle de confiance")
print("recouvre le sien n'est pas significativement meilleur.")
"""),
    md("""
## 5. Performance par régime de change

Le panel étendu autorise une comparaison inaccessible sur le périmètre restreint.
Elle demande trois précautions, faute desquelles la conclusion s'inverse.

**Première précaution, le niveau.** Le ratio de crédit va de 3 % du PIB en Sierra
Leone à près de 60 % au Cap-Vert. Un RMSE agrégé sur des pays d'échelles aussi
différentes n'est pas interprétable : le MAPE figure donc systématiquement à côté.

**Deuxième précaution, le classement.** Le Cap-Vert n'est pas un pays à change
flottant. Son escudo est ancré à parité fixe sur l'euro. Il constitue son propre
groupe et ne peut servir à mesurer l'effet d'un régime flottant.

**Troisième précaution, le domaine de validité.** Le notebook 04 établit que les
modèles à base d'arbres plafonnent bien au-dessous du maximum observé, et que le
Cap-Vert n'a aucune observation complète. Le détail par pays est donc affiché.
"""),
    code("""
ml_etendu = pd.read_csv("../data/previsions_ml.csv")
ml_etendu = ml_etendu[ml_etendu.panel == "Etendu"].dropna(subset=["reel", "prevu"])

etendu = load_panel("etendu")
regimes = etendu.drop_duplicates("iso3").set_index("iso3")["regime_change"]
ml_etendu["regime"] = ml_etendu["iso3"].map(regimes)
ml_etendu["ape"] = (ml_etendu.reel - ml_etendu.prevu).abs() / ml_etendu.reel.abs() * 100

def par_regime(donnees, colonne):
    lignes = []
    for (modele, regime), g in donnees.groupby(["modele", "regime"]):
        lignes.append({"Modele": modele, "Regime": regime,
                       "RMSE": round(rmse(g["reel"], g["prevu"]), 3),
                       "MAPE": round(g["ape"].mean(), 2), "N": len(g)})
    return pd.DataFrame(lignes).pivot(index="Modele", columns="Regime", values=colonne)

print("=== RMSE par regime de change (modeles ML, panel etendu) ===")
rmse_regime = par_regime(ml_etendu, "RMSE")
print(rmse_regime.to_string())
print()
print("=== MAPE par regime de change, en pourcentage ===")
mape_regime = par_regime(ml_etendu, "MAPE")
print(mape_regime.to_string())
print()
print("Effectifs :", ml_etendu.groupby("regime").size().to_dict())

rmse_regime.to_csv(FIG_MEM / "rmse_par_regime.csv")
mape_regime.to_csv(FIG_MEM / "mape_par_regime.csv")
"""),
    code("""
# Detail par pays : un RMSE de groupe peut etre porte par un seul pays.
detail = []
for (iso3, modele), g in ml_etendu.groupby(["iso3", "modele"]):
    detail.append({"iso3": iso3, "regime": regimes[iso3], "Modele": modele,
                   "RMSE": round(rmse(g["reel"], g["prevu"]), 2),
                   "MAPE": round(g["ape"].mean(), 1),
                   "niveau_moyen": round(g["reel"].mean(), 1)})
detail = pd.DataFrame(detail)
rf_detail = detail[detail.Modele == "Random Forest"].sort_values("RMSE", ascending=False)
print("=== Random Forest, RMSE par pays, du plus mal predit au mieux predit ===")
print(rf_detail[["iso3", "regime", "niveau_moyen", "RMSE", "MAPE"]].to_string(index=False))
detail.to_csv(FIG_MEM / "rmse_par_pays.csv", index=False)
"""),
    code("""
# Ce que donnait le classement anterieur, qui rangeait le Cap-Vert parmi les
# pays a change flottant, compare au classement corrige.
print("=== Effet du classement du Cap-Vert sur la comparaison entre regimes ===")
ancien_classement = ml_etendu.copy()
ancien_classement["regime"] = ancien_classement["regime"].replace(
    {"ancrage fixe": "flottant"}
)
avant = par_regime(ancien_classement, "RMSE")[["CEMAC", "UEMOA", "flottant"]]
apres = par_regime(ml_etendu, "RMSE")[["CEMAC", "UEMOA", "flottant"]]

print("RMSE avec le Cap-Vert range parmi les flottants (classement anterieur) :")
print(avant.to_string())
print()
print("RMSE avec le Cap-Vert dans son propre groupe (classement corrige) :")
print(apres.to_string())
print()
rapport_avant = (avant["flottant"] / avant[["CEMAC", "UEMOA"]].mean(axis=1)).round(2)
rapport_apres = (apres["flottant"] / apres[["CEMAC", "UEMOA"]].mean(axis=1)).round(2)
comparatif = pd.DataFrame({"rapport avant": rapport_avant, "rapport apres": rapport_apres})
print("Rapport entre le RMSE des flottants et celui des deux unions monetaires :")
print(comparatif.to_string())
print()
print("Un seul pays deplace fait passer ce rapport d'environ sept a environ un.")
print("L'ecart de performance attribuable au regime de change disparait : les pays a")
print("change flottant sont predits aussi bien que ceux de la zone franc, et mieux")
print("que ceux de la CEMAC sur trois modeles sur quatre.")
"""),
    code("""
# Confirmation par le modele lineaire, qui lui sait extrapoler.
print("=== Ecart entre modele lineaire et modeles a base d'arbres, Cap-Vert ===")
cpv = ml_etendu[ml_etendu.iso3 == "CPV"]
apercu = cpv.groupby("modele").agg(
    reel_moyen=("reel", "mean"),
    prevu_moyen=("prevu", "mean"),
    RMSE=("reel", lambda s: np.nan),
).round(1)
apercu["RMSE"] = [round(rmse(g["reel"], g["prevu"]), 2)
                  for _, g in cpv.groupby("modele")]
print(apercu.to_string())
print()
print("Si l'ecart tenait a la volatilite du regime de change, il frapperait aussi la")
print("regression penalisee. Il ne la frappe pas : c'est un defaut d'extrapolation")
print("des methodes a base d'arbres, pas une propriete du regime monetaire.")
"""),
    code("""
# Volatilite effective du credit par regime, sur variations annuelles.
etendu_tri = etendu.sort_values(["iso3", "annee"]).copy()
etendu_tri["variation"] = etendu_tri.groupby("iso3")["credit_prive_pib"].diff()
volatilite = etendu_tri.groupby("regime_change").agg(
    niveau_moyen=("credit_prive_pib", "mean"),
    dispersion_niveau=("credit_prive_pib", "std"),
    volatilite_variations=("variation", "std"),
).round(2)
print("=== Niveau et volatilite du credit par regime ===")
print(volatilite.to_string())
volatilite.to_csv(FIG_MEM / "volatilite_par_regime.csv")
print()
print("La dispersion des niveaux et la volatilite des variations annuelles sont deux")
print("grandeurs distinctes. C'est la seconde qui gouverne la difficulte de prevision")
print("a un an, et elle ne classe pas les regimes dans le meme ordre que la premiere.")
"""),
    md("""
## 6. Prévision conditionnelle et prévision ex ante

Les modèles reçoivent par défaut les variables explicatives **datées de l'année
prédite**. Prédire le crédit de 2020 en connaissant la croissance et l'inflation de
2020 n'est pas une prévision au sens strict : c'est une prévision conditionnelle,
qui suppose connu ce qui ne l'est pas encore.

Cette convention avantage tous les modèles face à la marche aléatoire, qui ne
dispose, elle, que du passé. Le tableau ci-dessous mesure cet avantage en rejouant
l'intégralité du protocole avec des explicatives retardées d'un an.
"""),
    code("""
from src.models import (
    AndersonHsiaoModel, ArdlModel, ArimaModel, ElasticNetModel, LightGBMModel,
    MarcheAleatoire, PanelFEModel, RandomForestModel, XGBoostModel,
)
from src.config import EXOG_ARDL_DEFAUT, FEATURES_DEFAUT
from src.validation import evaluer_en_origine_glissante

uemoa_lags = add_lags(load_panel("uemoa"), ["credit_prive_pib"], lags=(1, 2))
exog_panel = ["credit_prive_pib_L1", "pib_croissance", "inflation_ipc",
              "masse_monetaire_m2_pib", "ouverture_commerciale", "ide_pib"]
exog_ah = [c for c in exog_panel if c != "credit_prive_pib_L1"]

uemoa_ex, exog_panel_ex = decaler_exogenes(uemoa_lags, exog_panel)
_, exog_ah_ex = decaler_exogenes(uemoa_lags, exog_ah)
uemoa_ex, exog_ardl_ex = decaler_exogenes(uemoa_ex, list(EXOG_ARDL_DEFAUT))

variantes = {
    "Panel FE": (PanelFEModel(exog=exog_panel), PanelFEModel(exog=exog_panel_ex)),
    "Anderson-Hsiao IV": (AndersonHsiaoModel(exog=exog_ah),
                          AndersonHsiaoModel(exog=exog_ah_ex)),
    "ARDL": (ArdlModel(pays_cible="BEN", exog=list(EXOG_ARDL_DEFAUT)),
             ArdlModel(pays_cible="BEN", exog=list(EXOG_ARDL_DEFAUT), conditionnel=False)),
    "ARIMA": (ArimaModel(pays_cible="BEN"), ArimaModel(pays_cible="BEN")),
}

reference_ex = evaluer_en_origine_glissante(MarcheAleatoire(), uemoa_ex)
print("Reference naive prete :", len(reference_ex), "previsions")
"""),
    code("""
def confronter(previsions, reference):
    g = previsions.set_index(["iso3", "annee"]).sort_index()
    r = reference.set_index(["iso3", "annee"]).sort_index()
    commun = g.index.intersection(r.index)
    g, r = g.loc[commun], r.loc[commun]
    valide = g["prevu"].notna()
    g, r = g[valide], r[valide]
    stat, p = diebold_mariano((g.reel - g.prevu).to_numpy(), (r.reel - r.prevu).to_numpy())
    return round(rmse(g.reel, g.prevu), 3), round(stat, 3), round(p, 4), len(g)

lignes_ex = []
for nom, (conditionnel, ex_ante) in variantes.items():
    for libelle, modele, donnees in [
        ("conditionnelle", conditionnel, uemoa_ex),
        ("ex ante", ex_ante, uemoa_ex),
    ]:
        try:
            prev = evaluer_en_origine_glissante(modele, donnees)
        except Exception as exc:
            print(f"ECHEC {nom} {libelle} : {exc}")
            continue
        r, stat, p, n = confronter(prev, reference_ex)
        lignes_ex.append({"Modele": nom, "Protocole": libelle, "RMSE": r,
                          "DM": stat, "p_value": p, "N": n})
        print(f"OK    {nom:20s} {libelle:15s} RMSE={r:6.3f}  p={p:.4f}")
"""),
    code("""
etendu_lags = add_lags(load_panel("etendu"), ["credit_prive_pib"], lags=(1,))
features = [f for f in FEATURES_DEFAUT if f in etendu_lags.columns]
etendu_ex, features_ex = decaler_exogenes(etendu_lags, features)
reference_etendu = evaluer_en_origine_glissante(MarcheAleatoire(), etendu_ex)

for classe in [ElasticNetModel, RandomForestModel, XGBoostModel, LightGBMModel]:
    for libelle, colonnes in [("conditionnelle", features), ("ex ante", features_ex)]:
        modele = classe(features=colonnes)
        try:
            prev = evaluer_en_origine_glissante(modele, etendu_ex)
        except Exception as exc:
            print(f"ECHEC {modele.name} {libelle} : {exc}")
            continue
        prev = prev[prev.iso3.isin(UEMOA)]
        r, stat, p, n = confronter(prev, reference_etendu[reference_etendu.iso3.isin(UEMOA)])
        lignes_ex.append({"Modele": modele.name, "Protocole": libelle, "RMSE": r,
                          "DM": stat, "p_value": p, "N": n})
        print(f"OK    {modele.name:20s} {libelle:15s} RMSE={r:6.3f}  p={p:.4f}")
"""),
    code("""
robustesse = pd.DataFrame(lignes_ex)
tableau_ex = robustesse.pivot(index="Modele", columns="Protocole", values="RMSE")
tableau_p = robustesse.pivot(index="Modele", columns="Protocole", values="p_value")
tableau_ex["degradation"] = (tableau_ex["ex ante"] - tableau_ex["conditionnelle"]).round(3)
tableau_ex["p conditionnelle"] = tableau_p["conditionnelle"]
tableau_ex["p ex ante"] = tableau_p["ex ante"]
tableau_ex = tableau_ex.sort_values("conditionnelle")

print("=== RMSE selon le protocole, perimetre UEMOA ===")
print(tableau_ex.to_string())
robustesse.to_csv(FIG_MEM / "robustesse_ex_ante.csv", index=False)
tableau_ex.to_csv(FIG_MEM / "comparaison_protocoles.csv")

degrade = int((tableau_ex["degradation"] > 0).sum())
ameliore = int((tableau_ex["degradation"] < 0).sum())
ex_ante = robustesse[robustesse.Protocole == "ex ante"]
battent = int(((ex_ante.p_value < 0.05) & (ex_ante.DM < 0)).sum())
print()
print(f"{degrade} modeles se degradent, {ameliore} s'ameliorent en protocole ex ante.")
print(f"Modeles battant significativement la naive en protocole ex ante : {battent}")
print()
print("Deux enseignements, et un seul est celui attendu.")
print()
print("Le premier est que le retrait des explicatives contemporaines n'amene aucun")
print("modele a battre la marche aleatoire. La conclusion centrale du memoire ne")
print("depend donc pas de la convention retenue, ce qui etait le point a etablir.")
print()
print("Le second n'etait pas attendu : connaitre les exogenes de l'annee predite")
print("degrade la prevision d'un modele sur deux. Leurs coefficients sont estimes")
print("avec trop d'imprecision pour que l'information supplementaire soit exploitable.")
print("C'est une confirmation de plus que le signal predictif reside dans la valeur")
print("retardee du credit, et non dans l'environnement macroeconomique courant.")
"""),
    md("""
## 7. Synthèse

Quatre questions à trancher pour le chapitre 4 :

1. **Combien de modèles battent significativement la marche aléatoire ?**
   C'est la seule question qui compte pour conclure sur l'utilité des modèles,
   et elle se pose périmètre par périmètre.
2. **Les deux meilleurs sont-ils distinguables ?** Si non, il faut le dire au
   lieu de désigner un vainqueur.
3. **La performance varie-t-elle par régime de change ?** La réponse dépend de
   l'indicateur retenu, du classement des pays et du domaine de validité des
   modèles. Les trois doivent être établis avant de conclure.
4. **Le classement résiste-t-il au passage en protocole ex ante ?** Si les
   modèles se dégradent quand on leur retire les explicatives contemporaines,
   c'est que la comparaison publiée leur était favorable.
"""),
]


NB06 = [
    md("""
# Notebook 06, Tableau de bord et figures du mémoire

Produit les livrables destinés au chapitre 4 : figures 300 DPI, tableau LaTeX,
et le récapitulatif chiffré à citer dans le texte.

Le tableau LaTeX associe les métriques et les p-valeurs **du même périmètre**.
Croiser un RMSE béninois et une p-valeur calculée sur huit pays produirait un
tableau apparemment cohérent mais dont les deux moitiés ne parleraient pas de
la même chose.
"""),
    code(PREAMBULE + """
from src.data import UEMOA, load_panel
from src.validation import rmse

uemoa = load_panel("uemoa")
etendu = load_panel("etendu")

econo = pd.read_csv("../data/previsions_econometriques.csv")
ml = pd.read_csv("../data/previsions_ml.csv")
toutes = pd.concat([econo, ml[ml.panel == "UEMOA"]], ignore_index=True).dropna(
    subset=["reel", "prevu"]
)
tableau = pd.read_csv(FIG_MEM / "tableau_comparatif_benin.csv")
tableau_uemoa = pd.read_csv(FIG_MEM / "tableau_comparatif_uemoa.csv")
dm_benin = pd.read_csv(FIG_MEM / "diebold_mariano_benin.csv")
dm_uemoa = pd.read_csv(FIG_MEM / "diebold_mariano_uemoa.csv")
print(f"{tableau.Modele.nunique()} modeles compares sur le perimetre Benin")
print(f"{tableau_uemoa.Modele.nunique()} modeles compares sur le perimetre UEMOA")
"""),
    md("## 1. Tableau de bord des 21 pays"),
    code("""
pays_tries = (
    etendu.groupby(["regime_change", "pays"])["credit_prive_pib"]
    .mean().sort_values(ascending=False).index.tolist()
)
couleurs = {"UEMOA": "#4c72b0", "CEMAC": "#dd8452", "flottant": "#55a868",
            "ancrage fixe": "#8172b3"}

fig, axes = plt.subplots(3, 7, figsize=(22, 10), sharex=True)
for ax, (regime, pays) in zip(axes.flatten(), pays_tries):
    g = etendu[(etendu.pays == pays)].sort_values("annee")
    ax.plot(g["annee"], g["credit_prive_pib"], linewidth=1.6, color=couleurs[regime])
    ax.axvline(1994, color="grey", linestyle=":", linewidth=0.7)
    ax.set_title(f"{pays}\\n({regime})", fontsize=9)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7)
for ax in axes.flatten()[len(pays_tries):]:
    ax.axis("off")
fig.suptitle("Credit au secteur prive (% du PIB), 21 pays africains, 1990-2024",
             fontsize=15)
fig.tight_layout()
fig.savefig(FIG_MEM / "dashboard_tous_modeles.png", dpi=300)
fig.savefig(FIG / "dashboard_tous_modeles.png", dpi=300)
plt.show()
"""),
    md("## 2. Figure Bénin, tous modèles"),
    code("""
benin = toutes[toutes.iso3 == "BEN"].sort_values(["modele", "annee"])
fig, ax = plt.subplots(figsize=(12, 7))
reel = benin.drop_duplicates("annee").sort_values("annee")
ax.plot(reel["annee"], reel["reel"], "k-", linewidth=3, label="Observe", zorder=10)
for nom, g in benin.groupby("modele"):
    g = g.sort_values("annee")
    ax.plot(g["annee"], g["prevu"], linewidth=1.5, alpha=0.75, label=nom)
ax.set_xlabel("Annee")
ax.set_ylabel("Credit au secteur prive (% du PIB)")
ax.set_title("Benin, previsions a un an en origine glissante, tous modeles")
ax.legend(ncol=2, fontsize=9)
ax.grid(alpha=0.3)
fig.savefig(FIG_MEM / "fig_benin_tous_modeles.png", dpi=300)
plt.show()
"""),
    md("## 3. Figure des performances de test"),
    code("""
t = tableau.sort_values("RMSE")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, metrique, titre in zip(
    axes, ["RMSE", "MAPE", "MASE"],
    ["RMSE (plus bas = mieux)", "MAPE en %", "MASE (< 1 = bat la naive en echantillon)"]
):
    couleurs_barres = ["#c44e52" if m == "Marche aleatoire" else "#4c72b0"
                       for m in t["Modele"]]
    ax.barh(np.arange(len(t)), t[metrique], color=couleurs_barres)
    ax.set_yticks(np.arange(len(t)))
    ax.set_yticklabels(t["Modele"], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(titre, fontsize=10)
    ax.grid(alpha=0.3, axis="x")
    if metrique == "MASE":
        ax.axvline(1.0, color="red", linestyle="--", linewidth=1)
fig.suptitle("Performances comparees, perimetre Benin, quinze origines, 2010-2024")
fig.tight_layout()
fig.savefig(FIG_MEM / "fig_performances_test.png", dpi=300)
fig.savefig(FIG / "all_models_test_metrics.png", dpi=300)
plt.show()
"""),
    md("""
## 4. Tableaux LaTeX pour le mémoire

Un tableau par périmètre. Chacun n'associe que des grandeurs calculées sur les
mêmes observations.
"""),
    code("""
def fusionner(metriques, tests):
    fusion = metriques.merge(
        tests[["Modele", "DM_empile", "p_empile", "Verdict"]], on="Modele", how="left"
    )
    return fusion[["Modele", "RMSE", "RMSE_IC_bas", "RMSE_IC_haut", "MAE", "R2",
                   "MAPE", "MASE", "p_empile", "Verdict", "N"]]

fusion_benin = fusionner(tableau, dm_benin)
latex = fusion_benin.to_latex(
    index=False,
    float_format="%.3f",
    caption="Comparaison des modeles en origine glissante, perimetre Benin, "
            "2010-2024. Metriques et p-valeurs portent sur les memes quinze "
            "observations. La p-valeur est celle du test de Diebold-Mariano "
            "contre la marche aleatoire.",
    label="tab:comparaison_benin",
    escape=True,
)
(FIG_MEM / "tableau_comparatif.tex").write_text(latex, encoding="utf-8")
print(fusion_benin.to_string(index=False))
"""),
    code("""
fusion_uemoa = tableau_uemoa.merge(
    dm_uemoa[["Modele", "DM_agrege", "p_agrege", "Verdict"]], on="Modele", how="left"
)
fusion_uemoa = fusion_uemoa[["Modele", "RMSE", "RMSE_IC_bas", "RMSE_IC_haut", "MAE",
                             "R2", "MAPE", "MASE", "p_agrege", "Verdict", "N"]]
latex_uemoa = fusion_uemoa.to_latex(
    index=False,
    float_format="%.3f",
    caption="Comparaison des modeles en origine glissante, perimetre UEMOA, "
            "huit pays, 2010-2024. La p-valeur est celle du test de "
            "Diebold-Mariano agrege par annee, robuste a la dependance "
            "transversale.",
    label="tab:comparaison_uemoa",
    escape=True,
)
(FIG_MEM / "tableau_comparatif_uemoa.tex").write_text(latex_uemoa, encoding="utf-8")
print(fusion_uemoa.to_string(index=False))
"""),
    md("## 5. Récapitulatif chiffré pour le chapitre 4"),
    code("""
def compter(table, verdict):
    return int((table.Verdict == verdict).sum())

recap = {
    "periode": "1990-2024",
    "panel_uemoa_obs": len(uemoa),
    "panel_etendu_obs": len(etendu),
    "n_pays_etendu": int(etendu.iso3.nunique()),
    "n_modeles": int(tableau.Modele.nunique()),
    "n_origines": 15,
    "meilleur_modele": tableau.nsmallest(1, "RMSE")["Modele"].iloc[0],
    "meilleur_rmse": float(tableau.nsmallest(1, "RMSE")["RMSE"].iloc[0]),
    "meilleur_mase": float(tableau.nsmallest(1, "RMSE")["MASE"].iloc[0]),
    "rmse_marche_aleatoire": float(
        tableau.loc[tableau.Modele == "Marche aleatoire", "RMSE"].iloc[0]
    ),
    "benin_battent_la_naive": compter(dm_benin, "bat la naive"),
    "benin_non_distinguables": compter(dm_benin, "non distinguable"),
    "benin_battus_par_la_naive": compter(dm_benin, "battu par la naive"),
    "uemoa_battent_la_naive": compter(dm_uemoa, "bat la naive"),
    "uemoa_non_distinguables": compter(dm_uemoa, "non distinguable"),
    "uemoa_battus_par_la_naive": compter(dm_uemoa, "battu par la naive"),
}
pd.Series(recap).to_csv(FIG_MEM / "recap_chapitre4.csv")
for cle, valeur in recap.items():
    print(f"{cle:28s} : {valeur}")
"""),
]


NB07 = [
    md("""
# Notebook 07, Propriétés des estimateurs de panel dynamique

Les données utilisées dans ce notebook sont **simulées**. Elles ne rejoignent à aucun
moment le panel d'estimation et ne servent à produire aucun résultat empirique sur
le crédit bancaire.

Leur unique fonction est de vérifier qu'un estimateur retrouve des paramètres dont
la vraie valeur est connue par construction, et de quantifier le **biais de Nickell**
affectant l'estimateur à effets fixes en présence d'une variable dépendante retardée.

C'est la distinction qui rend l'exercice légitime : on génère des données pour
**tester une méthode**, jamais pour **produire un résultat**.
"""),
    code(PREAMBULE + """
from src.simulation import experience_nickell, simuler_panel_dynamique

# Verification prealable : le generateur produit bien ce qu'on lui demande.
apercu = simuler_panel_dynamique(N=8, T=35, rho=0.7, beta=0.5, seed=42)
print(f"Panel simule : {len(apercu)} obs, {apercu.iso3.nunique()} unites, "
      f"{apercu.annee.nunique()} periodes")
print(f"Autocorrelation moyenne d'ordre 1 : "
      f"{np.mean([s.autocorr(1) for _, s in apercu.groupby('iso3')['credit_prive_pib']]):.3f}")
print("(doit etre proche de rho = 0.7)")
"""),
    md("""
## 1. Expérience principale

Pour chaque longueur de panel T, 500 panels sont simulés avec ρ = 0,7 connu, puis
ré-estimés par les deux méthodes. N = 8, la taille du panel UEMOA.
"""),
    code("""
resultats = experience_nickell(
    N=8,
    longueurs=(10, 15, 25, 35, 50),
    rho=0.7,
    n_rep=500,
    seed=42,
)
print(resultats.round(4).to_string(index=False))
resultats.to_csv(FIG_MEM / "biais_nickell.csv", index=False)
"""),
    md("## 2. Le chiffre à citer dans le mémoire"),
    code("""
fe = resultats[resultats.estimateur == "Effets fixes"].set_index("T")
ah = resultats[resultats.estimateur == "Anderson-Hsiao"].set_index("T")

for T, libelle in [(25, "ancienne periode 2000-2024"), (35, "nouvelle periode 1990-2024")]:
    print(f"T = {T}  ({libelle})")
    print(f"  Effets fixes   : rho = {fe.loc[T, 'rho_moyen']:.4f}   "
          f"biais = {fe.loc[T, 'biais']:+.4f}")
    print(f"  Anderson-Hsiao : rho = {ah.loc[T, 'rho_moyen']:.4f}   "
          f"biais = {ah.loc[T, 'biais']:+.4f}")
    if abs(fe.loc[T, "biais"]) > 1e-9:
        reduction = 100 * (1 - abs(ah.loc[T, "biais"]) / abs(fe.loc[T, "biais"]))
        print(f"  Reduction du biais : {reduction:.1f}%")
    print()

print("Rappel : le biais de Nickell est d'ordre 1/T. Son ampleur theorique")
print("approchee vaut -(1+rho)/T, soit", f"{-(1+0.7)/25:.4f}", "a T=25 et",
      f"{-(1+0.7)/35:.4f}", "a T=35.")
"""),
    md("## 3. Figure, le biais en fonction de la longueur du panel"),
    code("""
fig, ax = plt.subplots(figsize=(10, 6))
for nom, groupe in resultats.groupby("estimateur"):
    g = groupe.sort_values("T")
    ax.errorbar(g["T"], g["biais"], yerr=g["ecart_type"],
                marker="o", capsize=4, linewidth=2, label=nom)

ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(25, color="grey", linestyle=":", linewidth=1)
ax.axvline(35, color="grey", linestyle="--", linewidth=1)
bas = ax.get_ylim()[0]
ax.annotate("T=25\\n(2000-2024)", xy=(25, bas * 0.85), fontsize=8, color="grey", ha="center")
ax.annotate("T=35\\n(1990-2024)", xy=(35, bas * 0.85), fontsize=8, color="grey", ha="center")
ax.set_xlabel("Longueur du panel (T)")
ax.set_ylabel("Biais sur rho (vraie valeur 0,7)")
ax.set_title("Biais de Nickell selon la longueur du panel, 500 replications, N=8")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(FIG_MEM / "biais_nickell.png", dpi=300)
plt.show()
"""),
    md("## 4. Sensibilité au niveau de persistance"),
    code("""
lignes = []
for rho in [0.3, 0.5, 0.7, 0.9]:
    r = experience_nickell(N=8, longueurs=(35,), rho=rho, n_rep=300, seed=42)
    for _, ligne in r.iterrows():
        lignes.append({"rho_vrai": rho, "estimateur": ligne["estimateur"],
                       "biais": round(ligne["biais"], 4)})

sensibilite = pd.DataFrame(lignes).pivot(
    index="rho_vrai", columns="estimateur", values="biais"
)
print("=== Biais a T=35 selon le niveau de persistance ===")
print(sensibilite.to_string())
sensibilite.to_csv(FIG_MEM / "biais_nickell_sensibilite.csv")
print()
print("Le biais theorique croit avec la persistance. Si cette relation n'apparait")
print("pas, l'implementation est a revoir avant d'aller plus loin.")
"""),
    md("## 5. Sensibilité à la taille transversale"),
    code("""
lignes = []
for N in [8, 21, 50]:
    r = experience_nickell(N=N, longueurs=(35,), rho=0.7, n_rep=200, seed=42)
    for _, ligne in r.iterrows():
        lignes.append({"N": N, "estimateur": ligne["estimateur"],
                       "biais": round(ligne["biais"], 4),
                       "ecart_type": round(ligne["ecart_type"], 4)})

par_N = pd.DataFrame(lignes)
print("=== Biais a T=35 selon N (8 = UEMOA, 21 = panel etendu) ===")
print(par_N.to_string(index=False))
par_N.to_csv(FIG_MEM / "biais_nickell_par_N.csv", index=False)
print()
print("Le biais de Nickell ne depend pas de N : il est d'ordre 1/T.")
print("Elargir le panel a 21 pays reduit la VARIANCE de l'estimateur, pas son biais.")
"""),
    md("""
## 6. Conclusion

Ce que cette simulation établit, et qui doit figurer au chapitre 4 :

1. L'ampleur chiffrée du biais de Nickell à T=25 et à T=35, mesurée et non postulée.
2. La réduction du biais obtenue par l'estimateur d'Anderson-Hsiao.
3. Le fait que l'élargissement du panel à 21 pays réduit la variance mais pas le
   biais, seul l'allongement de T le réduit.

Si le biais mesuré à T=35 s'avère négligeable, c'est également un résultat : il valide
rétrospectivement l'usage de l'estimateur à effets fixes sur cette période.
"""),
]


# 08 - Projection indicative

NB08 = [
    md("""
# Notebook 08, Projection indicative du crédit béninois, 2025-2026

Ce carnet produit la figure et le tableau de la section consacrée aux projections
du chapitre 4. Il existe pour une raison précise : ces deux livrables circulaient
auparavant sans code associé, ce qui les rendait invérifiables.

**Statut de l'exercice.** Aucun des modèles ne bat significativement la prévision
naïve sur les quinze origines d'évaluation. Il n'existe donc aucun fondement
statistique permettant de préférer l'une de ces trajectoires à la reconduction de
la valeur observée en 2024. Les écarts entre modèles mesurent une incertitude, ils
ne décrivent pas des scénarios concurrents.
"""),
    code(PREAMBULE + """
from src.config import EXOG_ARDL_DEFAUT, FEATURES_DEFAUT
from src.data import add_lags, load_panel
from src.models import (
    AndersonHsiaoModel, ArdlModel, ArimaModel, MarcheAleatoire, PanelFEModel,
    RandomForestModel,
)

ANNEES_PROJETEES = [2025, 2026]
PAYS = "BEN"
DEBUT_MOYENNE = 2015

uemoa = add_lags(load_panel("uemoa"), ["credit_prive_pib"], lags=(1, 2))
etendu = add_lags(load_panel("etendu"), ["credit_prive_pib"], lags=(1,))
derniere_annee = int(uemoa.annee.max())
observe_2024 = float(
    uemoa[(uemoa.iso3 == PAYS) & (uemoa.annee == derniere_annee)]["credit_prive_pib"].iloc[0]
)
print(f"Derniere observation : {derniere_annee}, {observe_2024:.2f} % du PIB")
"""),
    md("""
## 1. Scénario tendanciel

Les variables explicatives sont fixées à leur moyenne 2015-2024. C'est une
hypothèse d'environnement macroéconomique inchangé, pas une prévision de ces
variables.
"""),
    code("""
recent = uemoa[(uemoa.iso3 == PAYS) & (uemoa.annee >= DEBUT_MOYENNE)]
numeriques = recent.select_dtypes(include=[np.number]).columns
moyennes = recent[numeriques].mean()

modele_ligne = uemoa[(uemoa.iso3 == PAYS) & (uemoa.annee == derniere_annee)].iloc[0]

def construire_futur(annees, valeur_initiale):
    \"\"\"Cadre de projection : une ligne par annee, exogenes au niveau tendanciel.\"\"\"
    lignes = []
    for annee in annees:
        ligne = modele_ligne.copy()
        for col in numeriques:
            if col not in ("annee", "credit_prive_pib", "credit_prive_pib_L1"):
                ligne[col] = moyennes[col]
        ligne["annee"] = annee
        ligne["credit_prive_pib"] = np.nan
        ligne["credit_prive_pib_L1"] = np.nan
        lignes.append(ligne)
    cadre = pd.DataFrame(lignes).reset_index(drop=True)
    cadre.loc[0, "credit_prive_pib_L1"] = valeur_initiale
    return cadre

print(f"Moyennes {DEBUT_MOYENNE}-{derniere_annee} retenues pour le scenario :")
for col in ["pib_croissance", "inflation_ipc", "masse_monetaire_m2_pib",
            "ouverture_commerciale", "bceao_taux_directeur"]:
    if col in moyennes:
        print(f"  {col:26s} {moyennes[col]:7.2f}")
"""),
    md("## 2. Projection récursive, modèle par modèle"),
    code("""
exog_panel = ["credit_prive_pib_L1", "pib_croissance", "inflation_ipc",
              "masse_monetaire_m2_pib", "ouverture_commerciale", "ide_pib"]
exog_ah = [c for c in exog_panel if c != "credit_prive_pib_L1"]
features = [f for f in FEATURES_DEFAUT if f in etendu.columns]

# Deux familles de modeles, deux facons de projeter sur plusieurs annees.
#
# ARIMA et ARDL portent leur propre recurrence : ils recoivent les deux annees
# d'un coup et enchainent eux-memes les pas. Les modeles qui lisent le retard
# du credit dans la ligne a predire, panel a effets fixes et foret aleatoire,
# doivent au contraire etre appeles annee par annee, la valeur predite venant
# alimenter le retard de la suivante.
modeles = {
    "Marche aleatoire": (MarcheAleatoire(), uemoa, False),
    "ARIMA": (ArimaModel(pays_cible=PAYS), uemoa, False),
    "ARDL": (ArdlModel(pays_cible=PAYS, exog=list(EXOG_ARDL_DEFAUT)), uemoa, False),
    "Anderson-Hsiao IV": (AndersonHsiaoModel(exog=exog_ah), uemoa, False),
    "Panel FE": (PanelFEModel(exog=exog_panel), uemoa, True),
    "Random Forest": (RandomForestModel(features=features), etendu, True),
}

projections = {}
for nom, (modele, donnees, par_annee) in modeles.items():
    try:
        ajuste = modele.fit(donnees)
    except Exception as exc:
        print(f"ECHEC {nom} : {exc}")
        continue
    if par_annee:
        valeurs, precedent = [], observe_2024
        for annee in ANNEES_PROJETEES:
            futur = construire_futur([annee], precedent)
            prevu = float(np.asarray(ajuste.predict(futur), dtype=float)[0])
            valeurs.append(round(prevu, 2))
            precedent = prevu
    else:
        futur = construire_futur(ANNEES_PROJETEES, observe_2024)
        valeurs = [round(float(v), 2)
                   for v in np.asarray(ajuste.predict(futur), dtype=float)]
    projections[nom] = valeurs
    print(f"OK    {nom:20s} " + "  ".join(f"{a}: {v:6.2f}" for a, v in
                                          zip(ANNEES_PROJETEES, valeurs)))

table_projection = pd.DataFrame(projections, index=ANNEES_PROJETEES).T
table_projection.to_csv(FIG_MEM / "projection_benin_2025_2026.csv")
print()
print(table_projection.to_string())
"""),
    md("""
**Remarque sur Anderson-Hsiao.** Sa prévision reconstitue le niveau à partir du
dernier niveau observé et de la variation des exogènes. Le scénario les maintenant
constantes, il reconduit la même valeur sur les deux années. Ce n'est pas une
défaillance : c'est la conséquence directe de l'hypothèse de scénario.
"""),
    md("## 3. Figure"),
    code("""
historique = uemoa[uemoa.iso3 == PAYS].sort_values("annee")

fig, ax = plt.subplots(figsize=(12, 6.5))
ax.plot(historique["annee"], historique["credit_prive_pib"], "k-", linewidth=2.5,
        label="Observe", zorder=10)
for nom, valeurs in projections.items():
    couleur = "#c44e52" if nom == "Marche aleatoire" else None
    epaisseur = 2.5 if nom == "Marche aleatoire" else 1.5
    ax.plot([derniere_annee, *ANNEES_PROJETEES], [observe_2024, *valeurs],
            "o--", linewidth=epaisseur, markersize=5, color=couleur, label=nom)

ax.axvline(derniere_annee, color="grey", linestyle=":", linewidth=1)
ax.set_xlabel("Annee")
ax.set_ylabel("Credit au secteur prive (% du PIB)")
ax.set_title(f"Benin, projections indicatives {ANNEES_PROJETEES[0]}-{ANNEES_PROJETEES[-1]}, "
             "scenario tendanciel")
ax.legend(fontsize=9, ncol=2)
ax.grid(alpha=0.3)
fig.savefig(FIG_MEM / "projection_benin_2025_2026.png", dpi=300)
plt.show()

etendue = table_projection[ANNEES_PROJETEES[-1]]
print(f"Ecart entre modeles a l'horizon {ANNEES_PROJETEES[-1]} : "
      f"{etendue.min():.2f} a {etendue.max():.2f} % du PIB")
print("Cet ecart est a lire comme une mesure d'incertitude, pas comme un eventail")
print("de scenarios concurrents : les tests du carnet 05 ne permettent pas de")
print("preferer un modele a la reconduction de la derniere valeur observee.")
"""),
]


if __name__ == "__main__":
    print("Generation des notebooks de la phase 3 :")
    ecrire("01_exploration.ipynb", NB01)
    ecrire("02_tests_statistiques.ipynb", NB02)
    ecrire("03_modeles_econometriques.ipynb", NB03)
    ecrire("04_ml_models.ipynb", NB04)
    ecrire("05_comparaison_finale.ipynb", NB05)
    ecrire("06_dashboard.ipynb", NB06)
    ecrire("07_simulation_monte_carlo.ipynb", NB07)
    ecrire("08_projection_benin.ipynb", NB08)
    print("Termine.")
