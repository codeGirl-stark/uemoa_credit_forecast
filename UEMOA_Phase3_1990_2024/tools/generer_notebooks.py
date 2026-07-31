#!/usr/bin/env python3
"""Genere les notebooks de la phase 3.

Les notebooks n'appellent que src/ : toute la logique d'estimation et
d'evaluation vit dans le module partage, pas dans les cellules.
"""

import json
from pathlib import Path

NB_DIR = Path("/home/jazzmeen/Documents/Recherche master/Travaux/UEMOA_Phase3_1990_2024/notebooks")


def md(texte):
    return {"cell_type": "markdown", "metadata": {}, "source": texte.strip().split("\n")}


def code(texte):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": texte.strip().split("\n"),
    }


def ecrire(nom, cellules):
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
comparaison["ecart"] = (comparaison["moyenne_2000_2024"] - comparaison["moyenne_1990_1999"]).round(2)
print(comparaison.to_string())
print(f"\\nObservations gagnees : {int(avant['count'].sum())} (+{100*avant['count'].sum()/apres['count'].sum():.0f}%)")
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
2. **Dépendance transversale** (CD de Pesaran), sur 21 pays, un rejet invalide les
   erreurs-types de panel usuelles
3. **Racine unitaire en panel** (Im-Pesaran-Shin)
4. **Rupture structurelle** (Chow sur 1994)
"""),
    code(PREAMBULE + """
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
import statsmodels.api as sm

from src.data import load_panel

uemoa = load_panel("uemoa")
etendu = load_panel("etendu")
print(f"UEMOA {len(uemoa)} obs | etendu {len(etendu)} obs")
"""),
    md("## 1. Tests de racine unitaire par pays (ADF et KPSS)"),
    code("""
def tests_racine_unitaire(df, variable="credit_prive_pib"):
    lignes = []
    for iso3, groupe in df.groupby("iso3"):
        serie = groupe.sort_values("annee")[variable].dropna()
        if len(serie) < 12:
            continue
        try:
            adf_niveau = adfuller(serie, autolag="AIC")
            adf_diff = adfuller(serie.diff().dropna(), autolag="AIC")
            kpss_niveau = kpss(serie, regression="c", nlags="auto")
        except Exception:
            continue
        lignes.append({
            "iso3": iso3,
            "ADF_niveau_p": round(adf_niveau[1], 4),
            "ADF_diff_p": round(adf_diff[1], 4),
            "KPSS_niveau_p": round(kpss_niveau[1], 4),
            "ordre": "I(1)" if (adf_niveau[1] > 0.05 and adf_diff[1] < 0.05) else
                     "I(0)" if adf_niveau[1] < 0.05 else "indetermine",
        })
    return pd.DataFrame(lignes)

for nom, panel in [("UEMOA", uemoa), ("Etendu", etendu)]:
    res = tests_racine_unitaire(panel)
    n_i1 = (res["ordre"] == "I(1)").sum()
    print(f"=== {nom} : credit_prive_pib ===")
    print(res.to_string(index=False))
    print(f"-> I(1) dans {n_i1}/{len(res)} pays\\n")
"""),
    md("""
## 2. Test CD de Pesaran, dépendance transversale

Hypothèse nulle : absence de corrélation entre les résidus des différents pays.
Un rejet signifie que les pays subissent des chocs communs, ce qui est attendu
dans une union monétaire, et impose des erreurs-types groupées.
"""),
    code("""
def pesaran_cd(df, variable="credit_prive_pib"):
    \"\"\"Test CD de Pesaran (2004) de dependance transversale.\"\"\"
    large = df.pivot(index="annee", columns="iso3", values=variable)
    large = large.dropna(axis=1, how="all")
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

print("=== Test CD de Pesaran ===")
for nom, panel in [("UEMOA", uemoa), ("Etendu", etendu)]:
    res = pesaran_cd(panel)
    verdict = "DEPENDANCE transversale" if res["p_value"] < 0.05 else "independance"
    print(f"{nom:8s} CD={res['CD']:8.3f}  p={res['p_value']:.4f}  "
          f"({res['n_paires']} paires)  -> {verdict}")
"""),
    md("""
## 3. Test de racine unitaire en panel, Im-Pesaran-Shin

Hypothèse nulle : toutes les séries du panel ont une racine unitaire.
Le test agrège les statistiques ADF individuelles.
"""),
    code("""
def im_pesaran_shin(df, variable="credit_prive_pib", regression="c"):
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
    if stats_adf.size == 0:
        return {"t_bar": np.nan, "W_tbar": np.nan, "p_value": np.nan, "N": 0}
    # Valeurs de reference de Im, Pesaran et Shin (2003), modele a constante.
    moyenne_theorique, ecart_theorique = -1.53, 0.81
    N = len(stats_adf)
    w = np.sqrt(N) * (stats_adf.mean() - moyenne_theorique) / ecart_theorique
    return {"t_bar": float(stats_adf.mean()), "W_tbar": float(w),
            "p_value": float(stats.norm.cdf(w)), "N": N}

print("=== Test IPS de racine unitaire en panel ===")
for nom, panel in [("UEMOA", uemoa), ("Etendu", etendu)]:
    for variable in ["credit_prive_pib", "pib_croissance", "inflation_ipc",
                     "masse_monetaire_m2_pib"]:
        if variable not in panel.columns:
            continue
        r = im_pesaran_shin(panel, variable)
        conclusion = "stationnaire" if r["p_value"] < 0.05 else "racine unitaire"
        print(f"{nom:8s} {variable:24s} W={r['W_tbar']:7.3f} "
              f"p={r['p_value']:.4f} -> {conclusion}")
    print()
"""),
    md("""
## 4. Test de Chow, rupture structurelle en 1994

La dévaluation du franc CFA de janvier 1994 est le seul choc exogène majeur de la
période. Sur 2000-2024, il était hors échantillon ; l'extension le rend exploitable.
"""),
    code("""
def chow_1994(df, variable="credit_prive_pib"):
    resultats = []
    for iso3, groupe in df.groupby("iso3"):
        g = groupe.sort_values("annee").dropna(subset=[variable])
        if len(g) < 20:
            continue
        y = g[variable].to_numpy()
        t = sm.add_constant(g["annee"].to_numpy() - 1990.0)
        avant = (g["annee"] < 1994).to_numpy()
        if avant.sum() < 4 or (~avant).sum() < 4:
            continue
        sce_total = sm.OLS(y, t).fit().ssr
        sce_1 = sm.OLS(y[avant], t[avant]).fit().ssr
        sce_2 = sm.OLS(y[~avant], t[~avant]).fit().ssr
        k, n = 2, len(y)
        denom = (sce_1 + sce_2) / (n - 2 * k)
        if denom <= 0:
            continue
        f = ((sce_total - (sce_1 + sce_2)) / k) / denom
        p = stats.f.sf(f, k, n - 2 * k)
        resultats.append({"iso3": iso3, "F": round(f, 3), "p_value": round(p, 4),
                          "rupture": bool(p < 0.05)})
    return pd.DataFrame(resultats)

print("=== Test de Chow sur 1994, zone franc ===")
zone_franc = etendu[etendu["zone_franc"] == 1]
chow_zf = chow_1994(zone_franc)
print(chow_zf.to_string(index=False))
print(f"-> Rupture detectee dans {chow_zf['rupture'].sum()}/{len(chow_zf)} pays de la zone franc")

print("\\n=== Test de Chow sur 1994, pays a change flottant (temoin) ===")
flottants = etendu[etendu["zone_franc"] == 0]
chow_fl = chow_1994(flottants)
print(chow_fl.to_string(index=False))
print(f"-> Rupture detectee dans {chow_fl['rupture'].sum()}/{len(chow_fl)} pays flottants")
"""),
    md("""
Le groupe des pays à change flottant sert de témoin : la dévaluation ne les concerne
pas. Si des ruptures y apparaissent en proportion comparable, elles relèvent de causes
communes plutôt que de la dévaluation elle-même.
"""),
    md("## 5. Synthèse des tests"),
    code("""
synthese = {
    "Periode": "1990-2024",
    "Obs UEMOA": len(uemoa),
    "Obs etendu": len(etendu),
    "CD Pesaran UEMOA p": round(pesaran_cd(uemoa)["p_value"], 5),
    "CD Pesaran etendu p": round(pesaran_cd(etendu)["p_value"], 5),
    "Chow 1994 zone franc": f"{chow_zf['rupture'].sum()}/{len(chow_zf)}",
    "Chow 1994 flottants": f"{chow_fl['rupture'].sum()}/{len(chow_fl)}",
}
pd.Series(synthese).to_csv(FIG_MEM / "synthese_tests_statistiques.csv")
for cle, valeur in synthese.items():
    print(f"{cle:24s} : {valeur}")
"""),
]


# 03 - Modeles econometriques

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
from src.validation import evaluer_en_origine_glissante, toutes_metriques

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
serie_app = uemoa[uemoa.annee < 2010].sort_values(["iso3", "annee"])["credit_prive_pib"].dropna()

lignes = []
for nom, groupe in previsions_econo.groupby("modele"):
    g = groupe.dropna(subset=["reel", "prevu"])
    if len(g) < 5:
        continue
    m = toutes_metriques(g["reel"], g["prevu"], serie_app)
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

from src.data import UEMOA, add_lags, load_panel
from src.models import ElasticNetModel, RandomForestModel, XGBoostModel, LightGBMModel
from src.validation import evaluer_en_origine_glissante

etendu = add_lags(load_panel("etendu"), ["credit_prive_pib"], lags=(1,))
etendu["regime_code"] = etendu["regime_change"].map({"UEMOA": 0, "CEMAC": 1, "flottant": 2})

FEATURES = [
    "credit_prive_pib_L1", "pib_croissance", "inflation_ipc",
    "masse_monetaire_m2_pib", "ouverture_commerciale", "ide_pib",
    "urbanisation", "fbcf_pib", "conso_menages_pib", "regime_code", "annee",
]
FEATURES = [f for f in FEATURES if f in etendu.columns]

exploitable = etendu.dropna(subset=FEATURES + ["credit_prive_pib"])
print(f"{len(FEATURES)} variables explicatives")
print(f"{len(etendu)} observations, dont {len(exploitable)} completes")
print(f"Phase 2 : 152 observations d'entrainement -> phase 3 : "
      f"{len(exploitable[exploitable.annee <= 2009])}")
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
    md("## 3. Décomposition SHAP par régime de change"),
    code("""
for regime in ["UEMOA", "CEMAC", "flottant"]:
    sous = entrainement[entrainement.regime_change == regime]
    if len(sous) < 30:
        print(f"  {regime} : {len(sous)} obs, insuffisant")
        continue
    valeurs = explainer.shap_values(sous[FEATURES])
    shap.summary_plot(valeurs, sous[FEATURES], plot_type="bar",
                      show=False, max_display=len(FEATURES))
    plt.title(f"Importance SHAP, Random Forest, {regime} (n={len(sous)})")
    plt.tight_layout()
    plt.savefig(FIG / f"shap_rf_{regime.lower()}.png", dpi=300)
    plt.close()
    print(f"  SHAP {regime} : {len(sous)} observations")
"""),
    code("""
# Tableau comparatif des importances par regime.
comparaison = {}
for regime in ["UEMOA", "CEMAC", "flottant"]:
    sous = entrainement[entrainement.regime_change == regime]
    if len(sous) < 30:
        continue
    v = explainer.shap_values(sous[FEATURES])
    imp = pd.Series(np.abs(v).mean(axis=0), index=FEATURES)
    comparaison[regime] = (100 * imp / imp.sum()).round(1)

tableau_regimes = pd.DataFrame(comparaison).sort_values(
    by=list(comparaison)[0], ascending=False
)
print("=== Importance SHAP par regime de change (% du total) ===")
print(tableau_regimes.to_string())
tableau_regimes.to_csv(FIG_MEM / "shap_par_regime.csv")
"""),
    md("## 4. Beeswarm, Random Forest"),
    code("""
shap.summary_plot(valeurs if False else explainer.shap_values(X), X,
                  show=False, max_display=len(FEATURES))
plt.title("SHAP beeswarm, Random Forest, panel etendu")
plt.tight_layout()
plt.savefig(FIG / "shap_rf_beeswarm.png", dpi=300)
plt.close()
print("Beeswarm enregistre.")
"""),
    md("""
## 5. Synthèse

Le point à vérifier est la hiérarchie des variables. En phase 2, sur 152 observations,
`credit_L1` écrasait tout : c'est le comportement attendu d'un arbre entraîné sur un
échantillon trop court, qui n'apprend que la persistance.

Si l'élargissement à ~500 observations d'entraînement fait remonter les variables
macroéconomiques, l'objectif est atteint. Si `credit_L1` domine toujours, la conclusion
est que la persistance est la structure dominante du crédit bancaire dans la zone, ce qui doit alors être énoncé comme résultat, et confronté à la performance de la
marche aléatoire au notebook 05.
"""),
]


# 05 - Comparaison finale

NB05 = [
    md("""
# Notebook 05, Comparaison finale des neuf modèles

Tous les modèles ont été évalués sur les mêmes quinze origines glissantes, via
la même interface. Ce notebook les compare et teste la **significativité** des
écarts, ce qui manquait à la phase 2.

Trois sorties destinées au chapitre 4 :

1. Le tableau comparatif avec intervalles de confiance bootstrap
2. Les tests de Diebold-Mariano contre la marche aléatoire
3. La figure de comparaison avec barres d'erreur
"""),
    code(PREAMBULE + """
from src.data import load_panel
from src.validation import bootstrap_blocs_ic, diebold_mariano, rmse, toutes_metriques

econo = pd.read_csv("../data/previsions_econometriques.csv")
ml = pd.read_csv("../data/previsions_ml.csv")

toutes = pd.concat([econo, ml[ml.panel == "UEMOA"]], ignore_index=True)
toutes = toutes.dropna(subset=["reel", "prevu"])

print(f"{toutes['modele'].nunique()} modeles, {len(toutes)} previsions exploitables")
print()
print(toutes.groupby("modele").size().sort_values(ascending=False).to_string())
"""),
    md("""
## 1. Deux tableaux, et non un seul

**Point méthodologique décisif.** ARIMA et ARDL sont estimés sur le Bénin seul :
ils produisent 15 prévisions. Les modèles de panel et de machine learning en
produisent 120, sur les 8 pays de l'UEMOA. Leurs RMSE **ne sont pas comparables** :
un RMSE calculé sur un seul pays et un RMSE calculé sur huit pays hétérogènes ne
mesurent pas la même chose.

Deux tableaux sont donc produits :

- **Tableau A, périmètre Bénin.** Tous les modèles restreints aux mêmes 15
  observations. C'est la seule comparaison strictement valide, et celle à citer
  dans le mémoire.
- **Tableau B, périmètre UEMOA.** Les modèles capables de couvrir les 8 pays.
  ARIMA et ARDL en sont absents par construction.
"""),
    code("""
uemoa = load_panel("uemoa")
serie_app = uemoa[uemoa.annee < 2010].sort_values(["iso3", "annee"])["credit_prive_pib"].dropna()
serie_app_ben = uemoa[(uemoa.annee < 2010) & (uemoa.iso3 == "BEN")].sort_values("annee")["credit_prive_pib"].dropna()


def construire_tableau(donnees, serie_reference, n_min=10, taille_bloc=8):
    lignes = []
    for nom, groupe in donnees.groupby("modele"):
        y, p = groupe["reel"].to_numpy(), groupe["prevu"].to_numpy()
        if len(y) < n_min:
            continue
        m = toutes_metriques(y, p, serie_reference)
        bloc = min(taille_bloc, max(2, len(y) // 3))
        bas, haut = bootstrap_blocs_ic(y, p, rmse, taille_bloc=bloc,
                                       n_boot=1000, seed=42)
        lignes.append({
            "Modele": nom,
            **{k: round(v, 3) for k, v in m.items()},
            "RMSE_IC_bas": round(bas, 3),
            "RMSE_IC_haut": round(haut, 3),
            "N": len(groupe),
        })
    return pd.DataFrame(lignes).sort_values("RMSE").reset_index(drop=True)


print("=" * 78)
print("TABLEAU A, perimetre BENIN (comparaison stricte, memes observations)")
print("=" * 78)
benin = toutes[toutes.iso3 == "BEN"]
tableau_benin = construire_tableau(benin, serie_app_ben, n_min=5, taille_bloc=4)
print(tableau_benin.to_string(index=False))
tableau_benin.to_csv(FIG_MEM / "tableau_comparatif_benin.csv", index=False)

print()
print("=" * 78)
print("TABLEAU B, perimetre UEMOA, 8 pays (ARIMA et ARDL exclus par construction)")
print("=" * 78)
panel_complet = toutes[toutes.groupby("modele")["iso3"].transform("nunique") > 1]
tableau_uemoa = construire_tableau(panel_complet, serie_app)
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
"""),
    code("""
# Le test porte sur les observations COMMUNES aux deux modeles compares :
# ARIMA et ARDL sont ainsi confrontes a la naive sur les memes 15 points.
reference = toutes[toutes.modele == "Marche aleatoire"].set_index(["iso3", "annee"])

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
    if np.isnan(stat):
        verdict = "indetermine"
    elif p < 0.05 and stat < 0:
        verdict = "bat la naive"
    elif p < 0.05 and stat > 0:
        verdict = "battu par la naive"
    else:
        verdict = "non distinguable"
    tests.append({"Modele": nom, "DM": round(stat, 3), "p_value": round(p, 4),
                  "Verdict": verdict, "N_communes": len(commun)})

dm = pd.DataFrame(tests).sort_values("DM").reset_index(drop=True)
print(dm.to_string(index=False))
dm.to_csv(FIG_MEM / "diebold_mariano_vs_naive.csv", index=False)

print()
print(f"Battent la naive     : {(dm.Verdict == 'bat la naive').sum()}")
print(f"Non distinguables    : {(dm.Verdict == 'non distinguable').sum()}")
print(f"Battus par la naive  : {(dm.Verdict == 'battu par la naive').sum()}")
"""),
    md("## 3. Comparaison des deux meilleurs modèles entre eux"),
    code("""
deux = tableau.nsmallest(2, "RMSE")["Modele"].tolist()
a = toutes[toutes.modele == deux[0]].set_index(["iso3", "annee"])
b = toutes[toutes.modele == deux[1]].set_index(["iso3", "annee"])
commun = a.index.intersection(b.index)

stat, p = diebold_mariano(
    (a.loc[commun, "reel"] - a.loc[commun, "prevu"]).to_numpy(),
    (b.loc[commun, "reel"] - b.loc[commun, "prevu"]).to_numpy(),
)
print(f"{deux[0]} contre {deux[1]}  ({len(commun)} observations communes)")
print(f"  DM = {stat:.3f}, p = {p:.4f}")
print("  ->", "ecart SIGNIFICATIF" if p < 0.05 else "ecart NON significatif")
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
ax.set_title("Comparaison des modeles, quinze origines, 2010-2024")
ax.grid(alpha=0.3, axis="x")
fig.savefig(FIG_MEM / "comparaison_9_modeles_ic.png", dpi=300)
plt.show()

print("En rouge : la marche aleatoire. Tout modele dont l'intervalle de confiance")
print("recouvre le sien n'est pas significativement meilleur.")
"""),
    md("## 5. Performance par régime de change"),
    code("""
ml_etendu = pd.read_csv("../data/previsions_ml.csv")
ml_etendu = ml_etendu[ml_etendu.panel == "Etendu"].dropna(subset=["reel", "prevu"])

from src.data import regime_de_change
ml_etendu["regime"] = ml_etendu["iso3"].map(regime_de_change)

lignes = []
for (modele, regime), g in ml_etendu.groupby(["modele", "regime"]):
    if len(g) < 20:
        continue
    lignes.append({"Modele": modele, "Regime": regime,
                   "RMSE": round(rmse(g["reel"], g["prevu"]), 3), "N": len(g)})

par_regime = pd.DataFrame(lignes).pivot(index="Modele", columns="Regime", values="RMSE")
print("=== RMSE par regime de change (modeles ML, panel etendu) ===")
print(par_regime.to_string())
par_regime.to_csv(FIG_MEM / "rmse_par_regime.csv")
"""),
    md("""
## 6. Synthèse

Trois questions à trancher pour le chapitre 4 :

1. **Combien de modèles battent significativement la marche aléatoire ?**
   C'est la seule question qui compte pour conclure sur l'utilité des modèles.
2. **Les deux meilleurs sont-ils distinguables ?** Si non, il faut le dire au
   lieu de désigner un vainqueur.
3. **La performance varie-t-elle par régime de change ?** C'est l'apport neuf
   du panel étendu.
"""),
]


# 06 - Dashboard

NB06 = [
    md("""
# Notebook 06, Tableau de bord et figures du mémoire

Produit les livrables destinés au chapitre 4 : figures 300 DPI, tableau LaTeX,
et le récapitulatif chiffré à citer dans le texte.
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
tableau = pd.read_csv(FIG_MEM / "tableau_comparatif_9_modeles.csv")
dm = pd.read_csv(FIG_MEM / "diebold_mariano_vs_naive.csv")
print(f"{tableau.Modele.nunique()} modeles compares")
"""),
    md("## 1. Tableau de bord des 21 pays"),
    code("""
pays_tries = (
    etendu.groupby(["regime_change", "pays"])["credit_prive_pib"]
    .mean().sort_values(ascending=False).index.tolist()
)
couleurs = {"UEMOA": "#4c72b0", "CEMAC": "#dd8452", "flottant": "#55a868"}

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
    ["RMSE (plus bas = mieux)", "MAPE en %", "MASE (< 1 = bat la naive)"]
):
    couleurs = ["#c44e52" if m == "Marche aleatoire" else "#4c72b0" for m in t["Modele"]]
    ax.barh(np.arange(len(t)), t[metrique], color=couleurs)
    ax.set_yticks(np.arange(len(t)))
    ax.set_yticklabels(t["Modele"], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(titre, fontsize=10)
    ax.grid(alpha=0.3, axis="x")
    if metrique == "MASE":
        ax.axvline(1.0, color="red", linestyle="--", linewidth=1)
        ax.set_xlabel("reference : naive en echantillon", fontsize=8)
fig.suptitle("Performances comparees, quinze origines glissantes, 2010-2024")
fig.tight_layout()
fig.savefig(FIG_MEM / "fig_performances_test.png", dpi=300)
fig.savefig(FIG / "all_models_test_metrics.png", dpi=300)
plt.show()
"""),
    md("## 4. Tableau LaTeX pour le mémoire"),
    code("""
fusion = tableau.merge(dm[["Modele", "p_value", "Verdict"]], on="Modele", how="left")
fusion = fusion[["Modele", "RMSE", "RMSE_IC_bas", "RMSE_IC_haut",
                 "MAE", "R2", "MAPE", "MASE", "p_value", "Verdict"]]

latex = fusion.to_latex(
    index=False,
    float_format="%.3f",
    caption="Comparaison des modeles en origine glissante, 2010-2024. "
            "La p-valeur est celle du test de Diebold-Mariano contre la marche aleatoire.",
    label="tab:comparaison_finale",
    escape=True,
)
(FIG_MEM / "tableau_comparatif.tex").write_text(latex, encoding="utf-8")
print(latex)
"""),
    md("## 5. Récapitulatif chiffré pour le chapitre 4"),
    code("""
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
    "n_battent_la_naive": int((dm.Verdict == "bat la naive").sum()),
    "n_non_distinguables": int((dm.Verdict == "non distinguable").sum()),
    "n_battus_par_la_naive": int((dm.Verdict == "battu par la naive").sum()),
}
pd.Series(recap).to_csv(FIG_MEM / "recap_chapitre4.csv")
for cle, valeur in recap.items():
    print(f"{cle:26s} : {valeur}")
"""),
]


# 07 - Monte-Carlo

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


if __name__ == "__main__":
    print("Generation des notebooks de la phase 3 :")
    ecrire("01_exploration.ipynb", NB01)
    ecrire("02_tests_statistiques.ipynb", NB02)
    ecrire("03_modeles_econometriques.ipynb", NB03)
    ecrire("04_ml_models.ipynb", NB04)
    ecrire("05_comparaison_finale.ipynb", NB05)
    ecrire("06_dashboard.ipynb", NB06)
    ecrire("07_simulation_monte_carlo.ipynb", NB07)
    print("Termine.")
