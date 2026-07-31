# Synthèse des résultats, Phase 3

**Date d'exécution :** 29 juillet 2026
**Périmètre :** 21 pays africains, 1990-2024
**Protocole :** validation à origine glissante, 15 origines (2010-2024), horizon 1 an

---

## 1. Le résultat principal

**Aucun des huit modèles ne bat significativement une simple marche aléatoire.**

| Verdict (test de Diebold-Mariano) | Nombre de modèles |
|---|---|
| Battent la marche aléatoire | **0** |
| Non distinguables d'elle | 5 |
| Significativement battus par elle | 3 |

Sur le périmètre Bénin, la marche aléatoire obtient le **meilleur RMSE de tous les modèles** (0,958).

Ce résultat est solide et doit être assumé. Il n'invalide pas le travail : il constitue sa conclusion. La prévision du crédit bancaire à un an dans la zone UEMOA est dominée par la persistance de la série, et aucune des huit spécifications testées, économétriques comme algorithmiques, n'apporte d'information prédictive supplémentaire mesurable.

C'est un résultat fréquent en prévision macroéconomique, documenté depuis Meese et Rogoff (1983) sur les taux de change. Sa valeur scientifique tient à ce qu'il est **testé**, alors que la phase 2 comparait des RMSE sans jamais vérifier qu'ils différaient significativement.

---

## 2. Tableau comparatif, périmètre Bénin

Comparaison stricte : tous les modèles évalués sur les **mêmes 15 observations**.

| Modèle | RMSE | IC 95 % | MAE | MAPE | p (DM vs naïve) | Verdict |
|---|---|---|---|---|---|---|
| **Marche aléatoire** | **0,958** | [0,63 ; 1,27] | 0,777 | 4,66 % |, | référence |
| Panel FE | 1,013 | [0,68 ; 1,20] | 0,870 | 5,16 % | 0,666 | non distinguable |
| Elastic Net | 1,032 | [0,71 ; 1,30] | 0,850 | 5,18 % | 0,002 | **battu** |
| Anderson-Hsiao IV | 1,053 | [0,54 ; 1,41] | 0,845 | 5,00 % | 0,762 | non distinguable |
| ARIMA | 1,089 | [0,80 ; 1,44] | 0,854 | 5,17 % | 0,156 | non distinguable |
| ARDL | 1,148 | [0,68 ; 1,43] | 0,952 | 5,69 % | 0,272 | non distinguable |
| Random Forest | 1,197 | [1,05 ; 1,44] | 0,978 | 5,95 % | 0,059 | non distinguable |
| XGBoost | 1,617 | [1,40 ; 1,96] | 1,325 | 8,02 % | 0,003 | **battu** |
| LightGBM | 2,165 | [1,82 ; 2,74] | 1,749 | 10,61 % | 0,001 | **battu** |

Les intervalles de confiance bootstrap se recouvrent largement : même entre les modèles les mieux classés, les écarts de RMSE ne sont pas interprétables.

## 3. Tableau comparatif, périmètre UEMOA, 8 pays

ARIMA et ARDL en sont absents : ils sont estimés sur le Bénin seul.

| Modèle | RMSE | IC 95 % | R² | MAPE |
|---|---|---|---|---|
| **Marche aléatoire** | **1,623** | [1,36 ; 1,93] | 0,944 | 7,09 % |
| Anderson-Hsiao IV | 1,655 | [1,40 ; 1,98] | 0,942 | 7,45 % |
| Panel FE | 1,682 | [1,28 ; 2,12] | 0,940 | 7,52 % |
| Random Forest | 1,836 | [1,56 ; 2,20] | 0,928 | 7,99 % |
| Elastic Net | 1,853 | [1,57 ; 2,19] | 0,927 | 8,06 % |
| LightGBM | 2,253 | [1,90 ; 2,70] | 0,892 | 10,26 % |
| XGBoost | 2,255 | [1,90 ; 2,68] | 0,892 | 9,30 % |

**Point méthodologique.** Les deux tableaux sont produits séparément parce qu'un RMSE calculé sur un pays et un RMSE calculé sur huit pays hétérogènes ne mesurent pas la même chose. La phase 2 les mélangeait.

---

## 4. Ce que l'extension a effectivement débloqué

| Dimension | Phase 2 | Phase 3 | Effet |
|---|---|---|---|
| Période | 2000-2024 | 1990-2024 | +10 ans |
| Panel UEMOA | 200 obs | **280 obs** | +40 % |
| Panel étendu |, | **735 obs** (21 pays) | nouveau |
| ARDL Bénin | T = 24 | **T = 32** | tests de rupture possibles |
| Entraînement ML | 152 obs | **296 obs** | +95 % |
| Modèles comparés | 4 | **9** | + naïve, ARIMA, AH, Elastic Net, LightGBM |
| Découpes de test | 1 | **15 origines** | choc COVID dilué |
| Tests de significativité | aucun | **Diebold-Mariano + bootstrap** | conclusions étayées |

---

## 5. Le biais de Nickell, mesuré, pas postulé

Le modèle Panel FE de la phase 2 incluait la variable dépendante retardée, ce qui biaise l'estimateur à effets fixes.

**Sur données réelles (UEMOA, T=35) :**

| Estimateur | ρ estimé |
|---|---|
| Effets fixes | 0,811 |
| Anderson-Hsiao IV | 0,869 |
| **Écart** | **+0,058** |

L'écart va dans la direction prédite : l'estimateur à effets fixes sous-estime la persistance.

**Sur données simulées (500 réplications, ρ vrai = 0,7, N = 8) :**

| T | Biais effets fixes | Biais Anderson-Hsiao | Écart-type AH |
|---|---|---|---|
| 10 | -0,123 | -0,018 | 0,878 |
| 15 | -0,078 | +0,034 | 0,475 |
| **25** *(ancienne période)* | **-0,043** | +0,020 | 0,325 |
| **35** *(nouvelle période)* | **-0,032** | +0,037 | 0,271 |
| 50 | -0,020 | +0,011 | 0,215 |

**Conclusion nuancée, et c'est la bonne.** Le biais de Nickell est confirmé et décroît bien en 1/T, comme la théorie le prévoit. Mais à T=35 avec N=8, l'estimateur d'Anderson-Hsiao **n'est pas préférable** : son biais moyen (+0,037) n'est pas plus petit que celui des effets fixes (-0,032), et son écart-type est **huit fois plus élevé** (0,271 contre 0,034).

Ce que cela signifie pour le mémoire : sur un panel de cette taille, l'estimateur à effets fixes reste le choix raisonnable. Le biais qu'il porte est faible et connu ; l'alternative échange ce biais contre une variance qui rend chaque estimation individuelle peu fiable. C'est un arbitrage biais-variance classique, ici tranché en faveur des effets fixes, et il est maintenant **documenté par simulation** au lieu d'être ignoré.

Résultat complémentaire : élargir le panel à 21 pays réduit l'écart-type de l'estimateur (0,034 > 0,020) **mais pas son biais** (-0,032 > -0,028). Seul l'allongement de T réduit le biais.

---

## 6. Rupture structurelle de 1994, validée par groupe témoin

Test de Chow sur la dévaluation du franc CFA de janvier 1994 :

| Groupe | Ruptures détectées |
|---|---|
| **Zone franc** (UEMOA + CEMAC) | **14 / 14 pays** |
| **Change flottant** (témoin) | **3 / 6 pays** |

Le contraste est net. Tous les pays de la zone franc, sans exception, présentent une rupture en 1994 ; seule la moitié des pays à change flottant en présente une. La dévaluation est donc bien un choc structurel propre à la zone franc, et non un phénomène global de la période.

C'est le groupe témoin qui rend cette conclusion possible, il n'existait pas avant la phase 3.

---

## 7. Dépendance transversale

Test CD de Pesaran :

| Panel | Statistique CD | p | Conclusion |
|---|---|---|---|
| UEMOA (28 paires) | 23,218 | < 0,0001 | dépendance forte |
| Étendu (210 paires) | 42,061 | < 0,0001 | dépendance forte |

Les pays subissent des chocs communs, ce qui est attendu dans une union monétaire mais doit être vérifié. Toutes les estimations de panel utilisent en conséquence des erreurs-types groupées par pays.

## 8. Ordre d'intégration

| Variable | Panel UEMOA (IPS) | Panel étendu (IPS) |
|---|---|---|
| credit_prive_pib | racine unitaire (p = 0,973) | racine unitaire (p = 0,099) |
| masse_monetaire_m2_pib | racine unitaire (p = 1,000) | racine unitaire (p = 1,000) |
| pib_croissance | stationnaire (p < 0,0001) | stationnaire (p < 0,0001) |
| inflation_ipc | stationnaire (p < 0,0001) | stationnaire (p < 0,0001) |

Tests individuels : `credit_prive_pib` est I(1) dans **7 pays UEMOA sur 8** (le Sénégal reste indéterminé). Le mélange I(1) / I(0) entre variable cible et régresseurs justifie le recours à l'ARDL.

---

## 9. Machine learning, ce que l'élargissement a montré

**Importance SHAP, Random Forest (panel étendu, 471 observations) :**

| Variable | Part |
|---|---|
| credit_prive_pib_L1 | **68,6 %** |
| masse_monetaire_m2_pib | 16,8 % |
| annee | 3,6 % |
| inflation_ipc | 3,6 % |
| regime_code | 3,0 % |
| les six autres | < 1 % chacune |

Le doublement de l'échantillon d'entraînement (152 > 296) **n'a pas modifié la hiérarchie** : la persistance reste dominante à près de 70 %. L'hypothèse initiale, « les arbres n'apprennent que la persistance parce que l'échantillon est trop court », est donc écartée. La persistance domine parce qu'elle est réellement la structure principale du phénomène.

Ce constat converge avec le résultat de la section 1 : si toute l'information est dans la valeur retardée, il est cohérent qu'une marche aléatoire soit difficile à battre.

**Stabilité entre régimes de change :**

| Variable | UEMOA | CEMAC | Flottant |
|---|---|---|---|
| credit_prive_pib_L1 | 69,4 % | 66,9 % | 68,7 % |
| masse_monetaire_m2_pib | 16,6 % | 17,7 % | 15,8 % |

La structure des déterminants est remarquablement stable d'un régime monétaire à l'autre. Le régime de change ne modifie pas la façon dont le crédit se forme, seulement son niveau.

**Mais la performance, elle, s'effondre sur les flottants :**

| Modèle | CEMAC | UEMOA | Flottant |
|---|---|---|---|
| Random Forest | 1,530 | 1,836 | **12,577** |
| Elastic Net | 1,679 | 1,853 | **3,163** |
| LightGBM | 1,702 | 2,253 | **12,807** |
| XGBoost | 1,623 | 2,255 | **12,934** |

Les RMSE sont sept fois plus élevés sur les pays à change flottant. Ces économies (Ghana, Nigéria, Sierra Leone, Guinée) connaissent des variations de crédit d'une amplitude sans commune mesure avec la zone franc. **La stabilité du change de la zone franc rend le crédit bancaire nettement plus prévisible**, c'est l'apport le plus net du panel comparatif, et il n'était pas accessible avant la phase 3.

---

## 10. Limites à énoncer dans le mémoire

1. **Indicateurs de gouvernance WGI.** L'endpoint `source=3` de l'API Banque mondiale était injoignable le 29 juillet 2026 (délai dépassé sur tous les points d'entrée testés, y compris en requête pays unique). Repli sur la collecte de la phase 2 : les WGI ne couvrent que les **8 pays UEMOA sur 2000-2024** (26 % du panel étendu). Les 13 pays comparateurs n'ont pas d'indicateurs de gouvernance. Ils sont donc exclus des spécifications retenues. La collecte est relançable : supprimer `data/raw/phase3/wgi_panel_africain.csv`.

2. **Absence de variable de taux sur le panel étendu.** Le taux débiteur bancaire n'est disponible qu'à 36 % sur les 21 pays. Le taux directeur de zone couvre les 14 pays de la zone franc (BCEAO et BEAC) mais n'a pas d'équivalent pour les flottants. Le canal monétaire est capté sur le panel étendu par l'inflation et par la variable de régime.

3. **Séries de taux directeurs curées manuellement.** Les valeurs BCEAO antérieures à 2000 et l'intégralité de la série BEAC proviennent des rapports annuels des banques centrales, saisies à la main faute d'API. **À recouper avec les rapports officiels avant publication**, et à citer en annexe. Les valeurs BCEAO 2000-2024 sont reprises à l'identique de la phase 2.

4. **Substitution du GMM en système.** L'estimateur prévu reposait sur `pydynpd` 0.2.2, dernière version publiée, incompatible avec NumPy 2.x en deux endroits (`np.in1d` supprimé ; conversion `float()` d'un tableau non scalaire dans le test de Hansen). Aucun correctif n'existe et rétrograder NumPy casserait Pandas 3.0. Remplacé par l'estimateur d'**Anderson-Hsiao** (1981), validé sur processus simulé (ρ restitué 0,596 pour un vrai ρ de 0,600).

5. **Prévision d'Anderson-Hsiao.** La reconstitution du niveau approche la différence retardée par zéro, faute d'observabilité à l'horizon de prévision. Hypothèse à expliciter.

6. **Variables imputées.** `recettes_fiscales_pib`, `fbcf_pib`, `conso_menages_pib`, `ouverture_commerciale` et `inflation_ipc` font l'objet d'une interpolation linéaire intra-pays sans extrapolation aux bornes. Chaque valeur imputée est signalée par une colonne `<nom>_impute`, ce qui permet de refaire l'analyse sans elles. **La variable cible n'est jamais imputée.**

---

## 11. Ce que le chapitre 4 doit dire

Trois messages, dans cet ordre :

1. **La comparaison est désormais testée, et elle conclut à l'absence d'écart.** Aucun modèle ne bat la marche aléatoire. Cinq lui sont indistinguables, trois lui sont inférieurs. C'est la conclusion du mémoire, et elle est robuste : quinze origines de prévision, intervalles de confiance bootstrap, test de Diebold-Mariano.

2. **La raison est identifiée.** L'analyse SHAP montre que près de 70 % de l'information prédictive tient dans la valeur retardée, et cette proportion ne bouge pas quand on double l'échantillon d'entraînement. La persistance n'est pas un artefact de petit échantillon : c'est la structure du phénomène.

3. **L'apport neuf est ailleurs.** Il est dans la comparaison entre régimes de change : la stabilité monétaire de la zone franc rend le crédit bancaire environ sept fois plus prévisible que dans les économies à change flottant, à structure de déterminants identique. C'est un résultat de politique monétaire, et il n'était pas atteignable sur le périmètre de la phase 2.

**Ce qu'il ne faut pas faire :** présenter le classement par RMSE comme une hiérarchie de performance. Les intervalles de confiance se recouvrent, les tests ne rejettent pas l'égalité. Désigner un « meilleur modèle » sur cette base serait précisément l'erreur que la phase 3 avait pour objet de corriger.
