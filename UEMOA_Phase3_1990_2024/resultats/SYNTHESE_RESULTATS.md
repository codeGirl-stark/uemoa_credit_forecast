# Synthèse des résultats, Phase 3

**Date d'exécution :** 19 août 2026 (révision après audit)
**Périmètre :** 21 pays africains, 1990-2024
**Protocole :** validation à origine glissante, 15 origines (2010-2024), horizon 1 an

> **Cette version corrige la précédente.** Un audit conduit le 19 août 2026 a
> établi trois défauts dans les résultats du 29 juillet : une conclusion sur le
> régime de change entièrement portée par un pays mal classé, des p-valeurs
> calculées sur un périmètre différent de celui des métriques auxquelles elles
> étaient accolées, et une prévision conditionnelle présentée comme une
> prévision. Les corrections sont détaillées en section 12. Le résultat central
> est inchangé et sort renforcé.

---

## 1. Le résultat principal

**Aucun des huit modèles ne bat significativement une simple marche aléatoire.**

| Verdict (test de Diebold-Mariano) | Périmètre Bénin | Périmètre UEMOA |
|---|---|---|
| Battent la marche aléatoire | **0** | **0** |
| Non distinguables d'elle | 5 | 3 |
| Significativement battus par elle | 3 | 3 |

Sur le périmètre Bénin, la marche aléatoire obtient le **meilleur RMSE de tous les modèles** (0,958).

Ce résultat est solide et doit être assumé. Il n'invalide pas le travail : il constitue sa conclusion. La prévision du crédit bancaire à un an dans la zone UEMOA est dominée par la persistance de la série, et aucune des huit spécifications testées, économétriques comme algorithmiques, n'apporte d'information prédictive supplémentaire mesurable.

C'est un résultat fréquent en prévision macroéconomique, documenté depuis Meese et Rogoff (1983) sur les taux de change. Sa valeur scientifique tient à ce qu'il est **testé**, alors que la phase 2 comparait des RMSE sans jamais vérifier qu'ils différaient significativement.

Il résiste par ailleurs à quatre variantes de protocole : périmètre Bénin, panel empilé, test agrégé par année, et protocole strictement ex ante (sections 2, 3 et 10).

---

## 2. Tableau comparatif, périmètre Bénin

Comparaison stricte : tous les modèles évalués sur les **mêmes 15 observations**,
et testés sur ces mêmes 15 observations.

| Modèle | RMSE | IC 95 % | MAE | MAPE | p (DM vs naïve) | Verdict |
|---|---|---|---|---|---|---|
| **Marche aléatoire** | **0,958** | [0,63 ; 1,27] | 0,777 | 4,66 % | référence | référence |
| Panel FE | 1,013 | [0,68 ; 1,20] | 0,870 | 5,16 % | 0,571 | non distinguable |
| Elastic Net | 1,032 | [0,71 ; 1,30] | 0,850 | 5,18 % | 0,537 | non distinguable |
| Anderson-Hsiao IV | 1,053 | [0,54 ; 1,41] | 0,845 | 5,00 % | 0,391 | non distinguable |
| ARIMA | 1,089 | [0,80 ; 1,44] | 0,854 | 5,17 % | 0,156 | non distinguable |
| Random Forest | 1,197 | [1,05 ; 1,44] | 0,978 | 5,95 % | 0,180 | non distinguable |
| ARDL | 1,563 | [0,99 ; 2,00] | 1,304 | 7,73 % | 0,009 | **battu** |
| XGBoost | 1,617 | [1,40 ; 1,96] | 1,325 | 8,02 % | 0,022 | **battu** |
| LightGBM | 2,165 | [1,82 ; 2,74] | 1,749 | 10,61 % | 0,011 | **battu** |

Les intervalles de confiance bootstrap se recouvrent largement : même entre les modèles les mieux classés, les écarts de RMSE ne sont pas interprétables.

## 3. Tableau comparatif, périmètre UEMOA, 8 pays

ARIMA et ARDL en sont absents : ils sont estimés sur le Bénin seul.

La p-valeur retenue est celle du test **agrégé par année**, qui neutralise la
dépendance transversale. Le test empilé, qui traite les 120 couples pays-année
comme indépendants, figure à côté pour montrer l'écart.

| Modèle | RMSE | IC 95 % | R² | MAPE | p (agrégé) | p (empilé) | Verdict |
|---|---|---|---|---|---|---|---|
| **Marche aléatoire** | **1,623** | [1,32 ; 1,95] | 0,944 | 7,09 % | référence | référence | référence |
| Anderson-Hsiao IV | 1,655 | [1,39 ; 1,95] | 0,942 | 7,45 % | 0,822 | 0,762 | non distinguable |
| Panel FE | 1,682 | [1,25 ; 2,13] | 0,940 | 7,52 % | 0,665 | 0,666 | non distinguable |
| Random Forest | 1,836 | [1,46 ; 2,21] | 0,928 | 7,99 % | 0,055 | 0,059 | non distinguable |
| Elastic Net | 1,853 | [1,48 ; 2,23] | 0,927 | 8,06 % | 0,006 | 0,002 | **battu** |
| LightGBM | 2,253 | [1,83 ; 2,71] | 0,892 | 10,26 % | 0,006 | 0,001 | **battu** |
| XGBoost | 2,255 | [1,78 ; 2,73] | 0,892 | 9,30 % | **0,038** | 0,003 | **battu** |

**Point méthodologique.** Les deux tableaux sont produits séparément, **et les tests avec eux**, parce qu'un RMSE calculé sur un pays et un RMSE calculé sur huit pays hétérogènes ne mesurent pas la même chose. La phase 2 mélangeait les métriques ; la première version de la phase 3 séparait les métriques mais pas les tests.

Sur XGBoost, la p-valeur passe de 0,003 à 0,038 quand on cesse de traiter huit pays d'une même union monétaire comme huit observations indépendantes. Le verdict tient, la marge est bien plus mince qu'annoncé.

---

## 4. Ce que l'extension a effectivement débloqué

| Dimension | Phase 2 | Phase 3 | Effet |
|---|---|---|---|
| Période | 2000-2024 | 1990-2024 | +10 ans |
| Panel UEMOA | 200 obs | **280 obs** | +40 % |
| Panel étendu | absent | **735 obs** (21 pays) | nouveau |
| ARDL Bénin | T = 24 | **T = 32** | tests de rupture possibles |
| Entraînement ML | 152 obs | **296 obs** | +95 % |
| Modèles comparés | 4 | **9** | + naïve, ARIMA, AH, Elastic Net, LightGBM |
| Découpes de test | 1 | **15 origines** | choc COVID dilué |
| Tests de significativité | aucun | **Diebold-Mariano + bootstrap** | conclusions étayées |

---

## 5. Le biais de Nickell, mesuré, pas postulé

Le modèle Panel FE de la phase 2 incluait la variable dépendante retardée, ce qui biaise l'estimateur à effets fixes.

**Sur données réelles (UEMOA, T=35) :**

| Estimateur | ρ estimé | écart-type |
|---|---|---|
| Effets fixes | 0,811 | 0,037 |
| Anderson-Hsiao IV | 0,869 | 0,995 |
| **Écart** | **+0,058** | |

L'écart va dans la direction prédite par la théorie. **Il faut cependant dire que le coefficient d'Anderson-Hsiao n'est pas significatif** : son intervalle de confiance à 95 % s'étend de -1,08 à 2,82, et il n'est distinguable ni de zéro ni de la valeur des effets fixes. C'est la simulation, et non cet écart, qui établit le résultat.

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

Résultat complémentaire : élargir le panel à 21 pays réduit l'écart-type de l'estimateur (0,034 contre 0,020) **mais pas son biais** (-0,032 contre -0,028). Seul l'allongement de T réduit le biais.

---

## 6. Rupture structurelle de 1994, validée par groupe témoin

Test de Chow sur la dévaluation du franc CFA de janvier 1994 :

| Groupe | Ruptures détectées |
|---|---|
| **Zone franc** (UEMOA + CEMAC) | **14 / 14 pays** |
| **Hors zone franc** (témoin) | **3 / 6 pays** |

Le contraste est net. Tous les pays de la zone franc, sans exception, présentent une rupture en 1994 ; seule la moitié des pays hors zone franc en présente une. La dévaluation est donc bien un choc structurel propre à la zone franc, et non un phénomène global de la période.

C'est le groupe témoin qui rend cette conclusion possible, il n'existait pas avant la phase 3.

**Deux réserves à porter au mémoire.** L'échantillon débutant en 1990, la sous-période antérieure à la rupture ne compte que **quatre observations** pour deux paramètres : le test est calculable mais peu puissant. Et le Libéria est écarté faute d'observations avant 1994, ce qui ramène le groupe témoin à six pays sur sept.

---

## 7. Dépendance transversale

Test CD de Pesaran, sur les **résidus de régressions ADF individuelles** :

| Panel | Statistique CD | p | ρ moyen | Conclusion |
|---|---|---|---|---|
| UEMOA (28 paires) | 6,425 | < 0,0001 | +0,211 | dépendance |
| Étendu (210 paires) | 10,360 | < 0,0001 | +0,129 | dépendance |

Les pays subissent des chocs communs, ce qui est attendu dans une union monétaire mais doit être vérifié. Toutes les estimations de panel utilisent en conséquence des erreurs-types groupées par pays, et le test de Diebold-Mariano du périmètre UEMOA est agrégé par année.

**Correction par rapport à la version précédente.** Le test était appliqué aux niveaux bruts d'une série I(1), où deux marches aléatoires indépendantes apparaissent fortement corrélées : la statistique valait alors 23,2 et 42,1. Appliqué aux résidus, comme le prescrit Pesaran (2004), il vaut 6,4 et 10,4. La dépendance est réelle, elle n'est pas de l'ampleur annoncée.

## 8. Ordre d'intégration

Les moments de la statistique d'Im, Pesaran et Shin sont **simulés** pour la
longueur de série effectivement observée et pour la règle de sélection de retard
employée, au lieu d'être lus dans une table valant pour un cas particulier.

| Variable | Panel UEMOA (IPS) | Panel étendu (IPS) |
|---|---|---|
| credit_prive_pib | racine unitaire (p = 0,964) | racine unitaire (p = 0,152) |
| masse_monetaire_m2_pib | racine unitaire (p = 1,000) | racine unitaire (p = 0,997) |
| pib_croissance | stationnaire (p < 0,0001) | stationnaire (p < 0,0001) |
| inflation_ipc | stationnaire (p < 0,0001) | stationnaire (p < 0,0001) |

Tests individuels : `credit_prive_pib` est I(1) dans **7 pays UEMOA sur 8**, la Côte d'Ivoire ressortant I(0) à la limite du seuil (p = 0,049). Le mélange I(1) / I(0) entre variable cible et régresseurs justifie le recours à l'ARDL.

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

Le doublement de l'échantillon d'entraînement (152 à 296) **n'a pas modifié la hiérarchie** : la persistance reste dominante à près de 70 %. L'hypothèse initiale, « les arbres n'apprennent que la persistance parce que l'échantillon est trop court », est donc écartée. La persistance domine parce qu'elle est réellement la structure principale du phénomène.

Ce constat converge avec le résultat de la section 1 : si toute l'information est dans la valeur retardée, il est cohérent qu'une marche aléatoire soit difficile à battre.

**Les déterminants ne sont pas stables entre régimes de change.**

Un modèle est estimé séparément sur chaque régime, ce qui est la seule façon de
tester la stabilité : appliquer un modèle unique à trois sous-échantillons produit
mécaniquement des importances voisines, puisque ce sont les mêmes arbres qui les
calculent.

| Variable | UEMOA | CEMAC | Flottant |
|---|---|---|---|
| credit_prive_pib_L1 | 66,8 % | 60,9 % | **52,3 %** |
| masse_monetaire_m2_pib | 17,6 % | 12,8 % | **8,8 %** |
| urbanisation | 1,3 % | 8,2 % | **18,1 %** |
| ouverture_commerciale | 3,0 % | 1,8 % | **12,2 %** |

L'amplitude atteint 16,8 points sur l'urbanisation et 14,5 points sur la persistance. La part de la valeur retardée décroît nettement quand on passe de l'UEMOA aux économies à change flottant, où l'urbanisation et l'ouverture commerciale prennent le relais.

Pour mémoire, le modèle global appliqué aux mêmes sous-échantillons donnait 69,4 / 66,9 / 68,7 % pour la persistance, c'est-à-dire une stabilité apparente qui n'était qu'un artefact de la méthode.

---

## 10. Prévision conditionnelle et prévision ex ante

Les modèles reçoivent par défaut les variables explicatives **datées de l'année prédite**. C'est une prévision conditionnelle : elle suppose connues des grandeurs qui ne le sont pas encore, et avantage tous les modèles face à la marche aléatoire, qui ne dispose que du passé.

| Modèle | RMSE conditionnelle | RMSE ex ante | p conditionnelle | p ex ante |
|---|---|---|---|---|
| ARIMA | 1,089 | 1,089 | 0,156 | 0,156 |
| ARDL | 1,563 | **1,148** | 0,009 | 0,272 |
| Anderson-Hsiao IV | 1,655 | 2,094 | 0,762 | 0,000 |
| Panel FE | 1,682 | 1,767 | 0,666 | **0,015** |
| Random Forest | 1,836 | 1,920 | 0,059 | **0,014** |
| Elastic Net | 1,853 | **1,734** | 0,002 | 0,138 |
| LightGBM | 2,253 | 2,300 | 0,001 | 0,000 |
| XGBoost | 2,255 | **2,105** | 0,003 | 0,002 |

**Deux enseignements, et un seul était attendu.**

Le premier est que **aucun modèle ne bat la marche aléatoire en protocole ex ante non plus**. La conclusion centrale ne dépend donc pas de la convention retenue. C'était le point à établir.

Le second ne l'était pas : connaître les exogènes de l'année prédite **dégrade** la prévision d'un modèle sur deux. Leurs coefficients sont estimés avec trop d'imprécision pour que l'information supplémentaire soit exploitable. C'est une confirmation de plus que le signal prédictif réside dans la valeur retardée du crédit et non dans l'environnement macroéconomique courant.

---

## 11. Régime de change, ce que les données disent réellement

**Cette section remplace intégralement la précédente, dont la conclusion était fausse.**

La version du 29 juillet annonçait un crédit « environ sept fois plus prévisible » en zone franc qu'en régime de change flottant. Ce résultat provenait entièrement du Cap-Vert.

**Trois corrections.**

*Le classement.* L'escudo cap-verdien est ancré à parité fixe sur l'euro dans le cadre d'un accord de coopération de change avec le Portugal. Le Cap-Vert n'est pas un pays à change flottant et ne peut pas servir à mesurer l'effet d'un régime flottant. Il constitue désormais son propre groupe.

*L'indicateur.* Le ratio de crédit va de 3 % du PIB en Sierra Leone à 57 % au Cap-Vert. Un RMSE agrégé sur des pays d'échelles aussi différentes n'est pas interprétable. Le MAPE figure désormais à côté.

*Le domaine de validité.* Le crédit cap-verdien atteint 51 à 68 % du PIB sur la période de test, alors qu'aucune observation d'entraînement hors Cap-Vert ne dépasse 38 %. Un ensemble d'arbres prédit une moyenne de valeurs observées dans ses feuilles : il ne peut pas sortir de l'intervalle appris.

**Effet du reclassement d'un seul pays :**

| Random Forest, RMSE | CEMAC | UEMOA | Flottant |
|---|---|---|---|
| Cap-Vert compté parmi les flottants | 1,530 | 1,836 | **12,577** |
| Cap-Vert dans son propre groupe | 1,530 | 1,836 | **1,539** |

Le rapport entre le RMSE des flottants et celui des unions monétaires passe de **7,47 à 0,91**. L'écart attribué au régime de change disparaît : les pays à change flottant sont prédits aussi bien que ceux de l'UEMOA, et mieux que ceux de la CEMAC sur trois modèles sur quatre.

**Le plafond d'extrapolation, qui est le vrai résultat :**

| Modèle | Prévision maximale | Maximum observé | Écart |
|---|---|---|---|
| LightGBM | 30,0 | 67,9 | 37,9 |
| Random Forest | 30,5 | 67,9 | 37,3 |
| XGBoost | 31,0 | 67,9 | 36,9 |
| **Elastic Net** | **62,8** | 67,9 | **5,1** |

Sur le Cap-Vert, les trois méthodes à base d'arbres affichent un RMSE de 32,6 à 33,5 ; la régression pénalisée, qui extrapole, obtient 7,2. Si l'écart tenait à la volatilité du régime de change, il frapperait aussi le modèle linéaire. Il ne le frappe pas.

**La volatilité, enfin, ne classe pas les régimes dans l'ordre annoncé :**

| Régime | Niveau moyen | Dispersion du niveau | Volatilité des variations annuelles |
|---|---|---|---|
| Ancrage fixe (Cap-Vert) | 41,34 | 17,76 | 4,97 |
| UEMOA | 14,30 | 7,73 | 1,91 |
| CEMAC | 8,67 | 5,04 | **2,67** |
| Flottant | 7,51 | 4,55 | **1,70** |

C'est la volatilité des variations annuelles qui gouverne la difficulté d'une prévision à un an, et elle est **plus faible** chez les flottants que dans les deux unions monétaires à parité fixe.

**Ce qu'il faut en retenir pour le mémoire.** Il n'y a pas de résultat de politique monétaire à tirer de cette comparaison. Il y a en revanche un résultat méthodologique, plus modeste mais solide : les méthodes à base d'arbres échouent hors du domaine couvert par leur échantillon d'apprentissage, et un panel comparatif hétérogène doit être analysé en erreur relative, groupe par groupe et pays par pays, sous peine de prendre un artefact d'estimation pour un fait économique.

**Réserve supplémentaire.** La part des lignes de test dont au moins une variable explicative manque, et se trouve donc remplacée par une médiane d'apprentissage, atteint 100 % au Cap-Vert, au Libéria et au Nigéria, 37,8 % dans le groupe flottant et 0,8 % dans l'UEMOA. Toute comparaison entre groupes doit en tenir compte.

---

## 12. Ce que cette révision a corrigé

| Point | Version du 29 juillet | Version du 19 août |
|---|---|---|
| Régime de change | crédit 7 fois plus prévisible en zone franc | artefact d'un pays mal classé, conclusion retirée |
| Cap-Vert | classé « change flottant » | groupe « ancrage fixe », escudo ancré à l'euro |
| Tests de Diebold-Mariano | p-valeurs sur 120 obs accolées à des RMSE sur 15 | un jeu de tests par périmètre |
| Dépendance transversale | ignorée dans le test DM | test agrégé par année |
| Test CD de Pesaran | sur niveaux d'une série I(1) | sur résidus de régressions ADF |
| Moments du test IPS | constantes fixes lues en table | simulés pour le T observé |
| Retards de la régression ADF | règle par défaut, jusqu'à 9 sur T=35 | règle de Schwert, plafonnée à 3 |
| SHAP par régime | modèle global appliqué à 3 sous-échantillons | 3 modèles estimés séparément |
| Prévision ARDL | coefficient contemporain appliqué au retard | termes L0 et L1 correctement distingués |
| Protocole | conditionnel, non signalé | conditionnel signalé, variante ex ante ajoutée |
| Échelle de la MASE | séries nationales concaténées | variations calculées pays par pays |
| Projection 2025-2026 | figure sans code associé | carnet 08, reproductible |
| Tests unitaires | 102 | 134 |

---

## 13. Limites à énoncer dans le mémoire

1. **Indicateurs de gouvernance WGI.** L'endpoint `source=3` de l'API Banque mondiale était injoignable le 29 juillet 2026 (délai dépassé sur tous les points d'entrée testés, y compris en requête pays unique). Repli sur la collecte de la phase 2 : les WGI ne couvrent que les **8 pays UEMOA sur 2000-2024** (26 % du panel étendu). Les 13 pays comparateurs n'ont pas d'indicateurs de gouvernance. Ils sont donc exclus des spécifications retenues. La collecte est relançable : supprimer `data/raw/phase3/wgi_panel_africain.csv`.

2. **Absence de variable de taux sur le panel étendu.** Le taux débiteur bancaire n'est disponible qu'à 36 % sur les 21 pays. Le taux directeur de zone couvre les 14 pays de la zone franc (BCEAO et BEAC) mais n'a pas d'équivalent pour les flottants. Le canal monétaire est capté sur le panel étendu par l'inflation et par la variable de régime.

3. **Séries de taux directeurs curées manuellement.** Les valeurs BCEAO antérieures à 2000 et l'intégralité de la série BEAC proviennent des rapports annuels des banques centrales, saisies à la main faute d'API. **À recouper avec les rapports officiels avant publication**, et à citer en annexe. Les valeurs BCEAO 2000-2024 sont reprises à l'identique de la phase 2.

4. **Substitution du GMM en système.** L'estimateur prévu reposait sur `pydynpd` 0.2.2, dernière version publiée, incompatible avec NumPy 2.x en deux endroits (`np.in1d` supprimé ; conversion `float()` d'un tableau non scalaire dans le test de Hansen). Aucun correctif n'existe et rétrograder NumPy casserait Pandas 3.0. Remplacé par l'estimateur d'**Anderson-Hsiao** (1981), validé sur processus simulé : ρ restitué 0,620 en moyenne sur 200 réplications pour un vrai ρ de 0,600, avec un écart-type de 0,147. La valeur ponctuelle de 0,596 annoncée dans la version précédente n'était pas reproductible et a été remplacée par cette statistique, que le test `test_anderson_hsiao_restitue_le_rho_en_moyenne` fige.

5. **Prévision d'Anderson-Hsiao.** La reconstitution du niveau approche la différence retardée par zéro, faute d'observabilité à l'horizon de prévision. Hypothèse à expliciter. En scénario tendanciel, ce modèle reconduit mécaniquement la même valeur sur les deux années projetées.

6. **Variables imputées.** `recettes_fiscales_pib`, `fbcf_pib`, `conso_menages_pib`, `ouverture_commerciale` et `inflation_ipc` font l'objet d'une interpolation linéaire intra-pays sans extrapolation aux bornes. Chaque valeur imputée est signalée par une colonne `<nom>_impute`, ce qui permet de refaire l'analyse sans elles. **La variable cible n'est jamais imputée.**

7. **Classement de deux pays du groupe flottant.** Le Nigéria a maintenu un régime de fait administré sur une large partie de la période et le Libéria est fortement dollarisé. Le groupe « change flottant » est donc une approximation, à signaler en note. Ces réserves figurent dans `config.RESERVES_REGIME`.

8. **Puissance du test de Chow.** Quatre observations seulement précèdent la rupture de 1994.

---

## 14. Ce que le chapitre 4 doit dire

Trois messages, dans cet ordre :

1. **La comparaison est désormais testée, et elle conclut à l'absence d'écart.** Aucun modèle ne bat la marche aléatoire, sur aucun des deux périmètres, ni en prévision conditionnelle ni en prévision ex ante. C'est la conclusion du mémoire, et elle est robuste : quinze origines de prévision, intervalles de confiance bootstrap, test de Diebold-Mariano avec et sans correction de la dépendance transversale.

2. **La raison est identifiée.** L'analyse SHAP montre que près de 70 % de l'information prédictive tient dans la valeur retardée, et cette proportion ne bouge pas quand on double l'échantillon d'entraînement. La persistance n'est pas un artefact de petit échantillon : c'est la structure du phénomène. Le fait que retirer les explicatives contemporaines dégrade à peine, et améliore parfois, les prévisions le confirme.

3. **L'apport neuf est méthodologique.** Il tient dans deux constats que le panel comparatif rend visibles : les déterminants du crédit ne sont pas les mêmes selon le régime de change, la part de la persistance passant de 67 % dans l'UEMOA à 52 % chez les flottants ; et les méthodes à base d'arbres échouent hors du domaine de leur échantillon d'apprentissage, ce qui suffit à produire de faux résultats de politique monétaire si l'on n'y prend pas garde.

**Ce qu'il ne faut pas faire :** présenter le classement par RMSE comme une hiérarchie de performance. Les intervalles de confiance se recouvrent, les tests ne rejettent pas l'égalité. Désigner un « meilleur modèle » sur cette base serait précisément l'erreur que la phase 3 avait pour objet de corriger.

**Ce qu'il ne faut plus écrire :** que la zone franc rendrait le crédit sept fois plus prévisible. Cette phrase figure dans la version du chapitre 4 générée le 29 juillet, section VII, tableau 4.13. Elle doit être retirée.
