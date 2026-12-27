# Banc d'essai 15 (piste 14A) — Ajout des pauses de calibration dans la classe « rien » (BCI IV jeu 1)

## Objectif
Suite aux Bancs 13 (`C2 = 29,2 %`, 59 canaux) et 14B (`C2 = 26,5 %`, 17 canaux), tester de façon **exploratoire** (jeu 1 déjà vu) si ajouter des fenêtres de 2 s issues des **pauses longues de calibration** (`> 8,5 s`) dans la classe « rien » du détecteur `D0` (comme au Banc 12 sur 2a) permet d'atteindre `C2 ≥ 40 %`.

- **Variable unique :** les exemples « rien » de `D0` (`200` fenêtres « avant la flèche » + `140` fenêtres de pause sans recouvrement, soit `70 / 70` par run et `41,2 %` de pauses dans « rien » pour les modèles hors pli comme pour le modèle final). Tout le reste (`59` canaux, filtre, recentrage, modèle de côté, `TS+LR C=1`, seuils, zones, notation) est inchangé.
- **Anti-fuite :** tranches = les 2 runs de calibration, bande de garde `2 s` à la coupure, zéro recouvrement avec les fenêtres « avant » ni avec les imageries (vérifié paire par paire).
- **Ligne de contrôle `T` :** `D0` du Banc 13 recalculé sur les mêmes matrices dans la même passe et vérifié contre le CSV du Banc 13.
- **Cache :** écriture des covariances brutes (triangle supérieur exact) et des moyennes de référence dans `results/cache_bci_iv_1/` (`538 Mo`, hors Git) pour accélérer les futurs bancs 59 canaux.

## Contrôles (Section 0 — tous OK)
- `--autotest` : **`34/34` contrôles `OK`** en `5,5 min` (sélection des pauses, parité exacte de `T`, détection d'une fuite glissée exprès, lecture/écriture et corruption du cache).
- `--sujets` : **`133/133` contrôles `OK`** (`0` échec), parité exacte `T = Banc 13` sur **`1 052/1 052` valeurs** (écart max `0,000e+00`), `0` fuite (plus petit écart `2,37–2,46 s`), durée totale `71,3 min` (`a` `30,9 min`, `b` `14,7 min`, `f` `12,6 min`, `g` `12,6 min`).
- `--rejouer` depuis le cache (`538 Mo`) : **`137/137` contrôles `OK`** en **`2,3 min`**, reproduction exacte de toutes les valeurs (`écart max = 0,0`).

---

## 1. Verdict sur les critères figés (`C2` jugé, `R1` à côté)

| Critère | Résultat (`T → P`) | Seuil / rôle | Verdict |
|---|---:|---|---|
| **`C2` justes moyen** *(jugé)* | `29,18 → 26,96 %` (`−2,22 pts`) | `≥ 40 %` | **NON** |
| **Sujets en hausse sur `C2`** *(jugé)* | **`1 / 4`** (`b` uniquement) | `≥ 3 / 4` | **NON** |
| **`R1` à côté** *(info, échelle B13)* | `2,82` FA/min (`1/4 ≤ 2,0`) ; `31,2 %` justes | Ne change pas le verdict | `LE SEUIL NE TIENT PAS` |

> **Verdict final : NON RÉUSSI.** La piste « ajouter le repos / les pauses dans la classe rien de `D0` » est close sur 2a (Banc 12) comme sur BCI IV-1 (Banc 15).

---

## 2. Écarts appariés : `T` (= Banc 13) → `P` (avec les pauses)

| Mesure | `a` (`left`/`foot`) | `b` (`left`/`right`) | `f` (`left`/`foot`) | `g` (`left`/`right`) | Moyenne | Écart |
|---|---:|---:|---:|---:|---:|---:|
| **`C2` justes % *(jugé)*** | 22,4 → 20,0 | 39,1 → 40,4 | 31,7 → 27,0 | 23,5 → 20,4 | **29,2 → 27,0** | **−2,2** |
| `C2` détection % | 25,9 → 24,1 | 69,1 → 70,4 | 41,3 → 37,0 | 29,1 → 23,5 | 41,4 → 38,7 | −2,6 |
| `C2` fausses/min en pause *(info)* | 3,58 → 1,69 | 4,72 → 4,72 | 4,31 → 2,22 | 5,42 → 1,07 | **4,51 → 2,42** | **−2,08** |
| AUC détecteur calib. *(info)* | 0,640 → 0,787 | 0,875 → 0,881 | 0,811 → 0,871 | 0,584 → 0,716 | 0,727 → 0,814 | +0,086 |
| **AUC détecteur éval.** | 0,664 → 0,649 | 0,854 → 0,856 | 0,685 → 0,687 | 0,614 → 0,584 | **0,704 → 0,694** | **−0,010** |
| `R1` fausses/min *(info)* | 1,99 → 1,37 | 2,92 → 2,56 | 2,89 → 4,44 | 0,20 → 2,89 | 2,00 → 2,82 | +0,81 |
| `R1` justes % *(info)* | 22,4 → 18,8 | 43,5 → 43,5 | 35,2 → 38,3 | 4,8 → 24,3 | 26,5 → 31,2 | +4,8 |
| Ratio FA `éval. / cal.` | 2,04 → 1,48 | 2,97 → 2,85 | 3,12 → 4,89 | 0,24 → 2,97 | 2,09 → 3,05 | +0,95 |
| Seuil `R1` | 0,954 → 0,913 | 0,690 → 0,713 | 0,853 → 0,744 | 0,998 → 0,883 | 0,873 → 0,813 | −0,060 |

*(Écart moyen `C2` négatif quel que soit le sujet retiré : `−3,39` à `−1,36 pt`. Courbe après coup `T → P` : `C0.5` `16,0 → 16,1`, `C1` `20,7 → 19,8`, `C2` `29,2 → 27,0`, `C3` `34,9 → 32,4`, `C5` `40,7 → 38,3 %`. Côté bien lu identique : `75,6 %`.)*

### Détail `R1` de `P` et repères

| Sujet | `R1` justes % *(hasard ; p95)* | `R1` fausses/min *(n / min)* | `R1hp` FA/min ; justes % | `R0` FA/min ; justes % | Justes `≤ 3 s` / `> 3 s` |
|---|---:|---:|---:|---:|---:|
| **`a`** | 18,8 *(8,2 ; 11,8)* | 1,37 *(9 / 6,6)* | 1,01 ; 14,7 | 8,64 ; 48,8 | 4,3 % / 24,2 % |
| **`b`** | 43,5 *(22,6 ; 27,0)* | 2,56 *(21 / 8,2)* | 1,47 ; 37,4 | 4,51 ; 47,0 | 28,0 % / 47,8 % |
| **`f`** | 38,3 *(17,7 ; 22,2)* | 4,44 *(40 / 9,0)* | 3,25 ; 37,0 | 9,00 ; 44,8 | 8,3 % / 48,8 % |
| **`g`** | 24,3 *(10,6 ; 13,5)* | 2,89 *(26 / 9,0)* | 3,09 ; 26,1 | 8,67 ; 47,0 | 6,7 % / 28,6 % |
| **Moy.** | **31,2** *(14,8)* | **2,82** | **2,21 ; 28,8** | **7,70 ; 46,9** | **11,9 % / 38,2 %** *(pond.)* |

*(Commandes `R1` sur la période notée : `708` au total — `276` justes, `122` mauvais côté, `112` traîne, `96` fausses au repos, `49` doublons, `35` en `neutre`, `18` en `pause` ; `28` imageries perdues par blocage sur `860`, contre `16` au Banc 13.)*

---

## Ce que le Banc 15 établit
1. **Les pauses longues sont apprises, mais ne généralisent pas aux repos courts :** au seuil `C2`, les déclenchements sur les pauses longues d'évaluation passent de `26` à `15` (`4,51 → 2,42` FA/min), mais la séparation entre imagerie et repos courts (`1,5` à `8 s`) ne progresse pas (`AUC éval. −0,010`, `C2 −2,2 pts`).
2. **Transfert de seuil dégradé (`R1`) :** la hausse apparente des justes (`+4,8 pts`) vient uniquement d'un seuil abaissé (`0,873 → 0,813`, surtout chez `f` et `g`) au prix de `2,82` FA/min (`1/4` sujet `≤ 2,0`).
3. **Cache 59 canaux opérationnel :** `results/cache_bci_iv_1/` (`538 Mo`) permet de rejouer un banc complet en `2,3 min` à `0,0` d'écart. **Ne plus modifier `banc_essai_15.py`**, qui porte le code de construction et les empreintes du cache.

## Suite
- **Banc 16 (diagnostic depuis le cache)** : comparer un détecteur appris sur la calibration (`K`) à un détecteur oracle appris sur l'évaluation en validation croisée par run (`E`), pour distinguer **écart calibration/évaluation** vs **plafond de la méthode**.

## Fichiers associés
- `experiments/banc_essai_15.py` : script du banc 15 (modes `--autotest`, `--sujets`, `--rejouer`).
- `resultats_banc_essai_test15.csv` : métriques complètes `T` et `P` par sujet (`2 136` lignes).