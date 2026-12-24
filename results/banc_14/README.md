# Banc d'essai 14B — Sélection a priori de 17 canaux centraux (BCI IV jeu 1)

## Objectif
Suite au Banc 13 (59 canaux, `1 770` variables en espace tangent pour `~400` exemples, `C2 = 29,2 %`), tester de façon **exploratoire** (jeu 1 déjà vu) si restreindre le décodeur aux **17 électrodes `FC / C / CP` du montage 2a** (`FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4` — `153` variables) améliore le classement du détecteur au point d'atteindre `C2 ≥ 40 %`.

- **Variable unique :** sélection des 17 canaux par leur nom exact (`nfo.clab`). Tout le reste (filtre, fenêtres, recentrage, `D0`, côté, seuils, zones, notation) est importé tel quel de `experiments/banc_essai_13.py` (archive inchangée).
- **Ligne de contrôle :** relue depuis `results/banc_13/resultats_banc_essai_test13.csv` (empreinte SHA-256 vérifiée), avec contrôle d'identité à `0,0` des 12 invariants indépendants des canaux par sujet et parité exacte prouvée en `--autotest` (`263/263` valeurs, `0` écart).

## Contrôles (Section 0 — tous OK)
- `--autotest` : **`47/47` contrôles `OK`** en `5,6 min` (sélection par nom, bords des critères, parité exacte avec `banc_essai_13.py`, contrôles négatifs).
- `--sujets` : **89/89 contrôles `OK`** (étapes A et B), aucun `ÉCHEC` ni `NON VÉRIFIÉ` ; empreintes de `bench_utils.py`, `riemann_utils.py`, `banc_essai_13.py` et du CSV du banc 13 conformes ; 17 canaux présents par leur nom chez `4/4` sujets ; `12` invariants indépendants des canaux identiques au banc 13 (`écart max = 0,0`).
- Durée totale sur i5-1135G7 : **`2,4 min`** (`a` 29 s, `b` 38 s, `f` 37 s, `g` 35 s), contre `45,4 min` à 59 canaux.

---

## 1. Verdict sur les critères figés (`C2` jugé, `R1` et côté à titre informatif)

| Critère | Résultat (13 → 14B) | Seuil / rôle | Verdict |
|---|---:|---|---|
| **`C2` justes moyen** *(jugé)* | `29,18 → 26,49 %` (`−2,69 pts`) | `≥ 40 %` | **NON** |
| **Sujets en hausse sur `C2`** *(jugé)* | **`1 / 4`** (`b` uniquement) | `≥ 3 / 4` | **NON** |
| **`R1` à côté** *(info, échelle B13)* | `1,45` FA/min (`3/4 ≤ 2,0`) ; `21,8 %` justes | Ne change pas le verdict | `LE SEUIL TIENT, INSUFFISANT` |
| **Côté bien lu** *(info)* | `75,6 → 77,1 %` (`+1,5 pt`) | Alerte si `≤ −5` moy. ou `≤ −10` sujet | Pas d'alerte |

> **Verdict final : NON RÉUSSI.** Les 17 canaux ne sont pas adoptés. *(Résultat exploratoire ; aucune adoption sans validation sur un jeu jamais vu.)*

---

## 2. Écarts appariés : Banc 13 (59 canaux) → Banc 14B (17 canaux)

| Mesure | `a` (`left`/`foot`) | `b` (`left`/`right`) | `f` (`left`/`foot`) | `g` (`left`/`right`) | Moyenne | Écart |
|---|---:|---:|---:|---:|---:|---:|
| **`C2` justes % *(jugé)*** | 22,4 → 21,2 | 39,1 → 41,7 | 31,7 → 27,0 | 23,5 → 16,1 | **29,2 → 26,5** | **−2,7** |
| `C2` détection % | 25,9 → 25,3 | 69,1 → 67,8 | 41,3 → 38,3 | 29,1 → 18,7 | 41,4 → 37,5 | −3,8 |
| `C2` côté juste si détecté (%) | 86 → 84 | 57 → 62 | 77 → 70 | 81 → 86 | 75 → 75 | +0 |
| **AUC détecteur calib.** | 0,640 → 0,637 | 0,875 → 0,844 | 0,811 → 0,715 | 0,584 → 0,527 | **0,727 → 0,681** | **−0,047** |
| **AUC détecteur éval.** | 0,664 → 0,650 | 0,854 → 0,829 | 0,685 → 0,666 | 0,614 → 0,599 | **0,704 → 0,686** | **−0,018** |
| Côté bien lu % *(suivi)* | 78,8 → 80,6 | 60,9 → 69,6 | 74,8 → 70,9 | 87,8 → 87,4 | 75,6 → 77,1 | +1,5 |
| `R1` fausses/min *(info)* | 1,99 → 1,21 | 2,92 → 1,63 | 2,89 → 2,65 | 0,20 → 0,30 | 2,00 → 1,45 | −0,55 |
| `R1` justes % *(info)* | 22,4 → 14,7 | 43,5 → 41,7 | 35,2 → 29,1 | 4,8 → 1,7 | 26,5 → 21,8 | −4,6 |
| Seuil `R1` | 0,954 → 0,926 | 0,690 → 0,810 | 0,853 → 0,881 | 0,998 → 0,991 | 0,873 → 0,902 | +0,028 |

*(L'écart moyen de `C2` reste négatif quel que soit le sujet retiré : `−4,5` à `−1,1 pt`. Toute la courbe après coup recule : `C0.5` `16,0 → 12,3`, `C1` `20,7 → 17,5`, `C2` `29,2 → 26,5`, `C3` `34,9 → 32,2`, `C5` `40,7 → 36,9 %`.)*

### Détail `R1` et repères (17 canaux)

| Sujet | `R1` justes % *(hasard ; p95)* | `R1` fausses/min *(n / min)* | `R1hp` FA/min ; justes % | `R0` FA/min ; justes % | Justes `≤ 3 s` / `> 3 s` |
|---|---:|---:|---:|---:|---:|
| **`a`** | 14,7 *(6,5 ; 9,4)* | 1,21 *(8 / 6,6)* | 1,21 ; 14,7 | 10,49 ; 50,0 | 4,3 % / 18,5 % |
| **`b`** | 41,7 *(21,1 ; 25,2)* | 1,63 *(13 / 8,0)* | 1,38 ; 37,8 | 5,52 ; 45,7 | 18,0 % / 48,3 % |
| **`f`** | 29,1 *(13,1 ; 16,1)* | 2,65 *(25 / 9,4)* | 4,17 ; 30,4 | 13,05 ; 43,9 | 11,7 % / 35,3 % |
| **`g`** | 1,7 *(1,0 ; 1,7)* | 0,30 *(3 / 10,1)* | 1,75 ; 12,6 | 12,89 ; 50,9 | 2,2 % / 1,6 % |
| **Moy.** | **21,8** *(10,4)* | **1,45** | **2,13 ; 23,9** | **10,49 ; 47,6** | **9,5 % / 26,3 %** *(pond.)* |

*(Commandes `R1` sur la période notée : `500` au total — `192` justes (`38,4 %`), `95` mauvais côté, `93` traîne, `49` fausses au repos, `31` doublons, `23` en `neutre`, `17` en `pause` ; `13` imageries perdues par blocage sur `860` (`1,5 %`).)*

---

## Ce que le Banc 14B établit
1. **Le détecteur perd du signal sur `4/4` sujets :** l'AUC recule partout (`−0,047` en calibration, `−0,018` en évaluation), faisant tomber `g` proche du hasard en calibration (`0,527`). Les canaux retirés portaient de l'information utile au détecteur (pour `f`, l'écart calibration/évaluation fond de `0,811/0,685` à `0,715/0,666`, compatible avec un indice visuel présent en calibration et absent en évaluation sonore).
2. **Effet « côté » porté par `b` seul :** `+8,7 pts` chez `b` (le seul sujet limité par le côté au banc 13), mais `−0,9 pt` en moyenne sur `a`, `f`, `g`.
3. **Le passage de `R1` à « tient, insuffisant » n'est pas un gain du détecteur :** il vient d'un seuil plus prudent (`1,45` vs `2,00` FA/min). À taux de fausses commandes égal, l'interpolation de la courbe après coup à 59 canaux reste légèrement au-dessus (`≈ 23,0 %` contre `21,8 %`).
4. **Limite méthodologique :** les 17 canaux du montage 2a écartaient 20 électrodes sensorimotrices sur les 37 du jeu 1 (`FC5/FC6/CP5/CP6`, rangées `CFC` et `CCP`). Le banc n'isole donc pas définitivement l'effet « dimension » seul.

## Suite
- **Banc 15 (piste `14A`)** à **59 canaux** (une seule variable changée par rapport au banc 13) : ajouter des fenêtres des pauses de calibration dans la classe « rien » de `D0` (validation croisée sur les 2 runs + bande de garde `2 s`).

## Fichiers associés
- `experiments/banc_essai_14.py` : script du banc 14B (importe `banc_essai_13.py`, modes `--autotest`, `--sujets`, `--controle`).
- `resultats_banc_essai_test14.csv` : métriques complètes par sujet (1 060 lignes).