# Banc d'essai 13 — Jeu 1 de BCI IV en flux continu (59 canaux)

## Objectif
Évaluer la méthode gelée (`L0`, via `src/bench_utils.py` v2) hors de BCI IV 2a, sur un jeu de données jamais vu à flux continu (**BCI Competition IV, jeu 1** : 4 vrais sujets `a`, `b`, `f`, `g` ; 59 canaux à 100 Hz ; calibration à indices visuels, évaluation continue de ~30–41 min à consignes sonores avec imageries et repos variables de 1,5 à 8 s).

- **Question unique :** un seuil appris sur le repos de calibration tient-il en flux continu (`≤ 2,0` fausses commandes/min en moyenne **et** sur au moins `3` sujets sur `4`), et combien de commandes justes obtient-on à ce seuil ?
- **Amendements posés avant tout décodage réel (protocole figé §14) :**
  - **A1 :** typologie exacte des plages `NaN` de `true_y` (début, consigne `1,0 s` → `neutre`, stop `1,0 s` + zéros jusqu'à `2,0 s` → `traine`, zéros `≤ 8,5 s` → `repos`, pauses `35–39 s` / bords → `pause`) ; sujet `a` tronqué à `175 914` échantillons (règle des organisateurs, `P5`).
  - **A2 :** ligne jugée `R1` réglée sur le repos de calibration complet de `situer` (pauses de 30 s incluses, ~11,1 min) ; la variante hors pauses devient la ligne d'information `R1hp` (~5,9 min).

## Contrôles (Section 0 — tous OK)
- **71/71 contrôles `OK`** (`46` en étape A fichiers, `25` en étape B calculés), aucun `ÉCHEC` ni `NON VÉRIFIÉ`.
- Parité `bench_utils.py` / `riemann_utils.py` (empreintes SHA-256) `OK`, causalité du flux `0,0e+00`, grille nominale `0,0e+00`, hasard décalage 0 `0,0e+00`, signe des classes `> 50 %` sur `4/4` sujets (`60,9` à `87,8 %`), fausses/min de calibration `≤ 1,05` (`0,83` à `0,99`), aucune réserve `P7` (repos de calibration compté `9,72` à `10,88 min ≥ 1,0 min`).
- Durée totale d'exécution : **`45,4 min`** sur i5-1135G7 (`a` 9,9 min, `b` 11,6 min, `f` 12,3 min, `g` 11,6 min).
- **Notes techniques sur le script archivé (sans impact sur les résultats ni le CSV) :**
  - Défaut d'en-tête console dans le bloc `perdues bloc.` : l'en-tête imprimé indique `(neutre/traîne/repos/pause/mains)` alors que les nombres suivent l'ordre de `ZONES` (`neutre/mains/traine/repos/pause`). Les colonnes nommées du CSV font foi.
  - La colonne `commandes` compte l'ensemble des déclenchements du flux (amorçage des 10 premières imageries non notées inclus), d'où un écart de `+6 / +23 / +13 / 0` par rapport à la somme des 7 catégories de la période notée (`608` commandes notées, `650` au total).

---

## 1. Verdict sur les critères figés (§7, ligne jugée `R1`)

| Critère figé (`R1`) | Résultat | Seuil | Verdict |
|---|---:|---|---|
| **Fausses commandes/min moyennes** | **2,0012** *(affiché 2,00)* | `≤ 2,0` | **NON** |
| **Sujets sous la limite** | **2 sur 4** (`a` 1,99 ; `g` 0,20) | `≥ 3 / 4` | **NON** |
| **Commandes justes moyennes** *(info)* | **26,5 %** *(hasard 12,6 %)* | `40 / 60 %` | Non applicable |

> **Verdict final : LE SEUIL NE TIENT PAS.** La moyenne dépasse d'un cheveu, mais le second critère est net (il manquerait 8 fausses commandes de moins chez `b` ou `f`). Aucune réserve `P7`, aucune adoption (4 sujets, 1 session).

---

## 2. Résultats `R1` et repères (`R1hp`, `C2`, `R0`)

| Sujet (classes) | `R1` justes % *(hasard ; p95)* | `R1` mauvais % / sans rép. % | `R1` fausses/min *(n / min)* | `R1hp` FA/min ; justes % | `C2` justes % *(oracle)* | `R0` FA/min ; justes % |
|---|---:|---:|---:|---:|---:|---:|
| **`a`** (`left`/`foot`) | 22,4 *(8,9 ; 11,8)* | 3,5 / 74,1 | **1,99** *(13 / 6,5)* | 2,29 ; 22,4 | 22,4 | 11,13 ; 52,9 |
| **`b`** (`left`/`right`) | 43,5 *(23,6 ; 27,8)* | 32,2 / 24,3 | **2,92** *(23 / 7,9)* | 1,77 ; 39,1 | 39,1 | 5,32 ; 47,4 |
| **`f`** (`left`/`foot`) | 35,2 *(16,2 ; 20,0)* | 15,7 / 49,1 | **2,89** *(26 / 9,0)* | 3,03 ; 34,8 | 31,7 | 11,10 ; 45,7 |
| **`g`** (`left`/`right`) | 4,8 *(1,7 ; 3,0)* | 0,4 / 94,8 | **0,20** *(2 / 10,0)* | 1,90 ; 23,5 | 23,5 | 11,46 ; 47,0 |
| **Moyenne** | **26,5** *(12,6)* | **12,9 / 60,6** | **2,00** | **2,25 ; 29,9** | **29,2** | **9,75 ; 48,2** |

*(Les 4 sujets dépassent leur 95e percentile de hasard par décalage circulaire. Bruit de comptage indicatif hors protocole, IC95 de Poisson : `a [1,1 ; 3,4]`, `b [1,9 ; 4,4]`, `f [1,9 ; 4,2]`, `g [0,0 ; 0,7]`.)*

### Courbe de compromis après coup (seuil oracle sur l'évaluation, moyenne des 4 sujets)

| Ligne (budget FA/min) | `C0.5` | `C1` | `C2` | `C3` | `C5` | `R0` *(0,5)* |
|---|---:|---:|---:|---:|---:|---:|
| Fausses/min obtenues | 0,41 | 0,86 | 1,93 | 2,91 | 4,89 | 9,75 |
| Détection (%) | 24,0 | 31,3 | 41,4 | 49,7 | 57,8 | 67,9 |
| **Justes (%)** | **16,0** | **20,7** | **29,2** | **34,9** | **40,7** | **48,2** |
| Hasard (%) | 6,9 | 9,3 | 13,2 | 16,1 | 20,5 | 27,6 |

---

## 3. Diagnostic : deux verrous distincts

| Sujet | FA cal. → éval. (`R1`) | Seuils `R1` / `R1hp` / `C2` | AUC détecteur cal. → éval. | Détection à `C2` | Côté juste *(tous essais / à `C2`)* | Verrou dominant |
|---|---:|---|---:|---:|---:|---|
| **`a`** | 0,98 → 1,99 | 0,954 / 0,946 / 0,954 | 0,640 → 0,664 | 25,9 % | 78,8 % / 86,4 % | **Détecteur** |
| **`b`** | 0,99 → 2,92 | 0,690 / 0,825 / 0,818 | 0,875 → 0,854 | 69,1 % | 60,9 % / 56,6 % | **Côté** + seuil bas |
| **`f`** | 0,93 → 2,89 | 0,853 / 0,848 / 0,909 | 0,811 → 0,685 | 41,3 % | 74,8 % / 76,8 % | **Détecteur** + seuil bas |
| **`g`** | 0,83 → 0,20 | 0,998 / 0,959 / 0,959 | 0,584 → 0,614 | 29,1 % | 87,8 % / 80,6 % | **Détecteur** + seuil haut |
| **Moy.** | **0,93 → 2,00** | — | **0,727 → 0,704** | **41,4 %** | **75,6 % / 75,1 %** | — |

### Diagnostics complémentaires
- **Effet de A2 (`R1` vs `R1hp`) :** `R1hp` échoue également (`2,25` FA/min, `2/4` sujets `≤ 2,0`, `29,9 %` de justes) ; l'amendement A2 n'a donc pas décidé le verdict. En revanche, inclure les 13 pauses de calibration (47 à 52 % du repos compté, contre 97 % prévus en simulation) déplace le seuil en sens inverse selon les sujets (`b` trop bas `0,690` vs `0,825` ; `g` trop haut `0,998` vs `0,959`).
- **Pauses longues d'évaluation (`35–39 s`) vs repos court :** taux de fausses commandes ~2× plus élevé dans les pauses sur `4/4` sujets (`a` 3,58 vs 1,99 ; `b` 5,65 vs 2,92 ; `f` 5,97 vs 2,89 ; `g` 0,53 vs 0,20 ; sur 22 commandes au total).
- **Durées & latence (`R1`) :** `13,6 %` de justes sur les imageries `≤ 3 s` (`201/860`, 23 %) contre `30,8 %` au-delà de `3 s` (`659/860`) ; latence médiane `2,43` à `3,21 s` (moyenne `2,81 s`). Même sur les essais longs, les justes restent sous 40 %.
- **Blocages par `neutre` :** seulement `25` commandes en `neutre` et **`16` imageries perdues par blocage sur `860` (`1,9 %`)** (`9` par `neutre`, `5` par `repos`, `2` par `traine`), loin des 56–72 par sujet prévus en simulation. Ce n'est pas un levier.
- **Lecture produit (`R1`, période notée) :** sur `608` commandes émises, `230` sont justes (`37,8 %`), `117` du mauvais côté, `102` en traîne, `64` fausses au repos, `48` doublons, `25` en `neutre`, `22` en `pause`. La traîne pèse davantage que les fausses au repos.

---

## Ce que le Banc 13 établit
1. **Non-transfert du seuil confirmé hors 2a :** appris en calibration (cible `≤ 1,0` FA/min), le seuil ne conserve pas son taux en évaluation continue (trop bas sur `b` et `f`, trop haut sur `g`).
2. **Le plafond principal est le détecteur, pas seulement le seuil :** même avec un seuil oracle parfait à `≤ 2,0` FA/min (`C2`), les justes plafonnent à **`29,2 %`** (et `20,7 %` à `C1`). Il faut ~5 FA/min (`C5`) pour atteindre `40,7 %`.
3. **Contraste détecteur vs classifieur de côté sur 59 canaux :** le côté atteint `75–88 %` sur 3 sujets sur 4 malgré les 59 canaux (`1 770` variables en espace tangent), tandis que le détecteur s'effondre dès la calibration sur `a` (`0,64`) et `g` (`0,58`). L'effet de la dimension ne peut être isolé que par ablation dédiée.

## Pistes pour le Banc 14 (exploratoire — jeu 1 désormais vu)
Trois variables uniques identifiées (avec obligation de valider sur un jeu jamais vu avant toute adoption) :
1. **14B — Sélection *a priori* des canaux sensorimoteurs** (~20–22 canaux centraux `FC/C/CP` au lieu de 59) : teste l'effet dimension (`~250` vs `1 770` variables) pour ~10 min de calcul sur l'i5.
2. **14A — Ajout du repos de calibration dans la classe « rien »** (validation hors tranche + garde `2 s`, comme au banc 12) : vise à relever `C2`, avec risque connu de dégrader le transfert du seuil (~50 min à 59 canaux, ~10 min si combiné après 14B).
3. **14C — Seuil adaptatif sur le flux passé** (sans labels) : à n'aborder qu'après avoir relevé le plafond `C2` du détecteur.

## Fichiers associés
- `experiments/banc_essai_13.py` : script du banc 13 (amendements A1/A2, import `src/bench_utils.py`).
- `resultats_banc_essai_test13.csv` : métriques complètes par sujet (`R1`, `R0`, `R1hp`, `C0.5`, `C1`, `C2`, `C3`, `C5`, `info`, 1 056 lignes).