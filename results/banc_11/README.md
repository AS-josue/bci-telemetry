# Banc d'essai 11 — Vrai repos de BCI IV 2a (yeux fermés / yeux ouverts / mouvements des yeux)

## Objectif
Suite au Banc 10 (`D0` retenu à `47,0 %` justes / `17,0 %` d'acceptation sur pieds/langue), tester `D0` **sans réentraîner** sur les runs de **vrai repos** présents dans les fichiers `.mat` d'origine (ignorés par MOABB) :
- **Q1 :** les seuils `D0` du banc 10 refusent-ils mieux le vrai repos que pieds/langue ?
- **Q2 :** un seuil réglé sur le vrai repos d'entraînement (cible `15 %`, `S_repos`) permet-il d'atteindre `≥ 60 %` de justes à `≤ 20 %` d'acceptation ?
- **Q3 :** en flux libre (seuil `L0` du banc 9), le taux de fausses commandes sur vrai repos reste-t-il `≤ 2,0` fausses/min ?

## Contrôles & anomalie découverte dans BCI IV 2a (Section 0 — tous OK)
- **Contrôles techniques :** structure des 18 fichiers `.mat` valide (`6` runs d'essais partout ; `3` runs de repos sur 17 sessions, `1` seul sur `A04T`) ; accord `.mat` vs MOABB `< 1e-6` ; reproduction exacte de `D0` du banc 10 (`47,04 %` justes, `16,97 %` classe réglée) ; `104` comptes de blocs vérifiés (`≥ 15` partout) ; couverture `18/18` ; acceptation à l'apprentissage `12,0 à 15,0 %` (`≤ 15 %`).
- **Correction de protocole (validée le 2026-12-16) :** durées réelles des runs de repos comprises entre `79` et `166 s` (affichées en info, garde-fou sur le nombre de blocs conservé) ; contrôles physiologiques utilisés pour vérifier les noms des conditions (les verdicts Q1–Q3 portent sur le repos groupé).
- **Anomalie identifiée dans le jeu 2a :** les étiquettes des deux premiers runs de repos sont inversées dans les fichiers d'origine (vérifié sur les marqueurs GDF `276`/`277`/`1072` et l'empreinte physiologique) :

| Run | Étiquette 2a (marqueur) | Contenu réel | Preuve physiologique |
|---|---|---|---|
| 1er | yeux ouverts (`276`) | **yeux fermés** | alpha arrière supérieur au 2e run dans `16/17` sessions (médiane `×1,97`), médiane `0,9` pic oculaire/min |
| 2e | yeux fermés (`277`) | **yeux ouverts** | pics oculaires supérieurs au 1er run dans `12/17` sessions (1 égalité), médiane `3,9`/min |
| 3e | mouvements (`1072`) | **mouvements des yeux** | énergie EOG maximale dans `17/17` sessions, médiane `55`/min |

*(Note CSV : dans `resultats_banc_essai_test11.csv`, la clé `ouverts` correspond en réalité aux yeux fermés et `fermes` aux yeux ouverts. S3 T reste indécidable.)*

---

## 1. Résultats globaux (9 sujets, IC95 bootstrap 100 000 tirages)

| Question | Résultat | IC95 | Verdict | Robustesse (sans 1 sujet) |
|---|---:|---|---|---|
| **Q1** — Acceptation vrai repos, seuils `D0` banc 10 | **15,7 %** | `[9,9 ; 23,5]` | **Pareil** que pieds/langue (`-1,2 pt [-6,8 ; +6,0]`) | `12,4` à `17,2 %` |
| **Q2** — Justes `S_repos` (seuil réglé sur repos) | **42,6 %** | `[27,5 ; 58,5]` | **Partiel (fragile)** (`-4,5 pts [-14,0 ; +3,7]` vs `D0` B10) | `37,2 %` sans S3 ; `39,1 %` sans S7 |
| **Q2** — Acceptation vrai repos (`S_repos`) | **12,1 %** | `[9,0 ; 15,9]` | `≤ 20 %` (`pieds+langue` : `16,7 %`) | `10,5` à `12,8 %` |
| **Q3** — Fausses/min en flux libre (seuil `L0`) | **2,46 /min** | `[1,72 ; 3,16]` | **Ne tient pas** (limite `2,0`, réf. B9 `1,38`) | `2,29` à `2,70 /min` |

### Par type de repos (noms corrigés, moyenne des sujets)

| Mesure | Yeux fermés | Yeux ouverts | Mouvements des yeux |
|---|---:|---:|---:|
| Q1 — Acceptation seuils banc 10 (%) | 15,2 | 13,3 | 18,3 |
| Q2 — Acceptation `S_repos` (%) | 13,6 | 11,6 | 12,6 |
| Q3 — Fausses/min flux libre (`L0`) | 2,56 | 2,20 | 2,60 |

### Courbe de compromis après coup (diagnostic, seuil idéal sur vrai repos)

| Repos accepté permis | `≤ 5 %` | `≤ 10 %` | `≤ 13 %` | `≤ 20 %` | `≤ 25 %` | `≤ 30 %` | `≤ 40 %` | `≤ 50 %` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Justes (%) | 32,9 | 40,8 | 44,4 | **51,9** | 56,3 | 60,7 | 66,1 | 69,7 |
| Pieds+langue acceptés (%) | 9,9 | 15,8 | 21,8 | 28,8 | 33,6 | 38,4 | 48,5 | 54,7 |

*(À `≤ 20 %` : `51,9 % [34,5 ; 68,9]`, soit `+1,5 pt [-9,4 ; +9,7]` vs `F2` du banc 10. Le coût du seuil appris `C13 − S_repos` n'est que de `+1,8 pt [-3,4 ; +6,2]` : le verrou est le score du détecteur, pas le réglage du seuil.)*

### Détail par sujet (`S_repos` et `S_L0`, noms corrigés)

| Sujet | Justes Q2 (%) | Repos Q2 (%) | Fermés (%) | Ouverts (%) | Mouvements (%) | Pieds+langue (%) | Q3 (FA/min) | Q1 repos seuils B10 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | 43,3 | 16,8 | 18,1 | 32,8 | 8,3 | 1,4 | 3,64 | 42,5 |
| S2 | 11,6 | 24,8 | 65,9 | 10,9 | 4,0 | 20,6 | 2,95 | 19,6 |
| S3 | 85,4 | 5,8 | 0,0 | 0,0 | 19,6 | 31,9 | 0,56 | 4,1 |
| S4 | 42,2 | 12,9 | 19,4 | 14,8 | 10,7 | 29,9 | 3,46 | 10,5 |
| S5 | 20,1 | 7,9 | 6,1 | 13,7 | 4,0 | 12,4 | 2,04 | 10,1 |
| S6 | 11,9 | 9,2 | 3,9 | 2,5 | 18,5 | 7,0 | 3,84 | 16,6 |
| S7 | 70,5 | 11,4 | 7,1 | 10,9 | 14,5 | 18,8 | 2,92 | 7,3 |
| S8 | 49,6 | 9,7 | 0,0 | 12,8 | 15,3 | 15,6 | 0,95 | 11,9 |
| S9 | 48,5 | 9,9 | 1,5 | 5,7 | 18,5 | 12,7 | 1,84 | 19,1 |
| **Moyenne** | **42,6** | **12,1** | **13,6** | **11,6** | **12,6** | **16,7** | **2,46** | **15,7** |

---

## Verdict & décisions actées
- **Verdict global :** **Partiel et fragile en fenêtre d'écoute (`42,6 %` justes / `12,1 %` repos accepté), échec en flux libre (`2,46` FA/min). Pas de prototype.**
- **Points critiques :**
  - Le « partiel » repose sur deux sujets (`37,2 %` sans S3, `39,1 %` sans S7).
  - Les `1,38` FA/min de `L0` mesurées avant l'indice étaient optimistes : sur vrai repos (`2,46` FA/min, `11/18` cellules `> 2,0`, seuls S3/S8/S9 sous la limite), **`L0` est reclassé en insuffisant sur vrai repos**.
  - S1 (fiable au banc 10 à `78,7 %`) laisse passer `42,5 %` du vrai repos aux mêmes seuils ; seuls S3, S7 et S9 tiennent.
- **Suite (Banc 12) :** ajouter le vrai repos de la session d'entraînement à la classe « rien » de `D0` (avec validation croisée anti-fuite pour le seuil et noms de runs corrigés) pour savoir si apprendre le vrai repos pendant la calibration débloque le refus inter-sessions.

## Fichiers CSV associés
- `resultats_banc_essai_test11.csv` : métriques complètes (`S_pieds`, `S_langue`, `S_L0`, `S_repos`, courbe `C5..C100`, contrôles et empreintes `physio`).