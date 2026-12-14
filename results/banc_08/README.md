# Banc d'essai 8 & Étape 9a — Rejeu pseudo-online continu (sans repères d'essai)

## Objectif
Évaluer le décodeur causal en **pseudo-online** sur les 9 sujets de `BNCI2014_001` (une décision toutes les `0,5 s` sur fenêtre glissante de `2 s`, délai réfractaire de `4 s` après chaque commande, recentrage sur le flux passé toutes les `10 s`, aucun repère d'essai fourni au décodeur), puis auditer finement les flux sauvegardés (**étape 9a**) pour mesurer la configuration réellement retenue par les critères et le vrai niveau du hasard.

## Critères durcis (pré-enregistrés avant exécution)
- **Seuil appris la veille (`CIBLE_FA`) :** `1,0 fausse commande/min` au repos en entraînement, limite tolérée `≤ 2,0/min` en test.
- **Lissage (`R2 vs R1`) :** commandes justes `≥` et fausses/min `≤ +0,5/min`.
- **Détecteur enrichi (`R3 vs R2`) :** au moins `10 pts` de moins sur pieds/langue, commandes justes `-5 pts` au pire.
- **Côté différé de 1 s (`R4 vs R3`) :** gain `≥ +3 pts` de commandes justes.
- **Niveau global :** minimum prototype `≥ 60 %` justes et `≤ 2,0 fausses/min` ; partiel `≥ 40 %` et `≤ 2,0 fausses/min` ; sinon insuffisant.

## Contrôles (Section 0 — tous validés)
- **Banc 8 (`python -m experiments.banc_essai_8`, 23.0 min sur i5-1135G7) :**
  - Reproductibilité Banc 7 par sujet (`A3 = 81.1 %`, détecteur `t=2,5 s = 80.7 %`, détecteur `t=0 s = 19.7 %`) : écart maximal `0.04 pt` (seuil `≤ 0.15 pt`) — **OK**
  - Accord rejeu vs `A3` à `t = 2,5 s` : `-0.41 pt` (seuil `±1.5 pt`) — **OK**
  - Effet du futur sur les décisions passées : `0.0e+00` (seuil `< 1e-8`) — **OK**
- **Étape 9a (`python -m experiments.analyse_flux_banc8`) :**
  - Commandes de `R0` à `R4` différentes du journal du Banc 8 : `0` — **OK**
  - Contradictions d'étiquettes reconstruites : `0` — **OK**

---

## 1. Résultats Banc 8 — Pseudo-online (moyenne des 9 sujets, 2 sens)

| Ligne | Commande juste (%) | Mauvais côté (%) | Fausses/min repos | Pieds/langue (%) | Fiabilité (%) | Délai médian (s) | Seuil moyen |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0. Brut (seuil 0,5) | 63.60 | 29.19 | 9.19 | 66.18 | 26.73 | 1.89 | 0.50 |
| R1. + Seuil appris (cible 1/min) | 42.54 | 14.18 | 1.38 | 24.05 | 39.51 | 2.22 | 0.82 |
| R2. + Lissage (3 décisions) | 39.84 | 12.52 | 1.21 | 19.90 | 40.76 | 2.66 | 0.78 |
| R3. + Détecteur enrichi (pauses + pieds/langue) | 43.66 | 18.03 | 1.23 | 20.59 | 41.10 | 2.33 | 0.73 |
| R4. + Côté choisi 1 s plus tard | 48.05 | 13.64 | 1.23 | 20.59 | 44.70 | 3.25 | 0.73 |

### Apport de chaque ligne (écart apparié vs ligne au-dessus, IC95 bootstrap)

| Transition | Commande juste (pts) | Fausses/min repos | Pieds/langue (pts) | Verdict (critères figés) |
|---|---:|---:|---:|---|
| R1 vs R0 | `-21.1 [-31.4 ; -11.3]` | `-7.8 [-12.1 ; -4.3]` | `-42.1 [-54.6 ; -29.5]` | Seuil transféré (`1.21/min` sur R2 en moyenne ; 3/18 cas > 2,0) |
| R2 vs R1 | `-2.7 [-3.9 ; -1.5]` | `-0.2 [-0.3 ; +0.0]` | `-4.1 [-7.3 ; -1.5]` | **Rejeté** (0/9 sujet en hausse) |
| R3 vs R2 | `+3.8 [-0.5 ; +8.1]` | `+0.0 [-0.4 ; +0.4]` | `+0.7 [-3.9 ; +4.9]` | **Rejeté** (n'abaisse pas pieds/langue) |
| R4 vs R3 | `+4.4 [+2.0 ; +6.8]` | `+0.0 [+0.0 ; +0.0]` | `+0.0 [+0.0 ; +0.0]` | **Adopté** (8/9 sujets en hausse) |

### Décomposition de 100 commandes émises en R4 (`n = 2600` commandes)

| Juste | Mauvais côté | Pendant pieds/langue | En retard / traîne (4 à 6 s) | Au repos |
|---:|---:|---:|---:|---:|
| **44.6 %** (1159) | 12.7 % (329) | 19.7 % (512) | 16.4 % (426) | 6.7 % (174) |

*(Plus d'une commande émise sur deux n'est pas voulue : environ `2.2` commandes non voulues/min toutes causes confondues.)*

---

## 2. Audit Étape 9a — Configuration réellement retenue (`R1d`) et niveau du hasard

Les critères du Banc 8 rejetant `R2` et `R3` mais adoptant le côté différé (`R4`), la configuration cohérente à évaluer est **`R1d` = `R1` + côté choisi 1 s plus tard** (et non `R4` à `48.1 %`). Le niveau du hasard a été corrigé par **décalage circulaire** (`2000` tirages) : la formule analytique affichée par `banc_essai_8.py` (`4 %`) sous-estimait fortement le hasard réel (`13 %`).

| Configuration | Justes (%) | Mauvais côté (%) | Détection (%) | Fausses/min repos | Non voulues/min (toutes) | Fiabilité (%) | Délai (s) | Hasard (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 (réponse immédiate) | 42.54 | 14.18 | 56.72 | 1.38 | 2.36 | 39.51 | 2.08 | 13.09 |
| **R1d (R1 + côté 1 s — retenue)** | **43.62** | **13.10** | **56.72** | **1.38** | **2.32** | **39.71** | **3.07** | **13.09** |
| R2 (+ lissage) | 39.84 | 12.52 | 52.36 | 1.21 | 2.09 | 40.76 | 2.60 | 11.86 |
| R3 (+ détecteur enrichi) | 43.66 | 18.03 | 61.69 | 1.23 | 2.35 | 41.10 | 2.33 | 13.14 |
| R4 (R3 + côté 1 s) | 48.05 | 13.64 | 61.69 | 1.23 | 2.19 | 44.70 | 3.29 | 13.22 |

- **Apport réel du côté différé sur R1 (`R1d − R1`) :** `+1.1 pt [-0.9 ; +3.2]` (5/9 en hausse). Le `+4.4 pts` observé sur `R4` compensait surtout les déclenchements trop précoces du détecteur enrichi.
- **Courbes de compromis (diagnostic à seuil idéal a posteriori, `≤ 2` non voulues/min) :**
  - `base, lissage 1` : `43.5 %` justes (`base, lissage 3` : `41.5 %`, écart `-1.9 [-4.3 ; +0.3]`).
  - `riche, lissage 1` : `46.9 %` justes (écart `+3.4 [+1.1 ; +5.5]`, 8/9 en hausse — piste a posteriori à confirmer).
  - Atteindre `60 %` de justes avec le détecteur de base coûte en médiane **`3.6` commandes non voulues/min** : le seuil seul ne suffit pas.

### Détail par sujet — Configuration retenue (`R1d`) vs `R4`

| Mesure | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R1d — Justes (%)** | 50.0 | 4.9 | 69.4 | 56.3 | 22.0 | 31.7 | 76.5 | 30.2 | 51.5 | **43.6** |
| R1d — Détection (%) | 63.8 | 10.4 | 74.6 | 78.4 | 36.6 | 47.0 | 99.6 | 34.3 | 65.7 | **56.7** |
| R1d — Fausses/min repos | 1.0 | 1.2 | 0.7 | 1.0 | 1.5 | 2.4 | 1.3 | 1.4 | 1.9 | **1.38** |
| R1d — Non voulues/min | 1.2 | 1.8 | 1.5 | 4.1 | 2.5 | 3.0 | 3.2 | 1.3 | 2.3 | **2.32** |
| R1d — Hasard décalage (%) | 10.1 | 6.7 | 13.3 | 20.9 | 10.9 | 13.8 | 19.8 | 7.8 | 14.4 | **13.1** |
| R1d — p-valeur pire sens | 0.000 | **0.949** | 0.000 | 0.000 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | — |
| *R4 — Justes (%) (réf. B8)* | *42.9* | *19.4* | *79.1* | *49.6* | *32.5* | *38.4* | *76.9* | *40.3* | *53.4* | ***48.1*** |

## Verdict & diagnostic
- **Verdict global :** **Partiel (`43.6 %` de commandes justes sur `R1d`, `1.38` fausse/min au repos, `2.32` non voulues/min toutes causes)** — **inutilisable en l'état pour une commande VR** (objectif prototype `≥ 60 %`).
- **Goulot d'étranglement identifié :** la **détection** (`56.7 %` sur `R1d`, `61.7 %` sur `R4`). Quand un essai déclenche, le côté est bon à ~77–78 % (ex. S8 : côté quasi parfait mais détection à seulement `34.3 %` sur `R1d`).
- **Disparités sujets :** seuls `S3` et `S7` dépassent `60 %` ; `S2` est au niveau du hasard (`4.9 %` vs `6.7 %`, `p = 0.949`).
- **Réserves méthodologiques :** le « repos » mesuré ici correspond surtout aux pauses de 2 s entre essais (un test sur les séquences réelles yeux ouverts/fermés en début de session 2a reste à envisager) ; le détecteur n'a été entraîné qu'à un seul instant (`t = 2,5 s`).
- **Suite (Banc 9) :** tester l'apprentissage multi-instants (`2,0 / 2,5 / 3,0 s`) pour le détecteur (`L1`) et le côté (`L2`), ainsi que la moyenne de 3 probabilités de côté (`L3`), face à `L0 = R1d`. Si l'ensemble `F` reste sous `60 %`, pivoter vers une fenêtre d'écoute ouverte par le jeu VR.

## Fichiers CSV associés
- `resultats_banc_essai_test8.csv` : métriques complètes des 9 sujets (`P0` et `R0`–`R4`).
- `resultats_banc_essai_test8_commandes.csv` : journal individuel des `16 205` commandes émises (`R0`–`R4`).
- `analyse_flux_banc8.csv` : réévaluation `R1d`, hasard par décalage circulaire et métriques de l'étape 9a.
- `resultats_banc_essai_test8_partiel_sujets1.csv` / `…_commandes_partiel_sujets1.csv` : exécution de contrôle sur S1 seul (optionnel si conservé en local).