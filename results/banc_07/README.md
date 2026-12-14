# Banc d'essai 7 — Vers le temps réel et l'asynchrone (filtre causal, flux continu, repos/action)

## Objectif
Mesurer le coût réel du passage à un traitement compatible temps réel sur les 9 sujets de `BNCI2014_001` (filtre passe-bande causal 8–32 Hz + recentrage sur le flux continu passé sans repère d'essai) et évaluer la séparabilité entre « repos » et « action » (avec test de spécificité face aux essais pieds/langue).

## Protocole & contrôles (Section 0 — tous validés)
- **Découpage vs chargeur officiel :** corrélation médiane minimale `0.998` (seuil `> 0.95`) — **OK**
- **Reproductibilité `A0` :** `80.7 %` (plus gros écart par sujet à la référence du banc 5 : `0.04 pt`, seuil `≤ 0.15 pt`) — **OK**
- **Découpage maison `A1 − A0` :** `-0.04 pt` (seuil `±1.5 pt`) — **OK**
- **Contrôle de fuite (gauche/droite avant l'indice) :** `52.2 %` (`50 ± 3.1 %`, `n = 2412`, à 2.1 écarts-types : dans la marge mais à surveiller) — **OK**
- **Commandes d'exécution :**
  - Test rapide (S1) : `python -m experiments.banc_essai_7 --sujets 1` (2.4 min)
  - Banc complet (9 sujets, 2 sens) : `python -m experiments.banc_essai_7` (21.2 min sur i5-1135G7)

## 1. Vers le temps réel — Gauche/droite (%), fenêtre 0,5 à 2,5 s

| Étape | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | A→B | B→A | Écart / ligne au-dessus [IC95] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0. Méthode gelée (non causal) | 87.7 | 66.4 | 97.0 | 71.6 | 67.2 | 73.1 | 78.0 | 95.5 | 89.9 | **80.7** | 80.8 | 80.7 | — |
| A1. Découpage maison (non causal) | 87.7 | 66.4 | 97.0 | 71.3 | 67.2 | 73.1 | 78.0 | 95.5 | 89.9 | **80.7** | 80.7 | 80.7 | -0.0 [-0.1 ; +0.0] |
| A2. + Filtre causal (`phase="forward"`) | 85.8 | 64.9 | 96.3 | 72.8 | 66.4 | 71.6 | 76.5 | 95.1 | 90.7 | **80.0** | 80.4 | 79.6 | -0.7 [-1.3 ; +0.1] |
| **A3. + Recentrage sur le flux (8 min)** | **89.2** | **66.8** | **97.0** | **72.8** | **67.2** | **72.0** | **76.9** | **95.5** | **92.2** | **81.1** | **80.7** | **81.4** | **+1.0 [+0.5 ; +1.7]** |

*(A3 vs A2 : 8 sujets en hausse, 1 égal — S4.)*

## 2. Sensibilité à l'instant (réglage A3, fenêtre de 2 s se terminant à `t` s après l'indice)

| Mesure (%) | t=0 | t=0,5 | t=1 | t=1,5 | t=2 | t=2,5 | t=3 | t=3,5 | t=4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gauche/droite juste | 52.2 | 53.5 | 58.9 | 65.5 | 75.1 | **81.1** | 78.6 | 74.6 | 70.8 |
| Détecteur dit « action » | 19.7 | 29.1 | 40.2 | 56.1 | 72.6 | **80.7** | 79.4 | 75.1 | 71.6 |

## 3. Détecteur repos vs action par sujet (%)

| Mesure | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Séparation (AUC) | 95.2 | 71.3 | 96.5 | 89.6 | 76.6 | 81.0 | 99.6 | 86.4 | 87.4 | **87.1** |
| Mains : action détectée (`t=2,5 s`) | 91.0 | 64.2 | 91.4 | 81.7 | 72.8 | 72.0 | 98.1 | 77.2 | 77.6 | **80.7** |
| Avant l'indice : fausses alarmes (`t=0 s`) | 16.8 | 34.3 | 9.0 | 17.5 | 35.1 | 20.9 | 2.2 | 22.8 | 18.7 | **19.7** |
| Pieds/langue : détecté aussi | 17.0 | 76.2 | 29.8 | 61.4 | 55.0 | 56.0 | 23.0 | 30.5 | 23.6 | **41.4** |

## 4. Temps de calcul (Intel Core i5-1135G7, CPU seul)
- **Une décision :** `2.6 ms` (médiane)
- **Mise à jour de la référence riemannienne :** `125 ms` (médiane)

## Verdicts & audit critique
- **Filtre causal (`A2 − A1 = -0.7 pt`, IC95 `[-1.3 ; +0.1]`) :** **acceptable** (seuil `≥ -2 pts`). Adopté comme nouvelle règle.
- **Recentrage sur le flux continu (`A3 − A2 = +1.0 pt`, IC95 `[+0.5 ; +1.7]`, 8/9 en hausse, 1 égal) :** **adopté** (seuil `≥ -2 pts`). Nouvelle baseline causale calée sur l'indice : **81.1 %**.
- **Repos vs action (`AUC = 87.1 %`, IC95 `[81.1 ; 92.8]`) :** **viable comme ingrédient** (seuil `≥ 80 %`), mais **non utilisable tel quel** : les `19.7 %` de fausses alarmes avant l'indice extrapoleraient à ~6 fausses commandes/min avec une décision toutes les 2 s. S2 (`71.3 %`) et S5 (`76.6 %`) restent en retrait.
- **Spécificité aux mains (`+39.3 pts` d'avance sur pieds/langue, IC95 `[+20.5 ; +57.3]`) :** **validée en moyenne** (seuil `≥ 10 pts`), mais pieds/langue déclenchent quand même `41.4 %` du temps, et S2 fait l'inverse (`-12.1 pts`).
- **Réserves majeures avant usage réel :**
  - Les `81.1 %` restent mesurés sur une fenêtre **calée sur l'indice** ; à `t = 2 s` ou `t = 3 s`, la précision baisse (`75.1 %` et `78.6 %`).
  - Le « repos » utilisé ici est une attente devant une croix et l'« action » suit une flèche visuelle (AUC probablement optimiste).
- **Suite :** passage au **banc 8 (pseudo-online)** pour rejouer le signal en continu sans repères et mesurer le taux réel de commandes justes, de fausses commandes/min et le délai.

## Fichiers CSV associés
- `resultats_banc_essai_test7.csv` : résultats complets des 9 sujets (tableaux ci-dessus).
- `resultats_banc_essai_test7_partiel_sujets1.csv` : exécution de contrôle sur S1 seul (reproduit la colonne `S1`).