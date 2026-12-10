# Banc d'essai 4 — Optimisation de la fenêtre temporelle (précision vs latence)

## Objectif
Déterminer si une fenêtre d'écoute plus courte (1 s, 2 s ou 3 s) maintient la précision de la fenêtre actuelle (0–4 s après l'indice visuel) tout en réduisant la latence plancher du décodeur.

## Protocole & contrôle
- **Méthode fixée (issue du banc 3) :** recentrage glissant 30 essais (0 label) + `TangentSpace + LR (C=1)`, bande 8–32 Hz, évaluée dans les deux sens sur 134 essais par sujet.
- **Vérification de reproductibilité :** la fenêtre `0 à 4 s` retrouve exactement **81.4 %** (avant) et **78.1 %** (inverse), soit la ligne Z2 du banc 3.
- **Commandes d'exécution :**
  - Test rapide (S2) : `python -m experiments.banc_essai_4 --sujets 2`
  - Banc complet (9 sujets, 2 sens) : `python -m experiments.banc_essai_4`

## Synthèse — Moyenne sur les 9 sujets dans les deux sens

| Fenêtre temporelle | Durée | Lundi → Mardi (%) | Mardi → Lundi (%) | Moyenne 2 sens (%) |
|---|---:|---:|---:|---:|
| 0 à 4 s (référence) | 4 s | 81.4 | 78.1 | **79.8** |
| 1 à 4 s | 3 s | 81.1 | 75.8 | **78.4** |
| **0,5 à 2,5 s** | **2 s** | **80.8** | **80.7** | **80.7** |
| 1 à 3 s | 2 s | 80.8 | 77.1 | **78.9** |
| 1,5 à 3,5 s | 2 s | 76.7 | 73.0 | **74.8** |
| 2 à 4 s | 2 s | 72.2 | 69.6 | **70.9** |
| 1 à 2 s | 1 s | 76.3 | 75.6 | **76.0** |

## Détail — Lundi → Mardi (Précision %, 134 essais/sujet)

| Fenêtre | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | Écart vs 0–4 s | Sujets > 0–4 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 à 4 s (actuel, 4 s) | 87.3 | 65.7 | 97.8 | 80.6 | 65.7 | 72.4 | 80.6 | 97.0 | 85.8 | **81.4** | 0.0 | — |
| 1 à 4 s (3 s) | 84.3 | 61.9 | 96.3 | 82.1 | 64.2 | 72.4 | 85.1 | 96.3 | 87.3 | **81.1** | -0.3 | 3/9 |
| **0,5 à 2,5 s (2 s)** | **90.3** | **62.7** | **98.5** | **72.4** | **67.2** | **73.1** | **78.4** | **95.5** | **88.8** | **80.8** | **-0.7** | **5/9** |
| 1 à 3 s (2 s) | 84.3 | 67.9 | 97.0 | 79.1 | 62.7 | 70.1 | 80.6 | 95.5 | 89.6 | **80.8** | -0.7 | 2/9 |
| 1,5 à 3,5 s (2 s) | 85.1 | 56.0 | 94.0 | 76.1 | 61.9 | 67.9 | 79.1 | 91.8 | 78.4 | **76.7** | -4.7 | 0/9 |
| 2 à 4 s (2 s) | 84.3 | 51.5 | 93.3 | 73.1 | 56.7 | 70.1 | 75.4 | 87.3 | 58.2 | **72.2** | -9.2 | 0/9 |
| 1 à 2 s (1 s) | 76.1 | 61.2 | 96.3 | 69.4 | 64.2 | 70.1 | 70.1 | 89.6 | 89.6 | **76.3** | -5.1 | 1/9 |

## Détail — Mardi → Lundi (Précision %, 134 essais/sujet)

| Fenêtre | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | Écart vs 0–4 s | Sujets > 0–4 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 à 4 s (actuel, 4 s) | 80.6 | 61.2 | 95.5 | 77.6 | 54.5 | 81.3 | 79.9 | 94.8 | 77.6 | **78.1** | 0.0 | — |
| 1 à 4 s (3 s) | 79.9 | 56.7 | 95.5 | 79.1 | 54.5 | 75.4 | 75.4 | 94.8 | 70.9 | **75.8** | -2.3 | 1/9 |
| **0,5 à 2,5 s (2 s)** | **85.1** | **70.1** | **95.5** | **70.9** | **67.2** | **73.1** | **77.6** | **95.5** | **91.0** | **80.7** | **+2.6** | **5/9** |
| 1 à 3 s (2 s) | 80.6 | 59.7 | 94.8 | 73.1 | 62.7 | 72.4 | 73.9 | 94.8 | 82.1 | **77.1** | -1.0 | 2/9 |
| 1,5 à 3,5 s (2 s) | 76.9 | 54.5 | 92.5 | 73.9 | 54.5 | 70.9 | 70.1 | 94.0 | 69.4 | **73.0** | -5.1 | 0/9 |
| 2 à 4 s (2 s) | 76.9 | 55.2 | 89.6 | 71.6 | 52.2 | 73.9 | 68.7 | 85.1 | 53.0 | **69.6** | -8.5 | 0/9 |
| 1 à 2 s (1 s) | 72.4 | 66.4 | 91.8 | 73.9 | 67.9 | 65.7 | 70.1 | 85.8 | 86.6 | **75.6** | -2.5 | 3/9 |

## Conclusions & décisions
- **Latence divisée par 2 sans perte détectable :** la fenêtre `0,5 à 2,5 s` (2 s) obtient **80.7 %** en moyenne des 2 sens contre 79.8 % pour 0–4 s (écart +0.95 pt, IC95 : [-2.2 ; +4.1], p ≈ 0.59).
- **Information concentrée en début d'essai :** les fenêtres tardives s'effondrent systématiquement (1,5–3,5 s : -5 pts ; 2–4 s : -9 pts, dégradation sur 9/9 sujets).
- **Limite basse :** une fenêtre de 1 s (`1 à 2 s`) reste exploitable à 76.0 %.
- **Verdict :** adoption de la fenêtre **0,5 à 2,5 s** (`X[:, :, 64:320]`) comme choix produit (estimation optimiste tant que l'asynchrone n'est pas simulé).

## Fichiers CSV associés
- `resultats_banc_essai_test4_2_avant.csv` et `resultats_banc_essai_test4_2_inverse.csv` : résultats complets des 9 sujets (tableaux ci-dessus).
- `resultats_banc_essai_test4_1_avant.csv` et `resultats_banc_essai_test4_1_inverse.csv` : exécution de contrôle sur S2 seul (reproduit exactement la colonne `S2`).