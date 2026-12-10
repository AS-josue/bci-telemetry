# Banc d'essai 5 — Bandes de fréquences (mu, bêta et banc de filtres)

## Objectif
Évaluer si l'isolation des rythmes moteurs **mu** (8–13 Hz), **bêta** (13–30 Hz) ou leur séparation via un **banc de 3 filtres** (8–13 | 13–20 | 20–30 Hz) surpasse le filtrage large bande actuel (8–32 Hz), en particulier pour les sujets difficiles (S2, S5).

## Protocole & contrôle
- **Méthode fixée (issue des bancs 3 et 4) :** fenêtre 0,5–2,5 s (`X[:, :, 64:320]`), recentrage glissant 30 essais (0 label), `TangentSpace + LR (C=1)`, évaluée dans les deux sens sur 134 essais par sujet.
- **Vérification de reproductibilité :** la ligne A (`8 à 32 Hz`) retrouve exactement **80.8 %** (avant), **80.7 %** (inverse) et **80.7 %** en moyenne des 2 sens (identique à `0,5 à 2,5 s` du banc 4).
- **Commandes d'exécution :**
  - Test rapide (S2) : `python -m experiments.banc_essai_5 --sujets 2`
  - Banc complet (9 sujets, 2 sens) : `python -m experiments.banc_essai_5`

## Synthèse — Moyenne sur les 9 sujets dans les deux sens

| Configuration fréquentielle | Lundi → Mardi (%) | Mardi → Lundi (%) | Moyenne 2 sens (%) |
|---|---:|---:|---:|
| **A. 8 à 32 Hz (actuel)** | **80.8** | **80.7** | **80.7** |
| B. Mu seul (8 à 13 Hz) | 75.1 | 75.5 | **75.3** |
| C. Bêta seul (13 à 30 Hz) | 78.8 | 76.3 | **77.5** |
| D. Banc de 3 bandes (8–13 \| 13–20 \| 20–30 Hz) | 81.6 | 80.0 | **80.8** |

## Détail — Lundi → Mardi (Précision %, 134 essais/sujet)

| Bande | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | Écart vs A | Sujets > A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. 8 à 32 Hz (actuel)** | **90.3** | **62.7** | **98.5** | **72.4** | **67.2** | **73.1** | **78.4** | **95.5** | **88.8** | **80.8** | **0.0** | **—** |
| B. Mu seul (8 à 13 Hz) | 85.8 | 59.7 | 97.8 | 66.4 | 48.5 | 67.9 | 64.9 | 95.5 | 89.6 | **75.1** | -5.6 | 1/9 |
| C. Bêta seul (13 à 30 Hz) | 84.3 | 65.7 | 87.3 | 73.9 | 64.9 | 70.9 | 85.1 | 85.1 | 91.8 | **78.8** | -2.0 | 4/9 |
| D. Banc de 3 bandes | 87.3 | 63.4 | 98.5 | 74.6 | 64.9 | 74.6 | 81.3 | 95.5 | 94.0 | **81.6** | +0.8 | 5/9 |

## Détail — Mardi → Lundi (Précision %, 134 essais/sujet)

| Bande | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | Écart vs A | Sujets > A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. 8 à 32 Hz (actuel)** | **85.1** | **70.1** | **95.5** | **70.9** | **67.2** | **73.1** | **77.6** | **95.5** | **91.0** | **80.7** | **0.0** | **—** |
| B. Mu seul (8 à 13 Hz) | 79.9 | 54.5 | 95.5 | 63.4 | 59.7 | 70.9 | 68.7 | 94.0 | 92.5 | **75.5** | -5.2 | 1/9 |
| C. Bêta seul (13 à 30 Hz) | 80.6 | 60.4 | 88.1 | 69.4 | 66.4 | 73.1 | 78.4 | 84.3 | 85.8 | **76.3** | -4.4 | 1/9 |
| D. Banc de 3 bandes | 84.3 | 61.2 | 95.5 | 75.4 | 65.7 | 75.4 | 76.9 | 95.5 | 90.3 | **80.0** | -0.7 | 2/9 |

## Conclusions & décisions
- **Mu et bêta sont tous deux indispensables :** isoler mu seul coûte -5.4 pts (IC95 : [-8.6 ; -2.4], 8/9 sujets dégradés) ; bêta seul coûte -3.2 pts (p ≈ 0.07, chute forte sur S3 et S8).
- **Le banc de 3 bandes n'apporte aucun gain :** écart moyen de +0.08 pt (IC95 : [-1.4 ; +1.5], p ≈ 0.92) tout en triplant la dimensionnalité (759 variables au lieu de 253 pour 154 essais).
- **Limite persistante :** S2 (66.4 %) et S5 (67.2 % en moyenne des 2 sens) restent sous 70 %, confirmant la nécessité d'un futur indicateur de fiabilité produit.
- **Verdict — configuration de référence gelée :** fenêtre **0,5–2,5 s**, bande **8–32 Hz**, recentrage glissant **30 essais (0 label)**, `TangentSpace + LR (C=1)` → **80.7 %** de moyenne bidirectionnelle. Passage au banc 6 (généralisation nouvel utilisateur).

## Fichiers CSV associés
- `resultats_banc_essai_test5_2_avant.csv` et `resultats_banc_essai_test5_2_inverse.csv` : résultats complets des 9 sujets (tableaux ci-dessus).
- `resultats_banc_essai_test5_1_avant.csv` et `resultats_banc_essai_test5_1_inverse.csv` : exécution de contrôle sur S2 seul (reproduit exactement la colonne `S2`).