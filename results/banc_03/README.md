# Banc d'essai 3 — Validation bidirectionnelle sans label et taille de fenêtre de recentrage

## Objectif
Vérifier trois points sans modifier le classifieur (`TS+LR`, `C=1`) :
1. Peut-on supprimer totalement les 10 essais labélisés (adaptation 100 % non supervisée) ?
2. Quelle longueur de fenêtre glissante (10, 20, 30, 60 essais ou cumulatif) est optimale ?
3. Le gain du recentrage glissant tient-il dans le sens inverse (**Mardi → Lundi**), qui n'a jamais servi à choisir les réglages ?

## Protocole & contrôle
- **Split :** bidirectionnel — Lundi → Mardi (`avant`) et Mardi → Lundi (`inverse`), 134 essais de test communs par sujet.
- **Vérification de reproductibilité :** en sens avant, Z0 (79.7 %) et Z1 (81.9 %) reproduisent à l'identique les lignes A et C du banc 2.
- **Commandes d'exécution :**
  - Test rapide (S2) : `python -m experiments.banc_essai_3 --sujets 2`
  - Banc complet (9 sujets, 2 sens) : `python -m experiments.banc_essai_3`

## Résultats — Lundi → Mardi (Précision %, 134 essais/sujet)

| Variante | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | Écart vs Z0 | Sujets > Z0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Z0. Réf. A (fixe + ancrage) | 90.3 | 67.2 | 97.8 | 78.4 | 59.0 | 67.9 | 79.9 | 96.3 | 80.6 | **79.7** | 0.0 | — |
| Z1. Glissant 30 + ancrage (=C) | 88.1 | 68.7 | 97.8 | 80.6 | 65.7 | 73.1 | 80.6 | 97.0 | 85.8 | **81.9** | +2.2 | 7/9 |
| **Z2. Glissant 30, SANS label** | **87.3** | **65.7** | **97.8** | **80.6** | **65.7** | **72.4** | **80.6** | **97.0** | **85.8** | **81.4** | **+1.7** | **6/9** |
| Z3. Glissant 10, SANS label | 85.8 | 62.7 | 94.8 | 80.6 | 63.4 | 70.1 | 80.6 | 93.3 | 85.1 | **79.6** | -0.1 | 5/9 |
| Z4. Glissant 20, SANS label | 90.3 | 64.2 | 96.3 | 81.3 | 65.7 | 71.6 | 82.8 | 97.8 | 84.3 | **81.6** | +1.9 | 6/9 |
| Z5. Glissant 60, SANS label | 90.3 | 66.4 | 97.8 | 82.8 | 65.7 | 72.4 | 79.9 | 97.0 | 86.6 | **82.1** | +2.4 | 5/9 |
| Z6. Cumulatif, SANS label | 88.1 | 65.7 | 97.8 | 82.8 | 61.2 | 73.1 | 79.1 | 97.0 | 84.3 | **81.0** | +1.3 | 5/9 |

*Équilibre des 10 premiers essais (`left_hand` / 10, idéal = 5) :* S1: 4 · S2: 4 · S3: 4 · S4: 5 · S5: 4 · S6: 4 · S7: 4 · S8: 4 · S9: 4.

## Résultats — Mardi → Lundi (contrôle de robustesse, 134 essais/sujet)

| Variante | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | Écart vs Z0 | Sujets > Z0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Z0. Réf. A (fixe + ancrage) | 79.9 | 59.0 | 94.8 | 76.9 | 57.5 | 74.6 | 67.2 | 93.3 | 72.4 | **75.0** | 0.0 | — |
| Z1. Glissant 30 + ancrage (=C) | 79.9 | 60.4 | 95.5 | 78.4 | 56.0 | 78.4 | 79.1 | 94.0 | 79.9 | **77.9** | +2.9 | 7/9 |
| **Z2. Glissant 30, SANS label** | **80.6** | **61.2** | **95.5** | **77.6** | **54.5** | **81.3** | **79.9** | **94.8** | **77.6** | **78.1** | **+3.1** | **8/9** |
| Z3. Glissant 10, SANS label | 79.9 | 62.7 | 95.5 | 76.9 | 56.7 | 80.6 | 81.3 | 95.5 | 79.9 | **78.8** | +3.7 | 6/9 |
| Z4. Glissant 20, SANS label | 83.6 | 59.7 | 96.3 | 76.9 | 52.2 | 82.8 | 79.9 | 95.5 | 79.1 | **78.4** | +3.4 | 7/9 |
| Z5. Glissant 60, SANS label | 85.8 | 61.2 | 95.5 | 76.9 | 56.0 | 81.3 | 79.1 | 96.3 | 77.6 | **78.9** | +3.8 | 7/9 |
| Z6. Cumulatif, SANS label | 85.8 | 61.2 | 95.5 | 76.9 | 56.7 | 80.6 | 77.6 | 95.5 | 75.4 | **78.4** | +3.3 | 7/9 |

*Équilibre des 10 premiers essais (`left_hand` / 10, idéal = 5) :* S1: 5 · S2: 4 · S3: 4 · S4: 6 · S5: 4 · S6: 5 · S7: 4 · S8: 4 · S9: 5.

## Conclusions & décisions
- **Adaptation 100 % non supervisée validée :** Z2 (sans label : 81.4 % / 78.1 %) égale Z1 (avec 10 labels : 81.9 % / 77.9 %). L'hypothèse d'un déséquilibre de classes dans les 10 premiers essais est réfutée (4 à 6 `left_hand` sur 10 pour tous les sujets).
- **Robustesse bidirectionnelle confirmée :** le recentrage glissant gagne +1.7 pt en sens avant et +3.1 pts en sens inverse (8/9 sujets améliorés).
- **Taille de fenêtre :** les fenêtres de 20, 30 et 60 essais donnent des moyennes quasi identiques (80.0 %, 79.8 %, 80.5 % sur les 2 sens). La fenêtre de 10 essais décroche en sens avant (-1.8 pt, p ≈ 0.004) ; le cumulatif n'apporte rien.
- **Verdict — méthode d'adaptation gelée :** recentrage glissant sur **30 essais, 0 label**, suivi de `TangentSpace + LogisticRegression (C=1)`. Moyenne des 2 sens : **79.8 %**.

## Fichiers CSV associés
- `resultats_banc_essai_test3_2_avant.csv` et `resultats_banc_essai_test3_2_inverse.csv` : résultats complets des 9 sujets (tableaux ci-dessus).
- `resultats_banc_essai_test3_1_avant.csv` et `resultats_banc_essai_test3_1_inverse.csv` : exécution de contrôle sur S2 seul (reproduit exactement la colonne `S2`).