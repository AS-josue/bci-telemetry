# Banc d'essai 2 — Ablation sur TS+LR (labels, recentrage glissant, régularisation, LDA)

## Objectif
Partir du gagnant du banc 1 (ligne A = ligne 7 du banc 1) et modifier **une seule variable à la fois** pour tester l'utilité des 10 essais labélisés, le recentrage glissant, le poids d'ancrage, la régularisation `C` et le remplacement de la régression logistique par LDA.

## Protocole & contrôle
- **Split :** Lundi (`0train`) → Mardi (`1test`), 134 essais de test communs par sujet.
- **Vérification de reproductibilité :** la référence A atteint **79.7 %**, reproduisant à l'identique la ligne 7 du banc 1.
- **Commandes d'exécution :**
  - Test rapide (S2) : `python -m experiments.banc_essai_2 --sujets 2`
  - Banc complet (9 sujets) : `python -m experiments.banc_essai_2`

## Résultats — Précision (%) sur les 9 sujets (Lundi → Mardi)

| Variante | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | Écart vs A | Sujets > A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Référence (fixe + ancrage ×1) | 90.3 | 67.2 | 97.8 | 78.4 | 59.0 | 67.9 | 79.9 | 96.3 | 80.6 | **79.7** | 0.0 | — |
| B. Sans aucun label (fixe) | 90.3 | 67.2 | 97.8 | 78.4 | 60.4 | 67.9 | 79.9 | 97.0 | 80.6 | **79.9** | +0.2 | 2/9 |
| **C. Glissant + ancrage ×1** | **88.1** | **68.7** | **97.8** | **80.6** | **65.7** | **73.1** | **80.6** | **97.0** | **85.8** | **81.9** | **+2.2** | **7/9** |
| D. Fixe + ancrage ×5 | 91.8 | 63.4 | 97.8 | 76.9 | 60.4 | 68.7 | 84.3 | 97.0 | 82.1 | **80.3** | +0.6 | 6/9 |
| E. Fixe + ancrage ×15 | 91.0 | 61.9 | 97.8 | 76.9 | 59.7 | 68.7 | 85.1 | 97.0 | 84.3 | **80.3** | +0.6 | 6/9 |
| F. Glissant + ancrage ×5 | 88.1 | 66.4 | 96.3 | 77.6 | 59.7 | 70.9 | 82.1 | 95.5 | 86.6 | **80.3** | +0.7 | 4/9 |
| G. Frein fort (C=0.1) | 88.1 | 61.2 | 97.8 | 75.4 | 59.0 | 64.9 | 70.9 | 96.3 | 88.1 | **77.9** | -1.7 | 1/9 |
| H. Frein faible (C=10) | 88.8 | 64.2 | 97.8 | 76.1 | 59.7 | 65.7 | 81.3 | 96.3 | 75.4 | **78.4** | -1.3 | 2/9 |
| I. LDA au lieu de LR | 87.3 | 64.2 | 97.0 | 73.9 | 62.7 | 71.6 | 74.6 | 95.5 | 82.8 | **78.9** | -0.8 | 3/9 |

## Conclusions & décisions
- **Le recentrage glissant est le principal levier :** la ligne C atteint **81.9 %** (+2.2 pts, 7/9 sujets améliorés). À recentrage égal, TS+LR bat MDM de +7.5 pts (IC95 : [+3.6 ; +11.7], 8/9 sujets, p ≈ 0.009).
- **Les labels semblent superflus :** sans aucun label (ligne B), le score (79.9 %) est équivalent à la référence (79.7 %, identique sur 7/9 sujets). Pondérer l'ancrage (×5, ×15) crée des effets contradictoires (gain sur S7/S9, perte jusqu'à -5.2 pts sur S2).
- **Réglages écartés :** `C=0.1` (-1.7 pt), `C=10` (-1.3 pt) et LDA (-0.8 pt) dégradent la moyenne.
- **Verdict :** conservation de `LR (C=1)` ; le banc 3 teste le recentrage glissant **sans aucun label**, la taille de fenêtre et la robustesse dans le sens inverse (Mardi → Lundi).

## Fichiers CSV associés
- `resultats_banc_essai_test2_2.csv` : résultats complets des 9 sujets (tableau ci-dessus).
- `resultats_banc_essai_test2_1.csv` : exécution de contrôle sur S2 seul (reproduit exactement la colonne `S2`).