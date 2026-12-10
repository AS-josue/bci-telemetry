# Banc d'essai 1 — Audit des baselines causales et plafonds

## Objectif
Établir un cadre d'évaluation reproductible et strictement causal sur les 9 sujets de `BNCI2014_001` (main gauche / main droite, 8–32 Hz, 128 Hz, fenêtre 0–4 s) pour comparer des méthodes d'adaptation simples (MDM vs Espace Tangent + Régression Logistique) sur les mêmes 134 essais de test.

## Protocole
- **Split :** entraînement sur Jour A (`0train`, 144 essais), évaluation sur les 134 derniers essais du Jour B (`1test`, indices ≥ 10). Les 10 premiers essais du Jour B servent uniquement à amorcer le recentrage ou l'ancrage.
- **Plafonds (lignes 8a / 8b) :** validation croisée intra-session sur les 144 essais du Jour B.
- **Commandes d'exécution :**
  - Test rapide (S2) : `python -m experiments.banc_essai_1 --sujets 2`
  - Banc complet (9 sujets) : `python -m experiments.banc_essai_1`

## Résultats — Précision (%) sur les 9 sujets (Lundi → Mardi)

| Méthode | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Brut (MDM) | 82.1 | 55.2 | 82.1 | 69.4 | 50.7 | 66.4 | 51.5 | 97.0 | 88.8 | **71.5** |
| 2. Brut + ancrage (MDM) | 84.3 | 59.7 | 83.6 | 69.4 | 50.0 | 67.9 | 51.5 | 96.3 | 90.3 | **72.6** |
| 3. Recentrage fixe, 0 label (MDM) | 81.3 | 62.7 | 90.3 | 70.1 | 51.5 | 59.0 | 59.0 | 93.3 | 88.8 | **72.9** |
| 4. Recentrage fixe + ancrage (MDM) | 83.6 | 59.0 | 91.0 | 69.4 | 50.7 | 59.0 | 58.2 | 92.5 | 88.1 | **72.4** |
| 5. Recentrage glissant + ancrage (MDM) | 82.8 | 58.2 | 90.3 | 73.9 | 50.0 | 68.7 | 61.9 | 95.5 | 88.1 | **74.4** |
| 6. Non causal / oracle (MDM) | 82.8 | 61.9 | 94.0 | 70.1 | 49.3 | 66.4 | 61.2 | 96.3 | 90.3 | **74.7** |
| **7. Fixe + ancrage, TS+LR** | **90.3** | **67.2** | **97.8** | **78.4** | **59.0** | **67.9** | **79.9** | **96.3** | **80.6** | **79.7** |
| 8a. Plafond Mardi→Mardi (MDM) | 84.7 | 50.0 | 94.5 | 68.7 | 54.2 | 63.2 | 83.3 | 93.1 | 84.0 | **75.1** |
| 8b. Plafond Mardi→Mardi (TS+LR) | 92.3 | 62.5 | 97.2 | 82.6 | 58.3 | 66.0 | 91.6 | 96.5 | 88.2 | **81.7** |

## Conclusions & décisions
- **Le goulot d'étranglement est le classifieur MDM :** même en intra-session, MDM plafonne à 75.1 %, et le recentrage glissant causal (74.4 %) égale déjà la référence non causale (74.7 %).
- **Percée avec Espace Tangent + Régression Logistique (ligne 7) :** passage immédiat à **79.7 %** de moyenne (+5.3 pts face au meilleur MDM causal, 7/9 sujets améliorés).
- **Sujets limites identifiés :** S2, S5 et S6 plafonnent bas même en intra-session (62.5 %, 58.3 %, 66.0 % en CV TS+LR).
- **Verdict :** abandon de MDM comme classifieur principal ; le banc 2 se concentre sur l'optimisation de TS+LR.

## Fichiers CSV associés
- `resultats_banc_essai_test1_2.csv` : résultats complets des 9 sujets (tableau ci-dessus).
- `resultats_banc_essai_test1_1.csv` : exécution de contrôle sur S2 seul (reproduit exactement la colonne `S2`).