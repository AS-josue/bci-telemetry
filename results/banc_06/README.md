# Banc d'essai 6 — Généralisation nouvel utilisateur (Leave-One-Subject-Out)
> **Note méthodologique (découverte lors de la préparation du banc 7) :** le filtrage passe-bande 8–32 Hz par défaut de MOABB utilisé dans les bancs 1 à 6 est **non causal** (il exploite aussi des échantillons futurs). Les scores de ce banc (`N0 = 73.2 %`, `R = 80.7 %`) restent comparables à ceux des bancs 1–5 mais ne constituent pas encore des performances temps réel. Le coût du passage à un filtre causal est mesuré au banc 7.

## Objectif
Évaluer si la méthode gelée (fenêtre 0,5–2,5 s, 8–32 Hz, recentrage glissant 30 essais sans label, `TangentSpace + LR C=1`) permet de décoder un **utilisateur jamais vu** en entraînant le modèle sur les 8 autres sujets, avec ou sans 10 essais labélisés de calibration.

## Protocole & contrôle
- **Évaluation (LOSO) :** pour chaque sujet cible, entraînement sur les 8 autres sujets (2 sessions chacun, chaque session recentrée sur sa propre moyenne) ; test sur les 2 sessions de la cible (recentrage glissant 30 essais, indices ≥ 10, soit **268 essais par sujet**).
- **Vérification de reproductibilité :** la ligne contrôle `R` (intra-sujet, veille) atteint **80.7 %** en moyenne et reproduit exactement la ligne A du banc 5 pour les 9 sujets.
- **Critères fixés avant résultats :**
  - Viabilité sans calibration : `N0 ≥ 75 %` (viable), `65–75 %` (partiel), `< 65 %` (calibration indispensable).
  - Rétention des 10 labels (`N1`–`N3`) : gain `≥ +3 pts` sur `N0`, `IC95 bootstrap > 0` et `≥ 6/9` sujets améliorés.
- **Commandes d'exécution :**
  - Test rapide (pool réduit 4 sujets) : `python -m experiments.banc_essai_6 --cibles 2 --pool 1 2 3 4`
  - Banc complet (9 sujets) : `python -m experiments.banc_essai_6`

## Résultats — Précision (%) sur les 9 sujets (268 essais/sujet)

| Variante | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne | Écart vs N0 [IC95] | Mieux / Égal / Moins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **N0. Nouvel utilisateur, 0 label** | **83.2** | **56.7** | **94.4** | **70.9** | **56.3** | **65.7** | **65.3** | **89.6** | **76.9** | **73.2** | **0.0** | **—** |
| N1. + 10 essais labélisés (poids 1) | 83.2 | 55.6 | 94.8 | 70.9 | 56.7 | 66.0 | 67.2 | 89.9 | 77.2 | **73.5** | +0.3 [-0.2 ; +0.8] | 6 / 2 / 1 |
| N2. + 10 essais labélisés (poids 20) | 82.8 | 56.0 | 94.8 | 69.8 | 59.3 | 65.3 | 70.1 | 90.7 | 77.6 | **74.0** | +0.8 [-0.3 ; +2.1] | 5 / 0 / 4 |
| N3. + 10 essais labélisés (poids 50) | 82.5 | 57.1 | 94.4 | 68.7 | 61.9 | 64.9 | 69.4 | 91.4 | 78.4 | **74.3** | +1.1 [-0.4 ; +2.7] | 5 / 1 / 3 |
| R. Contrôle : même sujet, veille (test 5, A) | 87.7 | 66.4 | 97.0 | 71.6 | 67.2 | 73.1 | 78.0 | 95.5 | 89.9 | **80.7** | +7.5 [+4.8 ; +10.2] | 9 / 0 / 0 |

## Répartition des utilisateurs et coût du nouvel utilisateur (`R − N0`)

| Palier sur `N0` | Sujets | Coût moyen `R − N0` (min–max) |
|---|---|---|
| ≥ 75 % (viable) | S1, S3, S8, S9 | 2.6 à 13.1 pts (S3: +2.6, S1: +4.5, S8: +6.0, S9: +13.1) |
| 65–75 % (partiel) | S4, S6, S7 | 0.7 à 12.7 pts (S4: +0.7, S6: +7.5, S7: +12.7) |
| < 65 % (échec / proche hasard) | S2 (56.7 %), S5 (56.3 %) | 9.7 et 10.8 pts |

*Coût moyen global du nouvel utilisateur (`R − N0`) : **+7.5 pts** (IC95 : [+4.8 ; +10.2], 9/9 sujets meilleurs avec leur propre modèle).*

## Conclusions & décisions
- **Verdict — zéro calibration partiellement viable :** `N0 = 73.2 %` (IC95 : [65 % ; 82 %], à cheval sur le seuil de 75 %). Utilisable d'emblée pour 4/9 sujets, mais non viable pour S2 et S5 (à peine au-dessus du hasard).
- **10 essais labélisés rejetés :** `N3` (meilleur gain à +1.1 pt, IC95 [-0.4 ; +2.7], 5/9 sujets améliorés) échoue aux trois critères fixés. On reste à **0 label** pour un nouvel utilisateur.
- **Nuances produit :**
  - « Zéro calibration » signifie 0 label, mais les 10 premiers essais (~80 s) restent nécessaires pour amorcer le recentrage.
  - Le contrôle `R` (80.7 %) exige 144 essais étiquetés (~19 min), hors budget produit (≤ 2 min) ; la zone intermédiaire (entre 10 et 144 essais) n'a pas été explorée.
  - Les hyperparamètres ayant été sélectionnés sur ces 9 mêmes sujets et le même matériel, 73.2 % reste probablement optimiste avant validation sur un jeu externe.
- **Suite :** passage au banc 7 (**asynchrone simulé**, fenêtres glissantes + classe « repos » + mesure de latence réelle).

## Fichiers CSV associés
- `resultats_banc_essai_test6_2.csv` : résultats complets des 9 sujets (pool de 8 sujets d'entraînement par cible, tableau ci-dessus).
- `resultats_banc_essai_test6_1.csv` : exécution rapide sur S2 avec pool réduit (`--cibles 2 --pool 1 2 3 4`, entraîné sur 3 autres sujets uniquement : `N0 = 57.8 %`, contrôle `R = 66.4 %`).