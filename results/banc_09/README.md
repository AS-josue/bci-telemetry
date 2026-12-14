# Banc d'essai 9 — Détection et classification multi-instants (pseudo-online)

## Objectif
Vérifier si apprendre le détecteur (`L1`) ou le classifieur gauche/droite (`L2`) sur plusieurs instants (`2,0 / 2,5 / 3,0 s`, pondérés `1/3` chacun), ou moyenner les 3 dernières probabilités de côté sur `1 s` (`L3`), permet d'augmenter les commandes justes en pseudo-online par rapport à la base retenue `L0` (`R1` + côté différé de `1 s`, `43,6 %`).

## Critères figés avant exécution
- **Adoption individuelle (chaque ligne comparée directement à `L0`, non empilée) :**
  - `L1` (détecteur multi-instants) : gain `≥ +5 pts`
  - `L2` (gauche/droite multi-instants) : gain `≥ +3 pts`
  - `L3` (côté moyenné sur 3 décisions) : gain `≥ +3 pts`
  - Conditions communes : **IC95 entièrement positif** (`> 0`) et **au plus `+0,2` commande non voulue/min** en plus.
- **Assemblage `F` (L0 + changements adoptés) :** minimum prototype `≥ 60 %` de justes et `≤ 2,0` fausses/min au repos ; partiel `≥ 40 %` ; sinon insuffisant.

## Contrôles (Section 0 — tous validés)
- **Exécution complète (`python -m experiments.banc_essai_9`, 22.7 min sur i5-1135G7) :**
  - Code neuf à un seul instant (`2,5 s`) vs modèles du Banc 8 : écart `0.0e+00` (seuil `< 1e-6`) — **OK**
  - `C` vs `R1` du Banc 8 (par sujet) : écart max `0.00 pt` (`≤ 0.15`), fausses/min `0.005` (`≤ 0.02`) — **OK**
  - `L0` vs étape 9a (par sujet) : écart max `0.00 pt` (`≤ 0.15`), fausses/min `0.005` (`≤ 0.02`) — **OK**
  - Exécution rapide de contrôle S1 (`--sujets 1`, 2.2 min) : tous les contrôles **OK**.

---

## 1. Résultats globaux (moyenne des 9 sujets, 2 sens)

| Ligne | Justes (%) | Mauvais côté (%) | Détection (%) | Fausses/min repos | Non voulues/min | Pieds/langue (%) | Fiabilité (%) | Délai (s) | Hasard (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C. R1 du banc 8 (immédiat) | 42.54 | 14.18 | 56.72 | 1.38 | 2.36 | 24.05 | 39.51 | 2.22 | 13.01 |
| **L0. Base retenue (R1 + 1 s)** | **43.62** | **13.10** | **56.72** | **1.38** | **2.32** | **24.05** | **39.71** | **3.17** | **13.05** |
| L1. Détecteur multi-instants | 47.26 | 13.56 | 60.82 | 1.56 | 2.58 | 28.71 | 39.05 | 3.17 | 14.33 |
| L2. Côté multi-instants | 44.61 | 12.11 | 56.72 | 1.38 | 2.29 | 24.05 | 40.73 | 3.16 | 13.01 |
| L3. Côté moyenné sur 1 s | 44.15 | 12.56 | 56.72 | 1.38 | 2.30 | 24.05 | 40.73 | 3.19 | 13.00 |

### Écarts appariés contre `L0` (IC95 bootstrap) & verdicts

| Ligne | Justes vs L0 [IC95] | Sujets en hausse | Non voulues/min vs L0 | Seuil idéal `≤ 2/min` (diag.) | Verdict |
|---|---:|---:|---:|---:|---|
| L0 (référence) | — | — | — | 42.8 % | Base |
| L1. Détecteur multi-instants | `+3.6 [+1.9 ; +5.7]` | 9/9 | `+0.26` | 43.2 % (`+0.5 [-0.5 ; +1.3]`) | **Rejeté** (gain `< +5` et erreurs `> +0.2`) |
| L2. Côté multi-instants | `+1.0 [+0.4 ; +1.7]` | 7/9 | `-0.04` | 44.3 % | **Rejeté** (gain `< +3`) |
| L3. Côté moyenné sur 1 s | `+0.5 [-1.1 ; +2.1]` | 6/9 | `-0.02` | 45.0 % | **Rejeté** (IC95 inclut 0, `< +3`) |
| **F = L0 (aucun adopté)** | **43.6 %** | — | **2.32/min** (1.38 repos) | — | **Partiel** (à 16.4 pts du prototype) |

---

## 2. Détail par sujet — Commandes justes (%)

| Ligne | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L0. Retenue (R1 + 1 s) | 50.0 | 4.9 | 69.4 | 56.3 | 22.0 | 31.7 | 76.5 | 30.2 | 51.5 | **43.6** |
| L1. Détecteur multi-instants | 57.1 | 9.0 | 79.1 | 57.8 | 24.6 | 32.5 | 78.4 | 35.1 | 51.9 | **47.3** |
| L2. Côté multi-instants | 51.5 | 4.9 | 69.0 | 57.8 | 25.4 | 32.5 | 76.9 | 30.6 | 53.0 | **44.6** |
| L3. Côté moyenné sur 1 s | 53.7 | 5.2 | 69.8 | 54.9 | 25.7 | 28.7 | 73.5 | 31.7 | 54.1 | **44.2** |

## Audit critique & décision de pivot
- **L1 n'améliore pas la séparation :** il déclenche davantage sur tout (`+4.1 pts` sur les mains mais `+4.7 pts` sur pieds/langue et `+0.26` non voulue/min). À budget d'erreurs égal (`≤ 2/min`, diagnostic a posteriori), le gain s'annule (`+0.5 pt [-0.5 ; +1.3]`).
- **L2** apporte un petit gain réel (`+1.0 pt`) mais trop faible ; **L3** ne tient pas le passage de S1 (`+3.7 pts`) aux 9 sujets (`+0.5 pt`).
- **Combinaison post-hoc non retenue :** `L1 + L2` atteint `48.6 %` (`+5.0 pts`), mais c'est une combinaison parmi 8 non prévue et ses erreurs montent de `+0.21/min` : écartée.
- **Verrou structurel confirmé :** avec une détection à `56.7 %`, même un classifieur gauche/droite parfait à `100 %` resterait sous `60 %`.
- **Pivot validé (Banc 10) :** arrêt de la piste asynchrone pur sur ce pipeline et passage au test du mode **fenêtre d'écoute ouverte par le jeu** (`banc_essai_10a.py` puis `banc_essai_10b.py`, côté lu au déclenchement, acceptation à tort `≤ 20 %`).

## Fichiers CSV associés
- `resultats_banc_essai_test9.csv` : métriques complètes des 9 sujets (toutes les combinaisons `C`, `L0`–`L3` et croisées).
- `resultats_banc_essai_test9_commandes.csv` : journal individuel des `24 238` commandes émises.
- `resultats_banc_essai_test9_partiel_sujets1.csv` / `…_commandes_partiel_sujets1.csv` : exécution de contrôle sur S1 seul (optionnel si conservé en local).