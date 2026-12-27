# Banc d'essai 17 — Nouvelle représentation repos / imagerie (PhysioNet EEGMMIDB)

## Objectif
Vérifier sur un jeu jamais vu (`PhysioNet EEGMMIDB`, `109` personnes, `64` électrodes, `160 Hz`) si une représentation courte fondée sur la physiologie (`N`) sépare mieux le repos de l'imagerie motrice que la représentation actuelle (`R`), à fenêtres d'apprentissage et instants de notation identiques :
- **`R`** (référence) : `64` électrodes, passe-bande causal `8–32 Hz`, covariance (Ledoit-Wolf), recentrage riemannien glissant causal (`8 min`), espace tangent + régression logistique (`C = 1`, `2 080` variables) — recette exacte de la ligne `K` du banc 16.
- **`N`** (candidate) : `13` électrodes motrices (`FC3, FC1, FCz, FC2, FC4, C3, C1, C2, C4, CP3, CP1, CPz, CP2` ; `Cz` écartée par le protocole pour ne pas mélanger mains et pieds via son Laplacien), filtre Laplacien local (`4` voisines), log-puissance causale en `mu` (`8–12 Hz`) et `bêta` (`13–30 Hz`), centrage causal par moyenne glissante (`8 min`) + régression logistique (`C = 1`, `26` variables).
- **Découpage** : apprentissage sur les runs d'imagerie `4, 6, 8, 10` (fenêtres de `2 s` sans recouvrement, marges `0,5 s` en action et `1,0 s` en repos) ; notation sur les runs `12` (poings gauche/droite) et `14` (deux poings / deux pieds), décisions toutes les `0,5 s` ; run `1` (repos continu yeux ouverts) mesuré en information.
- **Population retenue** : `104 / 109` personnes ; `5` écartées par règle figée avant tout décodage (`S088, S092, S100` : `128 Hz` au lieu de `160 Hz`, plus durées/effectifs anormaux sur `S088, S092` ; `S104` : signal plat `1,4 s` au run 4 ; `S089` : imagerie présente dans le run 1).

## Contrôles (Section 0 — tous OK)
- `--autotest` : `52/52 OK` (`12,6 min`, empreintes SHA-256 du code conformes, reproductibilité `--jobs 2` à `6,7e-16`).
- `--fichiers` : `9/9 OK` (`0,9 min`, liste écartée `[88, 89, 92, 100, 104]` conforme à l'inventaire ; `1 976` comptes et `728` durées identiques).
- `--parite` : `13/13 OK` (`PARITÉ OK`, ligne `K` du banc 16 retrouvée à `1e-9` près sur `a, b, f, g` ; chaîne depuis le signal brut sur `b` à `0,0e+00` du cache).
- `--sujets --jobs 4` : `27/27 OK` (`11/11` étape A + `16/16` étape B, `59,5 min` sur i5, `104/104` sujets calculés, `0` `NaN`).
- Coupe des fins figées (D8) : `263/728` fichiers rognés (dont `101` run 1, au plus `0,90 s`) ; palier de fin résiduel max `0,056 s` (`< 0,2 s`) ; **0 fenêtre perdue** en apprentissage (`58` action / `57` rien) comme en notation (`102` action / `72–78` rien) ; `7` paliers internes `< 0,7 s` tolérés par la règle.
- Intégrité et garde-fous : `0` recours au plancher de variance ; séparation stricte apprentissage (runs `4–10`, sans recouvrement) / notation (runs `12, 14`) ; étiquettes vérifiées échantillon par échantillon ; contrôle négatif (étiquettes mélangées) centré sur le hasard (`AUC R = 0,488`, `AUC N = 0,491`).

## Résultats principaux (`n = 104`, AUC repos contre imagerie, runs 12 et 14)

| Mesure | Moyenne | Médiane | Min | Max | Sujets `≥ 0,75` | Sujets `< 0,50` |
|---|---:|---:|---:|---:|---:|---:|
| **`AUC R`** | **0,830** | 0,843 | 0,522 | 0,991 | 80 / 104 | 0 / 104 |
| **`AUC N`** | **0,710** | 0,725 | 0,375 | 0,950 | 44 / 104 | 6 / 104 (`11, 39, 47, 66, 67, 95`) |
| **`d = N − R`** | **−0,1194** | −0,098 | −0,383 | +0,049 | — | — |

### Grille de verdict figée (4 conditions exigées)

| Critère figé | Exigé | Mesuré | Statut |
|---|---|---|---:|
| Moyenne de `d = AUC(N) − AUC(R)` | `≥ +0,05` | **−0,1194** | NON |
| Bas de l'IC95 bootstrap de `d` (`100 000` tirages, graine `0`) | `> 0` | **[−0,1386 ; −0,1004]** | NON |
| Personnes avec `d > 0` | `≥ 70 / 104` | **9 / 104** (`0 / 104` à `≥ +0,05`) | NON |
| Moyenne de `AUC(N)` | `≥ 0,75` | **0,7102** | NON |

## Mesures d'information et diagnostic (jamais jugées)

| Mesure (moyenne sur `104` personnes) | `R` | `N` | `N − R` |
|---|---:|---:|---:|
| AUC sans marge de repos à la notation (`marge 0`) | 0,828 | 0,706 | −0,122 |
| AUC repos contre imagerie des **mains** | 0,834 | 0,713 | −0,121 |
| AUC repos contre imagerie des **pieds** | 0,817 | 0,701 | −0,116 |
| Détection `%` à `≤ 2` fausses/min (seuil après coup, `≈ 36 s` repos/sujet) | 27,2 % | 19,0 % | −8,1 pts |
| Commandes/min sur le run 1 (repos continu), au même seuil (médiane) | 3,51 (`1,56`) | 3,16 (`1,56`) | −0,34 |

### Analyse diagnostique
- **Perte nette et généralisée de `N`** : `74/104` personnes perdent au moins `0,05` d'AUC (dont `21` perdent `≥ 0,20`), et la perte touche tous les quartiles de `AUC(R)` du plus faible au plus fort (`d` moyen = `−0,079 / −0,133 / −0,135 / −0,130`).
- **L'absence de `Cz` n'explique pas l'échec** : `N` perd autant sur les mains (`−0,121`) que sur les pieds (`−0,116` ; écart pieds − mains `IC95 [−0,020 ; +0,029]`).
- **Effondrement attendu de `R` non observé** : malgré `≈ 57` exemples par classe pour `2 080` variables, `R` ne s'est pas effondrée (`0,830`).
- **Limites d'interprétation** :
  - `N` modifiait plusieurs ingrédients à la fois (montage `13` vs `64`, Laplacien, bandes `mu`/`bêta`, log-puissances sans covariances croisées, centrage euclidien) : c'est le lot complet qui est rejeté, sans isoler l'ingrédient responsable.
  - Le `0,830` de `R` n'est **pas** un niveau de produit : sur PhysioNet, la cible visuelle n'est affichée que pendant la tâche (biais visuel/oculaire possible capté par les `64` électrodes de `R`, hypothèse non mesurée). Même avec cette AUC élevée, la détection après coup à `≤ 2` fausses/min plafonne à `27,2 %` (`38,5 %` même chez les `11` sujets à `AUC R ≥ 0,95`), et le même seuil produit en moyenne `3,51` commandes/min sur le repos continu du run 1.

## Verdict et décisions (2026-12-27)
- **`NON RÉUSSI` (`0/4` conditions).**
- **Clôture définitive de la piste en flux libre** (détection repos / action sans fenêtre d'écoute).
- **Lee2019 non téléchargé** (reste un jeu jamais vu).
- **Suite** : pivot produit vers le **prototype en fenêtre d'écoute** (étape 1 : rejeu causal sur BCI IV 2a à parité exacte avec `D0` du banc 10, `47,0 %` de justes / `17,0 %` d'acceptation à tort ; étape 2 : mesure du cas jamais testé « fenêtre ouverte, le joueur ne fait rien » sur jeu jamais vu).

## Fichiers
- `inventaire_sujets.csv` : inventaire et statuts des `109` personnes (SHA-256 normalisé : `956306e9afe41d47460da09a45cf9eef2508e9dff2c1a218a756258ece2a9f8b`).
- `inventaire_runs.csv` : inventaire détaillé des `763` fichiers bruts (SHA-256 normalisé : `e7fe2f61ff68b0b64a29cc963a737218ea1a5e1aa6e8d367aa3dfe147bf7eed2`).
- `resultats_banc_essai_test17.csv` : métriques complètes pour les `104` personnes retenues (SHA-256 normalisé : `d9c820775c754f2872856e24dbd44686686bf949bcce9f7089d2fc5fdf159d5c`).
- Hors suivi Git (locaux) : `parite.json`, `sujets/Sxxx.npz`.