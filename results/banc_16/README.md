# Banc d'essai 16 (diagnostic) — Calibration ou méthode ? (BCI IV jeu 1)

## Objectif
Savoir si le détecteur repos/action (`TS+LR`, `8–32 Hz`, `59` canaux) est limité par la calibration ou par la méthode elle-même, en comparant à effectif et recette égaux :
- **`T`** : contrôle (`D0` du banc 13, référence globale de calibration).
- **`K`** : recette R apprise sur la calibration (`cal_cov`, recentrage glissant 8 min).
- **`E`** : même recette R et mêmes effectifs, apprise sur les autres runs de l'évaluation (`ev_cov`, hors tranche) — **diagnostic uniquement, jamais une performance**.
- **`E_tout`** : comme `E` sans égalisation (toutes les fenêtres hors tranche, information hors grille).

## Contrôles (Section 0 — tous OK)
- `--autotest` : `34/34 OK` (`21,3 min`) ; `--sujets` : `131/131` contrôles `OK` (`8,2 min` depuis le cache).
- Parité exacte de `T` avec le banc 13 (`1 052/1 052` valeurs, écart `0,0`).
- Zéro fuite : écart minimal appris/noté `16,5` à `17,5 s` (`E`), `16,0` à `17,5 s` (`E_tout`).
- Effectifs retenus (`action / rien`, aucune réserve) : `a 189/187`, `b 230/188`, `f 216/187`, `g 217/188`.

## Résultats principaux (exploratoire — jeu déjà vu)

| Sujet | `C2` justes % (`T / K / E / E_tout`) | `E − K` | `E − T` | AUC éval. (`T / K / E`) |
|---|---|---:|---:|---|
| a | 22,4 / 10,6 / 34,1 / 29,4 | +23,5 | +11,8 | 0,664 / 0,578 / 0,716 |
| b | 39,1 / 35,2 / 34,8 / 33,9 | −0,4 | −4,3 | 0,854 / 0,854 / 0,867 |
| f | 31,7 / 22,6 / 26,1 / 30,9 | +3,5 | −5,7 | 0,685 / 0,593 / 0,748 |
| g | 23,5 / 21,7 / 32,6 / 24,8 | +10,9 | +9,1 | 0,614 / 0,603 / 0,689 |
| **Moyenne** | **29,2 / 22,5 / 31,9 / 29,7** | **+9,4** | **+2,7** | **0,704 / 0,657 / 0,755** |

## Verdict (grille figée)
- **`PLAFOND DE LA MÉTHODE`** : `Ē = 31,90 % < 35 %` (`E − K ≥ +5` chez `2/4` sujets seulement, `E_tout = 29,74 %`).
- **Réserves** : marge mince (`31,9 %` vs `35 %` pour `≈ ±3 pts` de bruit binomial), manque d'exemples non totalement écarté (`≤ 300` exemples pour `1 770` variables), verrou sur le côté chez `b` (`53 %` juste quand détecté).
- **Décision** : aucune adoption ; **arrêt définitif du réglage de la calibration sur BCI IV-1**. Suite : tester une nouvelle représentation sur jeu neuf (banc 17).

## Fichiers
- `resultats_banc_essai_test16.csv` : métriques complètes (`T`, `K`, `E`, `E_tout`).