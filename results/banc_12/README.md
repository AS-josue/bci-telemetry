# Banc d'essai 12 — Ajout du vrai repos dans la classe « rien » de D0

## Objectif
Suite au Banc 11 (où `D0`, entraîné uniquement sur le « pré-indice » contre « action », ne refusait pas mieux le vrai repos que pieds/langue), tester si **ajouter le vrai repos de la session d'entraînement** dans la classe « rien » de `D0` permet de mieux refuser le repos d'un autre jour sans laisser passer davantage de pieds/langue.

- **Variable unique :** classe « rien » = pré-indice + fenêtres de vrai repos de 2 s sans recouvrement, toutes conditions mêlées, plafonnées à `n_rien` (`≤ 50 %` de la classe « rien », sous-échantillon régulier sans hasard).
- **Anti-fuite :** validation croisée en `4` tranches consécutives par run avec bande de garde de `2,0 s` ; seuil réglé hors tranche (cible `15 %`), modèle final entraîné sur tout le repos d'entraînement.
- **Noms corrigés des runs 2a :** `ouverts` = yeux fermés, `fermes` = yeux ouverts, `mouvements` = mouvements des yeux.

## Contrôles (Section 0 — tous OK)
- Structure des 18 `.mat` valide, couverture `18/18`, reproduction de `D0`/côté (`0,0e+00`), du repos préparé (`4,7e-16`), de `seuil_appris` (`0,0e+00`) et du Banc 11 (`S_repos`, `CS20`, `S_L0` dans les tolérances).
- Garde temporelle minimale vérifiée paire par paire : `2,00 s` dans 17 cellules, `3,00 s` sur `S4 T` (`≥ 2,0 s` partout) ; `min ≥ 6` blocs par tranche et par run ; `n_rien = 144`, repos ajouté `38 à 144` (`20,9 à 50,0 % ≤ 50 %`) ; acceptation hors tranche `12,0 à 15,0 %`.
- Durée totale : `31,9 min` (9 sujets, déterminisme confirmé contre `--sujets 1`).

---

## 1. Verdict sur les critères figés (9 sujets, IC95 bootstrap 100 000 tirages)

| Critère figé | Résultat | IC95 | Seuil | Verdict |
|---|---:|---|---|---|
| **Gain de justes** (`R_repos − S_repos`) | **+26,4 pts** | `[+15,6 ; +37,0]`, 9/9 | `≥ +5` et IC bas `> 0` | **OUI** |
| **Repos accepté** (`R_repos`) | **27,4 %** | `[13,2 ; 45,9]` | `≤ 20 %` | **NON** (`19,6 %` sans S2) |
| **Pieds+langue acceptés** (`R_repos`) | **50,6 %** | `[36,5 ; 65,5]` | `≤ 20 %` | **NON** (net, `0/9` sujet) |
| **Justes du nouveau D0** (`R_repos`) | **69,0 %** | `[61,6 ; 76,9]` | Prototype `≥ 60 %` | Garde-fous NON → **pas de prototype** |

> **Verdict final : NON ADOPTÉ.** La piste « mieux refuser » est **close définitivement sur BCI IV 2a**. La référence en fenêtre d'écoute reste **`D0` du Banc 10 (`47,0 %` de justes, partiel)**.

---

## 2. Comparaison `R_repos` vs contrôle `S_repos`

| Mesure (moyenne des 9 sujets) | `S_repos` (contrôle B11) | `R_repos` (nouveau) | Écart `[IC95]` |
|---|---:|---:|---|
| Justes (%) | 42,6 | **69,0** | `+26,4 [+15,6 ; +37,0]` (9/9) |
| Mauvais côté (%) | 9,2 | 17,9 | `+8,7 [+3,2 ; +14,9]` (9/9) |
| Sans réponse (%) | 48,2 | 13,1 | `-35,1 [-51,3 ; -19,5]` |
| Acceptation pieds (%) | 21,9 | 57,5 | `+35,5 [+21,7 ; +50,3]` (9/9) |
| Acceptation langue (%) | 11,5 | 43,8 | `+32,2 [+16,4 ; +49,5]` (9/9) |
| Acceptation pieds+langue (%) | 16,7 | **50,6** | `+33,9 [+19,2 ; +49,9]` (9/9) |
| Repos accepté — tout (%) | 12,1 | **27,4** | `+15,4 [+2,5 ; +30,9]` (6/9) |
| Repos accepté — yeux fermés (%) | 13,6 | 22,2 | `+8,6 [-0,5 ; +17,7]` |
| Repos accepté — yeux ouverts (%) | 11,6 | 32,1 | `+20,6 [+5,7 ; +39,6]` |
| Repos accepté — mouvements (%) | 12,6 | 30,9 | `+18,3 [+2,4 ; +37,5]` |
| Seuil moyen | 0,78 | 0,45 | `-0,33` |

*(Par sens : `A→B` justes `41,0 → 66,9 %` ; `B→A` `44,2 → 71,1 %`. Quand une commande part, elle est juste `82,2 %` pour `S_repos` contre `79,4 %` pour `R_repos`.)*

### Détail par sujet (`S_repos → R_repos`)

| Sujet | Justes (%) | Repos accepté (%) | Pieds+langue (%) | Seuil |
|---|---:|---:|---:|---:|
| S1 | 43,3 → 78,0 | 16,8 → 23,3 | 1,4 → 28,2 | 0,90 → 0,52 |
| S2 | 11,6 → 59,0 | 24,8 → 90,4 | 20,6 → 85,8 | 0,83 → 0,29 |
| S3 | 85,4 → 92,2 | 5,8 → 5,8 | 31,9 → 58,9 | 0,57 → 0,28 |
| S4 | 42,2 → 51,9 | 12,9 → 8,9 | 29,9 → 36,5 | 0,79 → 0,69 |
| S5 | 20,1 → 62,3 | 7,9 → 44,6 | 12,4 → 74,8 | 0,80 → 0,46 |
| S6 | 11,9 → 58,2 | 9,2 → 36,3 | 7,0 → 76,8 | 0,91 → 0,46 |
| S7 | 70,5 → 72,8 | 11,4 → 6,7 | 18,8 → 29,1 | 0,63 → 0,30 |
| S8 | 49,6 → 77,6 | 9,7 → 15,1 | 15,6 → 38,7 | 0,79 → 0,57 |
| S9 | 48,5 → 69,0 | 9,9 → 15,7 | 12,7 → 26,4 | 0,79 → 0,48 |
| **Moyenne** | **42,6 → 69,0** | **12,1 → 27,4** | **16,7 → 50,6** | **0,78 → 0,45** |

*(Robustesse : gain de justes entre `+23,8` et `+29,4` sans un sujet ; pieds+langue entre `46,2` et `53,6 %`, et encore `36,3 %` sans S2, S5 et S6 réunis ; aucun sujet sous `20 %` sur pieds+langue, min `26,4 %` sur S9. S2 est un artefact de seuil en `A→B` : seuil `0,14`, `95,2 %` repos et `97,2 %` pieds+langue acceptés.)*

---

## 3. Courbes après coup (diagnostic) & flux libre (information)

### Courbe de compromis sur vrai repos (seuil idéal après coup)

| Repos permis | `≤ 5 %` | `≤ 10 %` | `≤ 13 %` | `≤ 20 %` | `≤ 25 %` | `≤ 30 %` | `≤ 40 %` | `≤ 50 %` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Justes ancien `CS` (%) | 32,9 | 40,8 | 44,4 | 51,9 | 56,3 | 60,7 | 66,1 | 69,7 |
| Justes nouveau `CR` (%) | 46,2 | 56,4 | 59,2 | **65,5** | 69,0 | 70,3 | 72,6 | 74,5 |
| Pieds+langue ancien (%) | 9,9 | 15,8 | 21,8 | 28,8 | 33,6 | 38,4 | 48,5 | 54,7 |
| Pieds+langue nouveau (%) | 21,0 | 31,0 | 34,7 | 46,5 | 51,5 | 53,5 | 61,5 | 66,7 |

### Flux libre sur vrai repos (information, non jugé)

| Configuration | Tout le repos (FA/min) | Yeux fermés | Yeux ouverts | Mouvements | Cellules `> 2,0` |
|---|---:|---:|---:|---:|---:|
| `S_L0` (ancien, seuil B9 — contrôle) | `2,46 [1,72 ; 3,16]` | 2,56 | 2,20 | 2,60 | 11/18 |
| `S_flux` (ancien, seuil repos `≤ 1,0/min`) | `0,76 [0,59 ; 0,93]` | 1,00 | 0,76 | 0,84 | 0/18 |
| `R_flux` (nouveau, seuil repos `≤ 1,0/min`) | `2,69 [1,09 ; 4,90]` | 2,56 | 3,30 | 2,80 | 7/18 |

---

## Ce que le Banc 12 établit
1. **Gain réel à moitié seulement :** sur les `+26,4 pts` de justes, environ `+12,9 pts` viennent d'un meilleur classement repos vs mains (`+13,5 [+7,1 ; +20,4]` à `≤ 20 %` sur la courbe idéale, `9/9`) et `+13,5 pts` d'un simple glissement de seuil (`12,1 → 27,4 %` de repos accepté).
2. **Non-transfert du seuil inter-jours :** le nouveau `D0` reconnaît trop bien le repos de son propre jour malgré la garde de `2 s`, faisant chuter le seuil hors tranche (`0,45` vs `0,78`) qui laisse ensuite passer le repos d'un autre jour (`14,4 → 27,4 %`).
3. **Verrou structurel identifié :** à justes égal, pieds+langue n'est pas mieux refusé (`-1,2` à `+1,3 pt`). Sur 2a, `pieds+langue ≤ 20 %` plafonne les justes à `≈ 43–46 %`, et `≥ 60 %` de justes impose `≈ 36–38 %` de pieds+langue. Le verrou est la séparation **mains contre pieds/langue**, pas repos contre action.
4. **Flux libre :** `R_flux` (`2,69` FA/min) ne repasse pas sous `2,0` ; `L0` reste **insuffisant** sur vrai repos. L'observation sur `S_flux` (`0,76` FA/min, justes non mesurés à ce seuil plus élevé de `0,92`) est hors critères et réservée à une éventuelle vérification sur jeu nouveau.

## Suite
1. Refactoring `src/bench_utils.py` (briser la chaîne d'imports des bancs 7–12 et rendre les utilitaires agnostiques au nombre de canaux).
2. Protocole du Banc 13 sur le **jeu 1 de BCI IV** (flux continu, pauses variables, 4 sujets réels).

## Fichiers CSV associés
- `resultats_banc_essai_test12.csv` : métriques complètes (`S_repos`, `R_repos`, `CS5..100`, `CR5..100`, `S_L0`, `S_flux`, `R_flux`).