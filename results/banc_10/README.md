# Banc d'essai 10 (10a + 10b) — Fenêtre d'écoute ouverte par le jeu et refus appris

## Objectif
Suite à l'arrêt de la piste multi-instants en asynchrone pur (Banc 9, `43.6 %`), évaluer le pivot vers une **fenêtre d'écoute ouverte par le jeu** (`[t0 + 2 ; t0 + 3 s]`, 2 à 3 décisions, côté lu au déclenchement, une commande au plus) :
- **Étape 10a (`banc_essai_10a.py`) :** relecture des flux du Banc 9 sans réentraîner — jusqu'où peut-on monter avec le détecteur actuel `D0` à `≤ 20 %` d'acceptation à tort (essais pieds/langue) ?
- **Étape 10b (`banc_essai_10b.py`) :** test croisé d'un détecteur `D1` qui apprend à refuser une autre pensée (*pieds*, testé sur *langue* jamais vue, puis l'inverse) avec un seuil appris en session d'entraînement (cible `15 %`, `REGLE_JUGEE = "testee"`).

## Critères figés avant exécution
- **Niveau global :** prototype `≥ 60 %` de justes, partiel `≥ 40 %` ; dans les deux cas, acceptation à tort `≤ 20 %` (visé `13 %`).
- **Passage 10a → 10b :** si `F2` (seuil idéal a posteriori, diagnostic uniquement) `< 60 %` à `≤ 20 %`, passage à `10b` ; sinon `D0` de `10b` sert de confirmation avec seuil appris.
- **Adoption de `D1` :** gain `≥ +5 pts` sur les justes, **IC95 > 0**, et acceptation à tort `≤ +2 pts`.

## Contrôles (Section 0 — tous validés)
- **Étape 10a (`< 1 min`) :**
  - Commandes de `L0` différentes du journal du Banc 9 : `0` — **OK**
  - `L0` rejouée par sujet : écart max `0.00 pt` (`≤ 0.15`), fausses/min `0.000` (`≤ 0.02`) — **OK**
  - Décisions par fenêtre : `2` à `3` ; fenêtres « main » par session : `134` — **OK**
- **Étape 10b (`18.7 min` complet sur i5-1135G7 ; contrôle S1 `2.3 min`) :**
  - `D0` et côté vs modèles du Banc 9 : écart `0.0e+00` (`< 1e-6`) — **OK**
  - `D0` au seuil idéal vs `F2` de `10a` : écart max `0.00 pt` (`≤ 0.15`) — **OK**
  - Acceptation maximale à l'apprentissage du seuil : `14.5 %` (`≤ 15 %`) ; `72` exemples ajoutés à `D1` par pli — **OK**

---

## 1. Résultats 10a — Fenêtre d'écoute sans réentraînement (moyenne des 9 sujets)

| Ligne | Justes (%) | Mauvais côté (%) | Sans réponse (%) | Acceptation à tort (%) | Délai (s) | Hasard (%) |
|---|---:|---:|---:|---:|---:|---:|
| B0. Fenêtre sans détecteur (borne) | 79.4 | 20.6 | 0.0 | 100.0 | 2.3 | 50.0 |
| F0. Fenêtre, seuil L0, côté +1 s | 36.0 | 9.5 | 54.5 | 13.0 | 3.3 | 22.7 |
| F1. Fenêtre, seuil L0, immédiat | 36.6 | 8.9 | 54.5 | 13.0 | 2.4 | 22.7 |
| **F2. Fenêtre, seuil idéal `≤ 20 %` (jugée)** | **50.4** | **10.7** | **38.9** | **18.7** | **2.3** | **30.6** |
| F2+. Fenêtre, seuil idéal `≤ 20 %`, +1 s | 49.0 | 12.0 | 38.9 | 18.7 | 3.3 | 30.5 |

- **Écarts appariés :** `F1 − F0 = +0.6 [-0.5 ; +1.6]` (6/9) ; `F2+ − F2 = -1.4 [-2.8 ; +0.1]` (3/9) ; coût du refus `B0 − F2 = 28.9 pts [17.3 ; 40.0]` (9/9).
- **Courbe de compromis 10a (immédiat, seuil a posteriori) :**

| Acceptation permise | `≤ 5 %` | `≤ 10 %` | `≤ 13 %` | `≤ 20 %` | `≤ 25 %` | `≤ 30 %` | `≤ 40 %` | `≤ 50 %` | `≤ 100 %` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Justes (%) | 30.1 | 38.7 | 42.5 | **50.4** | 53.4 | 55.9 | 62.9 | 67.0 | 79.6 |

*(Atteindre `60 %` de justes demande ≈ `36 %` d'acceptation à tort ; verdict 10a : sous `60 %` même au seuil idéal → passage à `10b`.)*

---

## 2. Résultats 10b — Détecteur qui apprend à refuser (moyenne 2 plis × 2 sens × 9 sujets)

| Ligne | Justes (%) | Mauvais côté (%) | Sans réponse (%) | Accept. à tort (%) | Accept. classe apprise (%) | Délai (s) |
|---|---:|---:|---:|---:|---:|---:|
| **D0. Détecteur actuel (retenu)** | **47.0** | **10.0** | **43.0** | **17.0** | 21.4 | **2.3** |
| D1. Détecteur qui refuse | 49.7 | 11.5 | 38.8 | 16.9 | 14.0 | 2.3 |
| D0+. Côté +1 s (info) | 45.6 | 11.3 | 43.0 | 17.0 | 21.4 | 3.3 |
| D1+. Côté +1 s (info) | 48.4 | 12.9 | 38.8 | 16.9 | 14.0 | 3.3 |
| D0 bis. Autre règle de seuil (info) | 47.0 | 10.0 | 43.0 | 21.4 | 17.0 | 2.3 |
| D1 bis. Autre règle de seuil (info) | 58.2 | 13.1 | 28.7 | 28.1 | 17.7 | 2.3 |

### Écarts appariés `D1 − D0` & détail par pli

- **Justes (règle jugée) :** `+2.7 pts [-1.1 ; +6.3]`, 6/9 en hausse → **rejeté** (`< +5` et IC95 inclut 0).
- **Acceptation à tort (classe inconnue) :** `-0.0 pt [-1.8 ; +1.6]`, 4/9 en hausse.
- **Acceptation classe apprise :** `-7.4 pts [-10.6 ; -4.8]` (le refus ne se transfère pas à une pensée jamais vue).
- **Diagnostic au seuil idéal (`≤ 20 %`) :** `D0 49.9 %` vs `D1 55.0 %` (`+5.0 [+1.0 ; +9.0]`, 8/9).
- **Autre règle (`D1 bis − D0 bis`) :** `+11.2 [+7.8 ; +14.4]` justes mais `+6.7 [+4.8 ; +8.8]` d'acceptation (`28.1 %` sur la classe inconnue — plus fragile face à une distraction non apprise).
- **Par pli :**
  - *Appris pieds, testé langue :* `D0` `52.4 %` (`16.3 %` accept.) vs `D1` `54.4 %` (`16.5 %` accept.).
  - *Appris langue, testé pieds :* `D0` `41.7 %` (`17.7 %` accept.) vs `D1` `45.0 %` (`17.4 %` accept.).

### Détail par sujet (`10a` vs `10b`)

| Mesure | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | Moyenne |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 (10a) — sans détecteur (%) | 85.4 | 65.3 | 94.0 | 72.8 | 70.1 | 70.1 | 72.8 | 96.6 | 86.9 | **79.4** |
| F2 (10a) — seuil idéal (%) | 81.7 | 12.7 | 79.5 | 35.8 | 26.1 | 25.4 | 72.0 | 62.3 | 58.2 | **50.4** |
| **D0 (10b) — justes (%)** | **78.7** | **8.8** | **69.8** | **36.4** | **21.5** | **20.9** | **70.5** | **54.3** | **62.5** | **47.0** |
| D1 (10b) — justes (%) | 82.5 | 18.1 | 76.3 | 47.8 | 24.3 | 20.3 | 71.6 | 46.3 | 60.1 | **49.7** |
| D0 (10b) — accept. à tort (%) | 19.5 | 16.0 | 15.3 | 20.8 | 14.9 | 13.2 | 15.3 | 17.4 | 20.6 | **17.0** |
| D1 (10b) — accept. à tort (%) | 20.5 | 10.3 | 15.2 | 22.6 | 14.5 | 17.2 | 12.8 | 19.1 | 20.1 | **16.9** |

## Verdict & décisions actées
- **Verdict global :** **Partiel (`D0` retenu : `47.0 %` de justes, `17.0 %` d'acceptation à tort)** — `D1` non adopté.
- **Asymétries révélées par le CSV complet :**
  - Transfert du seuil dissymétrique entre sens (`A→B` : `42.9 %` justes / `11.7 %` accept. vs `B→A` : `51.2 %` justes / `22.2 %` accept. ; `12/36` cellules `> 20 %`, max `46.9 %`).
  - Les *pieds* sont beaucoup plus durs à refuser que la *langue* (seuil moyen `0.80` vs `0.66` ; un seuil réglé sur *langue* laisse passer `31.4 %` des *pieds*, l'inverse `11.3 %`).
- **Décisions figées :**
  1. **Abandon définitif du côté différé (`+1 s`)** : `-1.4 pt` en `F2+`/`D0+`, `-1.3 pt` en `D1+` pour `1 s` de délai en plus.
  2. **Refus appris (`D1`) clos** : non transférable à une distraction inconnue et trop coûteux en calibration (`+72` essais / distraction).
  3. **Indicateur de fiabilité produit retenu :** 4/9 sujets (`S1, S3, S7, S9`) atteignent déjà **`70.4 %`** en moyenne sous `D0` ; orienter les profils faibles vers une commande alternative.
- **Suite (Banc 11) :** pieds et langue étant des imageries motrices actives (« non » difficiles), tester `D0` sans réentraîner sur le **vrai repos** des `.mat` de 2a (yeux ouverts, yeux fermés, mouvements des yeux).

## Fichiers CSV associés
- `resultats_banc_essai_test10a.csv` : métriques complètes 10a (`C`, `B0`, `F0`, `F1`, `F2`, `F2+`).
- `resultats_banc_essai_test10a_courbe.csv` : courbe de compromis 10a (`immédiat` et `+1 s`).
- `resultats_banc_essai_test10b.csv` : métriques complètes 10b (`D0`, `D1`, `D0+`, `D1+`, `bis` et contrôles).