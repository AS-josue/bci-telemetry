"""
banc_essai_6.py  --  ETAPE 6 : le NOUVEL UTILISATEUR (personne ne l'a jamais enregistré avant).

Jusqu'ici, on entraînait sur la session de la VEILLE du même sujet. Pour un tout premier usage de ton casque,
cette session n'existe pas. Ici on simule ce cas : pour chaque sujet "cible", on entraîne le modèle sur
les 8 AUTRES sujets (leurs deux sessions) et on le teste sur le sujet cible, qu'il n'a jamais vu.

Ce qui rend des sujets différents comparables : chaque session (de chaque sujet) est recentrée sur SA PROPRE
moyenne. Pour la cible, le recentrage est glissant sur 30 essais, sans label (comme dans les tests précédents).

Méthode figée : fenêtre 0,5 à 2,5 s | bande 8 à 32 Hz | Tangent Space + régression logistique (C=1).

Lignes du tableau :
  N0  nouvel utilisateur, ZÉRO label
  N1  + ses 10 premiers essais labélisés (comptent pour 1)
  N2  + ses 10 premiers essais labélisés (comptent pour 20, car il y a ~2300 essais des autres sujets)
  N3  + ses 10 premiers essais labélisés (comptent pour 50)
  R   CONTRÔLE : même sujet, session de la veille (c'est la ligne A du test 5).
      Cette ligne doit retrouver 80,7 % de moyenne, sinon préviens-moi avant d'interpréter le reste.

La précision de chaque sujet est calculée sur ses DEUX sessions (2 x 134 essais de test).

Utilisation (depuis la racine du projet) :
    python -m experiments.banc_essai_6 --cibles 2 --pool 1 2 3 4     # essai rapide (4 sujets chargés)
    python -m experiments.banc_essai_6                               # les 9 sujets (compte 5 à 10 minutes)

Résultats : results/banc_06/ (un essai partiel a son propre nom et n'écrase pas le banc complet).
"""
import argparse
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from pyriemann.tangentspace import TangentSpace

from src.data_loader import load_and_prepare_data
from src.riemann_utils import (
    estimate_covariances,
    compute_reference_matrix,
    apply_euclidean_alignment,
)

warnings.filterwarnings("ignore")

FS = 128.0
N_CALIB = 10
FENETRE_RECENTRAGE = 30
DEBUT_S, FIN_S = 0.5, 2.5
TOUS_LES_SUJETS = list(range(1, 10))
DOSSIER_RESULTATS = Path(__file__).resolve().parents[1] / "results" / "banc_06"

LIGNES = [
    "N0. Nouvel utilisateur, 0 label",
    "N1. + 10 essais labélisés (poids 1)",
    "N2. + 10 essais labélisés (poids 20)",
    "N3. + 10 essais labélisés (poids 50)",
    "R.  Contrôle : même sujet, veille (test 5, A)",
]
POIDS = {"N1": 1, "N2": 20, "N3": 50}


def recentrer(c):
    """Recentre une session sur sa propre moyenne."""
    return apply_euclidean_alignment(c, compute_reference_matrix(c))


def recentrage_glissant(c, fenetre):
    sortie = []
    for t in range(N_CALIB, len(c)):
        debut = max(0, t - fenetre + 1)
        ref = compute_reference_matrix(c[debut:t + 1])
        sortie.append(apply_euclidean_alignment(c[t:t + 1], ref)[0])
    return np.array(sortie)


def charger(sujets):
    """Pour chaque sujet : covariances (fenêtre 0,5-2,5 s) et labels des deux sessions."""
    i0, i1 = int(round(DEBUT_S * FS)), int(round(FIN_S * FS))
    donnees = {}
    for s in sujets:
        t0 = time.time()
        X1, y1, X2, y2 = load_and_prepare_data(subject=s)
        donnees[s] = [
            (estimate_covariances(X1[:, :, i0:i1]), y1),
            (estimate_covariances(X2[:, :, i0:i1]), y2),
        ]
        print(f"  sujet {s} chargé en {time.time() - t0:.0f} s")
    return donnees


def lr():
    return LogisticRegression(C=1.0, max_iter=2000)


def evaluer_cible(cible, donnees, pool):
    # 1. Entraînement : toutes les sessions des AUTRES sujets, chacune recentrée sur sa propre moyenne
    C_pool, y_pool = [], []
    for s in pool:
        if s == cible:
            continue
        for c, y in donnees[s]:
            C_pool.append(recentrer(c))
            y_pool.append(y)
    C_pool = np.concatenate(C_pool)
    y_pool = np.concatenate(y_pool)
    ts = TangentSpace(metric="riemann").fit(C_pool)
    F_pool = ts.transform(C_pool)
    modele_n0 = lr().fit(F_pool, y_pool)

    # 2. Test sur les deux sessions de la cible
    bons = {nom: 0 for nom in LIGNES}
    n_total = 0
    for k in (0, 1):
        c, y = donnees[cible][k]
        y_test = y[N_CALIB:]
        glissant = recentrage_glissant(c, FENETRE_RECENTRAGE)
        F_test = ts.transform(glissant)

        # N0 : aucun label du nouvel utilisateur
        bons[LIGNES[0]] += int(np.sum(modele_n0.predict(F_test) == y_test))

        # N1-N3 : on ajoute ses 10 premiers essais labélisés (recentrés sur la moyenne de ces 10 essais)
        c_fixe = apply_euclidean_alignment(c, compute_reference_matrix(c[:N_CALIB]))
        F_cal = ts.transform(c_fixe[:N_CALIB])
        y_cal = y[:N_CALIB]
        for i, cle in enumerate(("N1", "N2", "N3"), start=1):
            poids = np.concatenate([np.ones(len(y_pool)), np.full(N_CALIB, POIDS[cle])])
            m = lr().fit(np.vstack([F_pool, F_cal]), np.concatenate([y_pool, y_cal]), sample_weight=poids)
            bons[LIGNES[i]] += int(np.sum(m.predict(F_test) == y_test))

        # R : contrôle = même sujet, entraîné sur son autre session (comme au test 5)
        c_autre, y_autre = donnees[cible][1 - k]
        c_autre_ea = recentrer(c_autre)
        ts_autre = TangentSpace(metric="riemann").fit(c_autre_ea)
        m_autre = lr().fit(ts_autre.transform(c_autre_ea), y_autre)
        bons[LIGNES[4]] += int(np.sum(m_autre.predict(ts_autre.transform(glissant)) == y_test))
        n_total += len(y_test)

    return {nom: bons[nom] / n_total for nom in LIGNES}, n_total


def chemin_csv(cibles, pool):
    """Nom du CSV : le banc complet et les essais partiels ne s'écrasent pas."""
    nom = "resultats_banc_essai_test6"
    if sorted(set(cibles)) != TOUS_LES_SUJETS or sorted(set(pool)) != TOUS_LES_SUJETS:
        nom += "_partiel_cibles" + "-".join(map(str, cibles)) + "_pool" + "-".join(map(str, pool))
    return DOSSIER_RESULTATS / f"{nom}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cibles", type=int, nargs="+", default=TOUS_LES_SUJETS)
    parser.add_argument("--pool", type=int, nargs="+", default=TOUS_LES_SUJETS)
    args = parser.parse_args()

    a_charger = sorted(set(args.cibles) | set(args.pool))
    print(f"Chargement de {len(a_charger)} sujets...")
    donnees = charger(a_charger)

    colonnes = {}
    n_total = None
    for cible in args.cibles:
        t0 = time.time()
        print(f"\n##### Cible : sujet {cible} #####")
        try:
            res, n_total = evaluer_cible(cible, donnees, args.pool)
            colonnes[f"S{cible}"] = res
            print(f"Cible {cible} terminée en {time.time() - t0:.0f} s")
        except Exception:
            print(f"!! Échec pour la cible {cible} :")
            traceback.print_exc()

    if not colonnes:
        print("Aucun résultat.")
        return

    df = pd.DataFrame(colonnes) * 100
    sujets = list(df.columns)
    ref = df[sujets].iloc[0]
    df["Moyenne"] = df[sujets].mean(axis=1)
    df["Ecart vs N0"] = df["Moyenne"] - df["Moyenne"].iloc[0]
    df["Sujets > N0"] = df[sujets].gt(ref, axis="columns").sum(axis=1)
    df.loc[df.index[0], "Sujets > N0"] = np.nan
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\n=== NOUVEL UTILISATEUR : PRÉCISION (%), {n_total} essais de test par sujet (2 sessions) ===\n")
    print(df.round(1).to_string())
    sortie = chemin_csv(args.cibles, args.pool)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.round(2).to_csv(sortie)
    print(f"\nFichier sauvegardé : {sortie}")


if __name__ == "__main__":
    main()
