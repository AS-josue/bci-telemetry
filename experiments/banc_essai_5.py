"""
banc_essai_5.py  --  ETAPE 5 : quelles fréquences faut-il écouter ?

Rappel : ton cerveau émet des "rythmes" à différentes fréquences. Pour l'imagerie motrice, deux comptent :
  - le rythme MU   (environ 8 à 13 Hz)
  - le rythme BÊTA (environ 13 à 30 Hz)
Jusqu'ici on a tout écouté d'un bloc, de 8 à 32 Hz. Ici on teste d'écouter ces rythmes séparément,
puis ensemble mais "côte à côte" (c'est ce qu'on appelle un banc de filtres).

Tout le reste est FIGÉ :
    fenêtre de temps 0,5 à 2,5 s (2 s)  |  recentrage glissant sur 30 essais, sans label
    Tangent Space + régression logistique (C=1)

La ligne A (8 à 32 Hz) est exactement ta configuration actuelle : elle doit retrouver les chiffres
du test 4 pour la fenêtre "0,5 à 2,5 s" : 80,8 % (Lundi->Mardi) et 80,7 % (Mardi->Lundi).
Si ce n'est pas le cas, préviens-moi avant d'interpréter le reste.

Utilisation (même dossier que main.py et src/) :
    python banc_essai_5.py --sujets 2            # essai rapide
    python banc_essai_5.py                       # 9 sujets, deux sens (compte 15 à 25 minutes)
    python banc_essai_5.py --sens avant          # moitié moins long
"""
import argparse
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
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
DEBUT_S, FIN_S = 0.5, 2.5      # fenêtre de temps figée (en secondes après l'indice visuel)

# Chaque configuration = liste de bandes (Hz). Plusieurs bandes = banc de filtres.
CONFIGS = {
    "A. 8 à 32 Hz (actuel)": [(8, 32)],
    "B. Mu seul (8 à 13 Hz)": [(8, 13)],
    "C. Bêta seul (13 à 30 Hz)": [(13, 30)],
    "D. Banc de 3 bandes (8-13 | 13-20 | 20-30)": [(8, 13), (13, 20), (20, 30)],
}


def filtrer(X, bas, haut):
    sos = butter(4, [bas, haut], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, X, axis=2)


def recentrage_glissant(c, fenetre):
    sortie = []
    for t in range(N_CALIB, len(c)):
        debut = max(0, t - fenetre + 1)
        ref = compute_reference_matrix(c[debut:t + 1])
        sortie.append(apply_euclidean_alignment(c[t:t + 1], ref)[0])
    return np.array(sortie)


def preparer_bande(X_train, X_test, bas, haut):
    """Filtre les essais dans la bande, garde la fenêtre 0,5-2,5 s, calcule les covariances,
    recentre le jour d'entraînement sur sa moyenne et le jour de test en glissant."""
    if (bas, haut) != (8, 32):   # 8-32 Hz est déjà la bande du chargement : on ne refiltre pas
        X_train = filtrer(X_train, bas, haut)
        X_test = filtrer(X_test, bas, haut)
    i0, i1 = int(round(DEBUT_S * FS)), int(round(FIN_S * FS))
    c_train = estimate_covariances(X_train[:, :, i0:i1])
    c_test = estimate_covariances(X_test[:, :, i0:i1])
    c_train_ea = apply_euclidean_alignment(c_train, compute_reference_matrix(c_train))
    return c_train_ea, recentrage_glissant(c_test, FENETRE_RECENTRAGE)


def classer(liste_train, y_train, liste_test, y_test):
    """Une bande = Tangent Space + LR. Plusieurs bandes = on colle les caractéristiques de chaque bande."""
    F_train, F_test = [], []
    for c_tr, c_te in zip(liste_train, liste_test):
        ts = TangentSpace(metric="riemann").fit(c_tr)
        F_train.append(ts.transform(c_tr))
        F_test.append(ts.transform(c_te))
    modele = LogisticRegression(C=1.0, max_iter=2000)
    modele.fit(np.hstack(F_train), y_train)
    return float(np.mean(modele.predict(np.hstack(F_test)) == y_test))


def evaluer_sens(X_train, y_train, X_test, y_test_tous):
    y_test = y_test_tous[N_CALIB:]
    bandes_distinctes = sorted({b for bandes in CONFIGS.values() for b in bandes})
    cache = {b: preparer_bande(X_train, X_test, *b) for b in bandes_distinctes}
    res = {}
    for nom, bandes in CONFIGS.items():
        res[nom] = classer([cache[b][0] for b in bandes], y_train, [cache[b][1] for b in bandes], y_test)
    return res, len(y_test)


def evaluer_sujet(sujet, sens_demandes):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    sorties = {}
    if "avant" in sens_demandes:
        sorties["avant"] = evaluer_sens(X1, y1, X2, y2)     # entraîne Lundi, teste Mardi
    if "inverse" in sens_demandes:
        sorties["inverse"] = evaluer_sens(X2, y2, X1, y1)   # entraîne Mardi, teste Lundi
    return sorties


def tableau(colonnes):
    df = pd.DataFrame(colonnes) * 100
    sujets = list(df.columns)
    ref = df[sujets].iloc[0]
    df["Moyenne"] = df[sujets].mean(axis=1)
    df["Ecart vs A"] = df["Moyenne"] - df["Moyenne"].iloc[0]
    df["Sujets > A"] = df[sujets].gt(ref, axis="columns").sum(axis=1)
    df.loc[df.index[0], "Sujets > A"] = np.nan
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--sens", nargs="+", choices=["avant", "inverse"], default=["avant", "inverse"])
    args = parser.parse_args()

    colonnes = {sens: {} for sens in args.sens}
    n_test = None
    for s in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {s} #####")
        try:
            sorties = evaluer_sujet(s, args.sens)
            for sens, (res, n_test) in sorties.items():
                colonnes[sens][f"S{s}"] = res
            print(f"Sujet {s} terminé en {time.time() - t0:.0f} s")
        except Exception:
            print(f"!! Échec pour le sujet {s} :")
            traceback.print_exc()

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    moyennes = {}
    for sens in args.sens:
        if not colonnes[sens]:
            continue
        df = tableau(colonnes[sens])
        titre = "LUNDI -> MARDI" if sens == "avant" else "MARDI -> LUNDI"
        print(f"\n=== {titre} : PRÉCISION (%), {n_test} essais de test par sujet ===\n")
        print(df.round(1).to_string())
        nom = f"resultats_banc_essai_test5_{sens}.csv"
        df.round(2).to_csv(nom)
        print(f"Fichier sauvegardé : {nom}")
        moyennes[sens] = df["Moyenne"]

    if len(moyennes) == 2:
        resume = pd.DataFrame(moyennes)
        resume["Moyenne des deux sens"] = resume.mean(axis=1)
        print("\n=== RÉSUMÉ : moyenne sur les sujets, dans les deux sens ===\n")
        print(resume.round(1).to_string())


if __name__ == "__main__":
    main()
