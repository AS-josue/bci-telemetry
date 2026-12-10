"""
banc_essai_4.py  --  ETAPE 4 : quelle portion de temps de chaque essai faut-il écouter ?

Pourquoi c'est important : cette durée est directement la LATENCE de ton futur casque
(il faut attendre la fin de la fenêtre avant de pouvoir décider). Plus la fenêtre est courte,
plus le casque réagit vite -- à condition de ne pas perdre trop de précision.

La méthode est FIGÉE (gagnante des tests 2 et 3) :
    recentrage glissant sur 30 essais, SANS label, Tangent Space + régression logistique (C=1).
On ne change qu'une chose : la portion de temps de chaque essai donnée au modèle.

Repère de temps : 0 s = apparition de l'indice visuel. Dans ce dataset, l'imagerie motrice proprement
dite commence environ 1 s après l'indice (temps de réaction). Chaque essai dure 4 s dans nos données.

La première ligne (0 à 4 s) est exactement ta configuration actuelle : elle doit retrouver les chiffres
du test 3 pour "Z2. Glissant 30, SANS label" (81,4 % en moyenne Lundi->Mardi, 78,1 % Mardi->Lundi).
Si ce n'est pas le cas, préviens-moi avant d'interpréter le reste.

Utilisation (même dossier que main.py et src/) :
    python banc_essai_4.py --sujets 2            # essai rapide
    python banc_essai_4.py                       # 9 sujets, deux sens (compte 20 à 30 minutes)
    python banc_essai_4.py --sens avant          # moitié moins long
"""
import argparse
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from pyriemann.tangentspace import TangentSpace

from src.data_loader import load_and_prepare_data
from src.riemann_utils import (
    estimate_covariances,
    compute_reference_matrix,
    apply_euclidean_alignment,
)

warnings.filterwarnings("ignore")

FS = 128.0               # fréquence d'échantillonnage après rééchantillonnage
N_CALIB = 10             # les 10 premiers essais servent seulement à "amorcer" le recentrage
FENETRE_RECENTRAGE = 30  # figé

# (début, fin) en secondes après l'indice visuel, et nom affiché
FENETRES = [
    (0.0, 4.0, "0 à 4 s (actuel, 4 s)"),
    (1.0, 4.0, "1 à 4 s (3 s)"),
    (0.5, 2.5, "0,5 à 2,5 s (2 s)"),
    (1.0, 3.0, "1 à 3 s (2 s)"),
    (1.5, 3.5, "1,5 à 3,5 s (2 s)"),
    (2.0, 4.0, "2 à 4 s (2 s)"),
    (1.0, 2.0, "1 à 2 s (1 s)"),
]


def ts_lr():
    return make_pipeline(TangentSpace(metric="riemann"), LogisticRegression(C=1.0, max_iter=2000))


def entrainer_et_tester(X_train, y_train, X_test, y_test):
    modele = ts_lr()
    modele.fit(X_train, y_train)
    return float(np.mean(modele.predict(X_test) == y_test))


def recentrage_glissant(c, fenetre):
    sortie = []
    for t in range(N_CALIB, len(c)):
        debut = max(0, t - fenetre + 1)
        ref = compute_reference_matrix(c[debut:t + 1])
        sortie.append(apply_euclidean_alignment(c[t:t + 1], ref)[0])
    return np.array(sortie)


def indices(X, debut, fin):
    i0 = int(round(debut * FS))
    i1 = X.shape[2] if fin >= 4.0 else int(round(fin * FS))
    return i0, min(i1, X.shape[2])


def evaluer_sens(X_train, y_train, X_test, y_test_tous):
    y_test = y_test_tous[N_CALIB:]
    res = {}
    for debut, fin, nom in FENETRES:
        i0, i1 = indices(X_train, debut, fin)
        c_train = estimate_covariances(X_train[:, :, i0:i1])
        c_test = estimate_covariances(X_test[:, :, i0:i1])
        c_train_ea = apply_euclidean_alignment(c_train, compute_reference_matrix(c_train))
        test_glissant = recentrage_glissant(c_test, FENETRE_RECENTRAGE)
        res[nom] = entrainer_et_tester(c_train_ea, y_train, test_glissant, y_test)
    return res, len(y_test)


def evaluer_sujet(sujet, sens_demandes):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)   # session 1 (Lundi), session 2 (Mardi)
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
    df["Ecart vs 0-4 s"] = df["Moyenne"] - df["Moyenne"].iloc[0]
    df["Sujets > 0-4 s"] = df[sujets].gt(ref, axis="columns").sum(axis=1)
    df.loc[df.index[0], "Sujets > 0-4 s"] = np.nan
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
        nom = f"resultats_banc_essai_test4_{sens}.csv"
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
