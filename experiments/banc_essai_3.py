"""
banc_essai_3.py  --  ETAPE 3 : a-t-on besoin de labels ? combien de passé faut-il ? est-ce robuste ?

Au test 2, la meilleure méthode était "recentrage glissant (30 derniers essais) + Tangent Space + LR".
Ici on répond à trois questions, toujours avec le même classifieur (Tangent Space + LR, C=1) :
  1. Peut-on se passer des 10 essais labélisés ?                    (lignes Z1 contre Z2)
  2. Quelle longueur de "passé" faut-il pour bien recentrer ?        (lignes Z2 à Z6)
  3. Les résultats tiennent-ils dans l'autre sens, Mardi -> Lundi ?   (deuxième tableau)
     Aucun réglage n'est changé entre les deux sens : c'est un contrôle contre la chance.

Utilisation (même dossier que main.py et src/) :
    python banc_essai_3.py --sujets 2            # essai rapide
    python banc_essai_3.py                       # 9 sujets, les deux sens (compte 20 à 30 minutes)
    python banc_essai_3.py --sens avant          # seulement Lundi -> Mardi (environ moitié moins long)

Vocabulaire :
  - "sans label"  : aucun des 10 essais labélisés n'est utilisé; on n'utilise que le signal brut du Mardi
  - "glissant N"  : chaque essai est recentré sur les N derniers essais déjà vus
  - "cumulatif"   : chaque essai est recentré sur TOUT le passé de la session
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

N_CALIB = 10


def ts_lr():
    return make_pipeline(TangentSpace(metric="riemann"), LogisticRegression(C=1.0, max_iter=2000))


def entrainer_et_tester(X_train, y_train, X_test, y_test):
    modele = ts_lr()
    modele.fit(X_train, y_train)
    return float(np.mean(modele.predict(X_test) == y_test))


def recentrage_glissant(c, fenetre):
    """Chaque essai t >= N_CALIB est recentré sur les `fenetre` derniers essais vus (lui compris).
    fenetre=None : tout le passé de la session."""
    sortie = []
    for t in range(N_CALIB, len(c)):
        debut = 0 if fenetre is None else max(0, t - fenetre + 1)
        ref = compute_reference_matrix(c[debut:t + 1])
        sortie.append(apply_euclidean_alignment(c[t:t + 1], ref)[0])
    return np.array(sortie)


def evaluer_sens(c_train, y_train, c_test, y_test_tous):
    y_calib, y_test = y_test_tous[:N_CALIB], y_test_tous[N_CALIB:]
    c_train_ea = apply_euclidean_alignment(c_train, compute_reference_matrix(c_train))
    c_fixe = apply_euclidean_alignment(c_test, compute_reference_matrix(c_test[:N_CALIB]))

    X_anc = np.concatenate([c_train_ea, c_fixe[:N_CALIB]])
    y_anc = np.concatenate([y_train, y_calib])

    res = {}
    res["Z0. Réf. A (fixe + ancrage)"] = entrainer_et_tester(X_anc, y_anc, c_fixe[N_CALIB:], y_test)

    g30 = recentrage_glissant(c_test, 30)
    res["Z1. Glissant 30 + ancrage (=C)"] = entrainer_et_tester(X_anc, y_anc, g30, y_test)
    res["Z2. Glissant 30, SANS label"] = entrainer_et_tester(c_train_ea, y_train, g30, y_test)
    numero = {10: 3, 20: 4, 60: 5}
    for f in (10, 20, 60):
        nom = "Z" + str(numero[f]) + ". Glissant " + str(f) + ", SANS label"
        res[nom] = entrainer_et_tester(c_train_ea, y_train, recentrage_glissant(c_test, f), y_test)
    res["Z6. Cumulatif, SANS label"] = entrainer_et_tester(
        c_train_ea, y_train, recentrage_glissant(c_test, None), y_test
    )
    n_gauche = int(np.sum(y_calib == "left_hand"))
    return res, n_gauche, len(y_test)


def evaluer_sujet(sujet, sens_demandes):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    c1 = estimate_covariances(X1)   # session 1 (Lundi)
    c2 = estimate_covariances(X2)   # session 2 (Mardi)
    sorties = {}
    if "avant" in sens_demandes:
        sorties["avant"] = evaluer_sens(c1, y1, c2, y2)     # entraîne Lundi, teste Mardi
    if "inverse" in sens_demandes:
        sorties["inverse"] = evaluer_sens(c2, y2, c1, y1)   # entraîne Mardi, teste Lundi
    return sorties


def afficher(sens, colonnes, equilibre, n_test):
    df = pd.DataFrame(colonnes) * 100
    sujets = list(df.columns)
    ref = df[sujets].iloc[0]
    df["Moyenne"] = df[sujets].mean(axis=1)
    df["Ecart vs Z0"] = df["Moyenne"] - df["Moyenne"].iloc[0]
    df["Sujets > Z0"] = df[sujets].gt(ref, axis="columns").sum(axis=1)
    df.loc[df.index[0], "Sujets > Z0"] = np.nan
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    titre = "LUNDI -> MARDI" if sens == "avant" else "MARDI -> LUNDI (contrôle de robustesse)"
    print(f"\n=== {titre} : PRÉCISION (%), {n_test} essais de test par sujet ===\n")
    print(df.round(1).to_string())
    print("\nNombre de 'left_hand' parmi les 10 essais de calibration (5 = équilibré) :")
    print("  " + "  ".join(f"{s}:{n}" for s, n in equilibre.items()))
    nom = f"resultats_banc_essai_test3_{sens}.csv"
    df.round(2).to_csv(nom)
    print(f"Fichier sauvegardé : {nom}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--sens", nargs="+", choices=["avant", "inverse"], default=["avant", "inverse"])
    args = parser.parse_args()

    colonnes = {sens: {} for sens in args.sens}
    equilibre = {sens: {} for sens in args.sens}
    n_test = None
    for s in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {s} #####")
        try:
            sorties = evaluer_sujet(s, args.sens)
            for sens, (res, n_gauche, n_test) in sorties.items():
                colonnes[sens][f"S{s}"] = res
                equilibre[sens][f"S{s}"] = n_gauche
            print(f"Sujet {s} terminé en {time.time() - t0:.0f} s")
        except Exception:
            print(f"!! Échec pour le sujet {s} :")
            traceback.print_exc()

    for sens in args.sens:
        if colonnes[sens]:
            afficher(sens, colonnes[sens], equilibre[sens], n_test)


if __name__ == "__main__":
    main()
