"""
banc_essai_2.py  --  ETAPE 2 : améliorer le gagnant du banc d'essai.

Rappel : au test 1, la meilleure méthode causale était
  "recentrage fixe sur 10 essais + ancrage + Tangent Space + Régression logistique" (79,7 % de moyenne).
Ici on garde cette méthode comme RÉFÉRENCE (ligne A) et on change UNE chose à la fois.

Utilisation (même dossier que main.py et src/) :
    python banc_essai_2.py --sujets 2     # test rapide
    python banc_essai_2.py                # les 9 sujets (les données sont déjà en cache)

Vocabulaire :
  - "ancrage x5"    : les 10 essais labélisés du Mardi comptent 5 fois plus à l'entraînement
  - "régularisation": un frein qui empêche le modèle d'apprendre le Lundi par coeur
                      (C petit = frein fort, C grand = frein faible)
  - "LDA"           : un autre classifieur classique, qui remplace la régression logistique
"""
import argparse
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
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
FENETRE = 30


def ts_lr(C=1.0):
    return make_pipeline(TangentSpace(metric="riemann"), LogisticRegression(C=C, max_iter=2000))


def ts_lda():
    return make_pipeline(
        TangentSpace(metric="riemann"),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )


def entrainer_et_tester(modele, X_train, y_train, X_test, y_test, poids_ancrage=1.0):
    """Les N_CALIB DERNIÈRES matrices de X_train sont les essais d'ancrage (s'il y en a)."""
    if poids_ancrage != 1.0:
        w = np.ones(len(y_train))
        w[-N_CALIB:] = poids_ancrage
        nom_dernier_etage = modele.steps[-1][0]
        modele.fit(X_train, y_train, **{f"{nom_dernier_etage}__sample_weight": w})
    else:
        modele.fit(X_train, y_train)
    return float(np.mean(modele.predict(X_test) == y_test))


def evaluer_sujet(sujet):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    c1 = estimate_covariances(X1)   # Lundi
    c2 = estimate_covariances(X2)   # Mardi
    y_calib, y_test = y2[:N_CALIB], y2[N_CALIB:]

    # Lundi recentré sur sa moyenne ; Mardi recentré (fixe) sur ses 10 premiers essais
    c1_ea = apply_euclidean_alignment(c1, compute_reference_matrix(c1))
    c2_fixe = apply_euclidean_alignment(c2, compute_reference_matrix(c2[:N_CALIB]))
    test_fixe = c2_fixe[N_CALIB:]

    # Mardi recentré en glissant sur les 30 derniers essais vus (calculé une seule fois)
    test_glissant = np.array([
        apply_euclidean_alignment(
            c2[t:t + 1],
            compute_reference_matrix(c2[max(0, t - FENETRE + 1):t + 1]),
        )[0]
        for t in range(N_CALIB, len(c2))
    ])

    X_sans, y_sans = c1_ea, y1                                        # aucun label du Mardi
    X_anc = np.concatenate([c1_ea, c2_fixe[:N_CALIB]])                # + 10 essais d'ancrage (à la fin)
    y_anc = np.concatenate([y1, y_calib])

    res = {}
    res["A. Référence (fixe + ancrage x1)"] = entrainer_et_tester(ts_lr(), X_anc, y_anc, test_fixe, y_test)
    res["B. Sans aucun label (fixe)"] = entrainer_et_tester(ts_lr(), X_sans, y_sans, test_fixe, y_test)
    res["C. Glissant + ancrage x1"] = entrainer_et_tester(ts_lr(), X_anc, y_anc, test_glissant, y_test)
    res["D. Fixe + ancrage x5"] = entrainer_et_tester(ts_lr(), X_anc, y_anc, test_fixe, y_test, poids_ancrage=5)
    res["E. Fixe + ancrage x15"] = entrainer_et_tester(ts_lr(), X_anc, y_anc, test_fixe, y_test, poids_ancrage=15)
    res["F. Glissant + ancrage x5"] = entrainer_et_tester(ts_lr(), X_anc, y_anc, test_glissant, y_test, poids_ancrage=5)
    res["G. Frein fort (C=0.1)"] = entrainer_et_tester(ts_lr(0.1), X_anc, y_anc, test_fixe, y_test)
    res["H. Frein faible (C=10)"] = entrainer_et_tester(ts_lr(10.0), X_anc, y_anc, test_fixe, y_test)
    res["I. LDA au lieu de LR"] = entrainer_et_tester(ts_lda(), X_anc, y_anc, test_fixe, y_test)
    return res, len(y_test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=list(range(1, 10)))
    args = parser.parse_args()

    colonnes = {}
    n_test = None
    for s in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {s} #####")
        try:
            res, n_test = evaluer_sujet(s)
            colonnes[f"S{s}"] = res
            print(f"Sujet {s} terminé en {time.time() - t0:.0f} s")
        except Exception:
            print(f"!! Échec pour le sujet {s} :")
            traceback.print_exc()

    if not colonnes:
        print("Aucun résultat.")
        return

    df = pd.DataFrame(colonnes) * 100
    sujets = list(df.columns)
    ref = df[sujets].iloc[0]
    df["Moyenne"] = df[sujets].mean(axis=1)
    df["Ecart vs A"] = df["Moyenne"] - df["Moyenne"].iloc[0]
    df["Sujets > A"] = df[sujets].gt(ref, axis="columns").sum(axis=1)
    df.loc[df.index[0], "Sujets > A"] = np.nan

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\n=== PRÉCISION (%), essais de test communs : {n_test} par sujet ===\n")
    print(df.round(1).to_string())
    df.round(2).to_csv("resultats_banc_essai_test2.csv")
    print("\nFichier sauvegardé : resultats_banc_essai_test2.csv")


if __name__ == "__main__":
    main()
