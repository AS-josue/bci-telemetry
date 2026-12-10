"""
banc_essai.py  --  ETAPE 1 : le banc d'essai honnête.

But : savoir ce que valent des méthodes SIMPLES et compatibles "temps réel",
sur les 9 sujets, avec exactement les mêmes essais de test pour toutes.
Ce script ne touche pas à ton ensemble d'experts : on le comparera ensuite à ce banc.

Utilisation (depuis le dossier qui contient main.py et le dossier src/) :
    python banc_essai.py --sujets 2          # test rapide sur un seul sujet
    python banc_essai.py                     # les 9 sujets (premier lancement : téléchargement)

Vocabulaire :
  - "causal"  = la méthode n'utilise que le PASSÉ (réaliste pour un casque en direct)
  - "non causal" = elle a lu toute la session du Mardi à l'avance (ta "baseline qui triche")
  - "ancrage" = on ajoute les 10 essais labélisés du Mardi à l'entraînement
"""
import argparse
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from pyriemann.classification import MDM
from pyriemann.tangentspace import TangentSpace

from src.data_loader import load_and_prepare_data
from src.riemann_utils import (
    estimate_covariances,
    compute_reference_matrix,
    apply_euclidean_alignment,
)

warnings.filterwarnings("ignore")

N_CALIB = 10    # essais labélisés du Mardi (ton budget "une paire de minutes")
FENETRE = 30    # pour le recentrage glissant : on regarde les 30 derniers essais


def mdm():
    return MDM()


def ts_lr():
    # Espace tangent + régression logistique : un classifieur un cran plus fort que le MDM
    return make_pipeline(TangentSpace(metric="riemann"), LogisticRegression(max_iter=1000))


def precision(modele, X_train, y_train, X_test, y_test):
    modele.fit(X_train, y_train)
    return float(np.mean(modele.predict(X_test) == y_test))


def evaluer_sujet(sujet):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    c1 = estimate_covariances(X1)   # Lundi
    c2 = estimate_covariances(X2)   # Mardi
    y_calib, y_test = y2[:N_CALIB], y2[N_CALIB:]   # mêmes essais de test pour tout le monde
    res = {}

    # 1. Brut : on entraîne sur le Lundi, on teste sur le Mardi, sans rien corriger
    res["1. Brut"] = precision(mdm(), c1, y1, c2[N_CALIB:], y_test)

    # 2. Brut + ancrage : on ajoute les 10 essais labélisés du Mardi à l'entraînement
    X_anc = np.concatenate([c1, c2[:N_CALIB]])
    y_anc = np.concatenate([y1, y_calib])
    res["2. Brut + ancrage"] = precision(mdm(), X_anc, y_anc, c2[N_CALIB:], y_test)

    # Le Lundi est recentré sur sa propre moyenne (c'est le passé : autorisé)
    c1_ea = apply_euclidean_alignment(c1, compute_reference_matrix(c1))

    # 3-4. Recentrage FIXE : le Mardi est recentré sur la moyenne de ses 10 premiers essais
    c2_fixe = apply_euclidean_alignment(c2, compute_reference_matrix(c2[:N_CALIB]))
    res["3. Recentrage fixe (0 label)"] = precision(mdm(), c1_ea, y1, c2_fixe[N_CALIB:], y_test)
    X_anc_ea = np.concatenate([c1_ea, c2_fixe[:N_CALIB]])
    res["4. Recentrage fixe + ancrage"] = precision(mdm(), X_anc_ea, y_anc, c2_fixe[N_CALIB:], y_test)

    # 5. Recentrage GLISSANT : chaque essai est recentré sur les 30 derniers essais vus
    c2_glissant = np.array([
        apply_euclidean_alignment(
            c2[t:t + 1],
            compute_reference_matrix(c2[max(0, t - FENETRE + 1):t + 1]),
        )[0]
        for t in range(N_CALIB, len(c2))
    ])
    res["5. Recentrage glissant + ancrage"] = precision(mdm(), X_anc_ea, y_anc, c2_glissant, y_test)

    # 6. Référence NON causale : recentrage sur toute la session du Mardi (ta baseline de la Phase 3)
    c2_tout = apply_euclidean_alignment(c2, compute_reference_matrix(c2))
    res["6. Non causal (triche)"] = precision(mdm(), c1_ea, y1, c2_tout[N_CALIB:], y_test)

    # 7. Même chose que 4, mais avec un classifieur plus fort
    res["7. Fixe + ancrage, TS+LR"] = precision(ts_lr(), X_anc_ea, y_anc, c2_fixe[N_CALIB:], y_test)

    # 8. PLAFONDS : on entraîne ET on teste dans la session du Mardi (validation croisée en 5 blocs)
    #    -> c'est la meilleure précision qu'une adaptation parfaite pourrait espérer avec ce classifieur
    cv = KFold(n_splits=5)
    res["8a. Plafond Mardi->Mardi (MDM)"] = float(cross_val_score(mdm(), c2_tout, y2, cv=cv).mean())
    res["8b. Plafond Mardi->Mardi (TS+LR)"] = float(cross_val_score(ts_lr(), c2_tout, y2, cv=cv).mean())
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
    df["Moyenne"] = df.mean(axis=1)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\n=== PRÉCISION (%), essais de test communs : {n_test} par sujet (lignes 1 à 7) ===")
    print("(lignes 8a/8b : validation croisée sur les 144 essais du Mardi)\n")
    print(df.round(1).to_string())
    df.round(2).to_csv("resultats_banc_essai.csv")
    print("\nFichier sauvegardé : resultats_banc_essai.csv")


if __name__ == "__main__":
    main()
