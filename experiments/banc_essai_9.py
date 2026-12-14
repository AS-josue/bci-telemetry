"""
banc_essai_9.py  --  ETAPE 9b : APPRENDRE À DÉTECTER À PLUSIEURS INSTANTS.

Le décodeur n'a appris qu'un instant (fenêtre finissant 2,5 s après l'indice) mais doit réagir à tout moment.
Lui montrer aussi 2 s et 3 s l'aide-t-il ? Et moyenner le côté sur 1 s ?

Lignes (chaque changement est comparé à L0, la configuration retenue : une seule chose change) :
  C   contrôle : R1 du banc 8 (réponse immédiate)
  L0  configuration retenue : R1 + côté choisi 1 s après le déclenchement
  L1  L0 + détecteur "action" appris à 2 / 2,5 / 3 s
  L2  L0 + gauche/droite appris à 2 / 2,5 / 3 s
  L3  L0 + côté = moyenne des 3 dernières probabilités (1 s) au lieu de la dernière seule
  F   L0 + tous les changements adoptés, mesurés ensemble
Chaque essai d'apprentissage pèse autant qu'avant : ses 3 fenêtres comptent 1/3 chacune.

    python -m experiments.banc_essai_9 --sujets 1        # essai rapide
    python -m experiments.banc_essai_9                   # les 9 sujets
Résultats : results/banc_09/
"""
import argparse
import itertools
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from experiments.analyse_flux_banc8 import hasard_decalage, mesurer
from experiments.banc_essai_7 import (
    GAUCHE_DROITE, T_REF, TOUS, charger_continu, cov_flux, ic95, modele, preparer,
)
from experiments.banc_essai_8 import (
    ATTENTE_COTE, LIMITE_FA, SEUIL_PARTIEL, SEUIL_PROTO, choisir_seuil, detecteur, donnees_detecteurs,
    flux_decisions, lisser, periode_notee, scores_hors_pli, situer,
)
from src.data_loader import load_and_prepare_data
from src.riemann_utils import apply_euclidean_alignment

warnings.filterwarnings("ignore")

# Réglages et critères fixés AVANT les résultats : ne pas les retoucher après coup
INSTANTS_APPRIS = (2.0, 2.5, 3.0)
MOYENNE_COTE = ATTENTE_COTE + 1          # 3 décisions : du déclenchement à la réponse
GAINS = {"L1": 5.0, "L2": 3.0, "L3": 3.0}  # commandes justes gagnées (points) pour adopter
MARGE_NON_VOULUES = 0.2                  # commandes non voulues par minute tolérées en plus
BUDGET = 2.0                             # diagnostic "seuil idéal" : non voulues par minute
# Valeurs par sujet (moyenne des 2 sens) : R1 du banc 8, et R1 + côté différé (étape 9a)
REF_C = {1: 53.36, 2: 5.60, 3: 68.28, 4: 52.24, 5: 23.51, 6: 30.60, 7: 69.78, 8: 32.09, 9: 47.39}
REF_L0 = {1: 50.00, 2: 4.85, 3: 69.40, 4: 56.34, 5: 22.01, 6: 31.72, 7: 76.49, 8: 30.22, 9: 51.49}
REF_FA = {1: 1.01, 2: 1.17, 3: 0.69, 4: 1.02, 5: 1.47, 6: 2.38, 7: 1.30, 8: 1.40, 9: 1.93}
DOSSIER = Path(__file__).resolve().parents[1] / "results" / "banc_09"


def nom(detecteur_, cote, choix):
    return f"det={detecteur_} cote={cote} choix={choix}"


CONTROLE = "C"
LIGNES9 = {
    "L0": nom("un", "un", "dernier"),
    "L1": nom("multi", "un", "dernier"),
    "L2": nom("un", "multi", "dernier"),
    "L3": nom("un", "un", "moyenne"),
}
TITRES = {"C": "C  R1 du banc 8", "L0": "L0 retenue (R1 + 1 s)", "L1": "L1 détecteur multi-instants",
          "L2": "L2 côté multi-instants", "L3": "L3 côté moyenné sur 1 s", "F": "F  tous les adoptés"}


# ---------------------------------------------------------------- apprentissage à plusieurs instants
def apprendre(c, y, poids):
    pipe = make_pipeline(TangentSpace(metric="riemann"), LogisticRegression(C=1.0, max_iter=2000))
    return pipe.fit(c, y, tangentspace__sample_weight=poids, logisticregression__sample_weight=poids)


def exemples_detecteur(prep, ses, instants):
    """"Rien" = avant l'indice (comme au banc 8) ; "action" = fenêtres finissant aux instants donnés."""
    ref = prep["ref_tout"]
    runs = ses["run"][np.isin(ses["classe"], GAUCHE_DROITE)]
    n, k = len(runs), len(instants)
    c = np.concatenate([apply_euclidean_alignment(prep["t"][t], ref) for t in (0.0, *instants)])
    y = np.repeat([0, 1], [n, n * k])
    poids = np.repeat([1.0, 1.0 / k], [n, n * k])
    return c, y, poids, np.tile(runs, k + 1)


def exemples_cote(prep, instants):
    ref, k = prep["ref_tout"], len(instants)
    c = np.concatenate([apply_euclidean_alignment(prep["t"][t], ref) for t in instants])
    y = np.tile(prep["y"], k)
    return c, y, np.full(len(y), 1.0 / k)


def hors_pli_pondere(c, y, poids, runs, flux):
    score = np.zeros(len(flux["u"]))
    for r in np.unique(flux["run"]):
        ici = flux["run"] == r
        m = apprendre(c[runs != r], y[runs != r], poids[runs != r])
        score[ici] = m.predict_proba(flux["cov"][ici])[:, 1]
    return score


def meilleur_sous_budget(score, p_cote, flux, ses):
    """Diagnostic : meilleur % de justes parmi les seuils donnant au plus BUDGET non voulues/min."""
    periode = periode_notee(flux, ses)[0]
    meilleur = 0.0
    for seuil in np.unique(np.quantile(score[periode], np.linspace(0.0, 1.0, 101))):
        m, _ = mesurer(score, seuil, p_cote, ATTENTE_COTE, flux, ses)
        if m["non_voulues_min"] <= BUDGET:
            meilleur = max(meilleur, m["juste"])
    return meilleur


# ---------------------------------------------------------------- un sujet
def evaluer(sujet):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    sessions = charger_continu(sujet)
    prep = [preparer(sessions[0], X1, y1), preparer(sessions[1], X2, y2)]
    flux = []
    for ses in sessions:
        f = flux_decisions(ses, *cov_flux(ses))
        f["zone"], f["essai"] = situer(f, ses)
        flux.append(f)

    lignes, journal, a_sauver = [], [], {}
    rng = np.random.default_rng(sujet)
    for k, sens in ((1, "A->B"), (0, "B->A")):
        app, test = prep[1 - k], prep[k]
        ses_app, ses_test, f_app, f_test = sessions[1 - k], sessions[k], flux[1 - k], flux[k]

        def noter(config, mesure, valeur):
            lignes.append({"sujet": sujet, "sens": sens, "config": config, "mesure": mesure,
                           "valeur": float(valeur)})

        # modèles d'un seul instant : exactement ceux du banc 8
        donnees, app_actif = donnees_detecteurs(app, ses_app, f_app, f_app["zone"])
        det_un = detecteur(*donnees["base"][:2])
        cote_un = modele(app_actif, app["y"])
        p_det = {"un": det_un.predict_proba(f_test["cov"])[:, 1]}
        p_cote = {"un": cote_un.predict_proba(f_test["cov"])[:, 1]}
        p_app = {"un": scores_hors_pli(donnees["base"], f_app)}

        # contrôle du code neuf : avec le seul instant 2,5 s il doit redonner les mêmes probabilités
        ecart_det = apprendre(*exemples_detecteur(app, ses_app, (T_REF,))[:3]).predict_proba(f_test["cov"])[:, 1]
        ecart_cote = apprendre(*exemples_cote(app, (T_REF,))).predict_proba(f_test["cov"])[:, 1]
        noter(CONTROLE, "ecart_code", max(np.abs(ecart_det - p_det["un"]).max(),
                                         np.abs(ecart_cote - p_cote["un"]).max()))

        c, y, poids, runs = exemples_detecteur(app, ses_app, INSTANTS_APPRIS)
        p_det["multi"] = apprendre(c, y, poids).predict_proba(f_test["cov"])[:, 1]
        p_app["multi"] = hors_pli_pondere(c, y, poids, runs, f_app)
        p_cote["multi"] = apprendre(*exemples_cote(app, INSTANTS_APPRIS)).predict_proba(f_test["cov"])[:, 1]

        periode_app = periode_notee(f_app, ses_app)[0]
        seuils = {d: choisir_seuil(p_app[d], f_app, f_app["zone"], periode_app) for d in p_app}

        configs = [(CONTROLE, "un", "un", "dernier", 0)]
        configs += [(nom(d, c_, ch), d, c_, ch, ATTENTE_COTE) for d, c_, ch in
                    itertools.product(("un", "multi"), ("un", "multi"), ("dernier", "moyenne"))]
        for config, d, c_, choix, attente in configs:
            p = p_cote[c_] if choix == "dernier" else lisser(p_cote[c_], f_test["run"], MOYENNE_COTE)
            m, evenements = mesurer(p_det[d], seuils[d], p, attente, f_test, ses_test)
            m["hasard"] = hasard_decalage(evenements, f_test, ses_test, rng).mean()
            m["seuil"] = seuils[d]
            if config == CONTROLE or config in LIGNES9.values():
                m["juste_ideal"] = meilleur_sous_budget(p_det[d], p, f_test, ses_test)
            for mesure, valeur in m.items():
                noter(config, mesure, valeur)
            journal += [dict(sujet=sujet, sens=sens, config=config, **e) for e in evenements]

        prefixe = "AB" if sens == "A->B" else "BA"
        a_sauver.update({f"{prefixe}_{cle}": f_test[cle] for cle in ("run", "u", "essai")})
        a_sauver.update({
            f"{prefixe}_zone": f_test["zone"].astype(str),
            f"{prefixe}_p_det_un": p_det["un"], f"{prefixe}_p_det_multi": p_det["multi"],
            f"{prefixe}_p_cote_un": p_cote["un"], f"{prefixe}_p_cote_multi": p_cote["multi"],
            f"{prefixe}_classe": ses_test["classe"].astype(str), f"{prefixe}_t_s": ses_test["t_s"],
        })
    return lignes, journal, a_sauver


# ---------------------------------------------------------------- tableaux et verdicts
def rapport(df):
    sujets = sorted(df.sujet.unique())
    complet = sujets == TOUS

    def ps(config, mesure):
        d = df[(df.config == config) & (df.mesure == mesure)]
        return d.groupby("sujet")["valeur"].mean()

    def ok(condition):
        return "OK" if condition else "ÉCHEC"

    print("\n=== 0. CONTRÔLES (à vérifier AVANT d'interpréter) ===")
    ecart = df[df.mesure == "ecart_code"].valeur.max()
    print(f"  Code neuf à un seul instant = modèles du banc 8 : écart {ecart:.1e} [< 1e-6] {ok(ecart < 1e-6)}")
    for config, ref, titre in ((CONTROLE, REF_C, "C  = R1 du banc 8"), (LIGNES9["L0"], REF_L0, "L0 = étape 9a")):
        juste = max(abs(ps(config, "juste")[s] - ref[s]) for s in sujets)
        fa = max(abs(ps(config, "fa_repos_min")[s] - REF_FA[s]) for s in sujets)
        print(f"  {titre} : plus gros écart par sujet, justes {juste:.2f} pt [<= 0,15], "
              f"fausses/min {fa:.3f} [<= 0,02] {ok(juste <= 0.15 and fa <= 0.02)}")

    # verdicts de chaque changement, puis assemblage de F
    adopte, textes = {}, {}
    for ligne, gain in GAINS.items():
        e = (ps(LIGNES9[ligne], "juste") - ps(LIGNES9["L0"], "juste")).to_numpy()
        nv = (ps(LIGNES9[ligne], "non_voulues_min") - ps(LIGNES9["L0"], "non_voulues_min")).mean()
        bas, haut = ic95(e) if len(e) > 1 else (np.nan, np.nan)
        adopte[ligne] = bool(e.mean() >= gain and bas > 0 and nv <= MARGE_NON_VOULUES)
        textes[ligne] = (f"  {TITRES[ligne]:<28} justes {e.mean():+.1f} [{bas:+.1f} ; {haut:+.1f}] "
                         f"(seuil +{gain:.0f}), {(e > 0).sum()}/{len(e)} en hausse ; non voulues {nv:+.2f}/min "
                         f"-> {'ADOPTÉ' if adopte[ligne] else 'non adopté'}")
    config = {"C": CONTROLE, **LIGNES9,
              "F": nom("multi" if adopte["L1"] else "un", "multi" if adopte["L2"] else "un",
                       "moyenne" if adopte["L3"] else "dernier")}

    colonnes = [("juste", "justes %"), ("mauvais_cote", "mauvais côté %"), ("detection", "détection %"),
                ("fa_repos_min", "fausses/min repos"), ("non_voulues_min", "non voulues/min"),
                ("autres_touches", "pieds/langue %"), ("fiabilite", "fiabilité %"),
                ("latence_s", "délai s"), ("hasard", "hasard %")]
    print("\n=== 1. RÉSULTATS (moyenne des sujets) ===\n")
    montrees = [l for l in config if l != "F" or any(adopte.values())]
    print(pd.DataFrame({t: [ps(config[l], m).mean() for l in montrees] for m, t in colonnes},
                       index=[TITRES[l] for l in montrees]).round(2).to_string())
    print("\n  détection       : essais mains qui reçoivent une commande (juste ou mauvais côté)")
    print("  non voulues/min : toutes les commandes qui ne sont pas justes, sur toute la session notée")
    print("  hasard          : justes obtenues avec les mêmes commandes décalées au hasard dans le temps")

    print("\n=== 2. CHAQUE CHANGEMENT CONTRE L0 (écart apparié, IC95) ===\n")
    for ligne in GAINS:
        print(textes[ligne])

    print("\n=== 3. PAR SUJET ===")
    for mesure, titre in (("juste", "Commande juste (%)"), ("non_voulues_min", "Non voulues / min"),
                          ("fa_repos_min", "Fausses / min au repos")):
        t = pd.DataFrame({TITRES[l]: ps(config[l], mesure) for l in ("L0", "L1", "L2", "L3")}).T
        t.columns = [f"S{s}" for s in t.columns]
        print(f"\n{titre}\n{t.round(1).to_string()}")

    print(f"\n=== 4. DIAGNOSTIC : justes % au meilleur seuil, connu après coup (<= {BUDGET:.0f} non voulues/min) ===\n")
    for l in ("L0", "L1", "L2", "L3"):
        print(f"  {TITRES[l]:<28} {ps(config[l], 'juste_ideal').mean():.1f}")

    print("\n=== VERDICT ===")
    if not complet:
        print("  (essai partiel : verdicts donnés pour information seulement)")
    juste, fa = ps(config["F"], "juste").mean(), ps(config["F"], "fa_repos_min").mean()
    niveau = ("minimum prototype atteint" if juste >= SEUIL_PROTO and fa <= LIMITE_FA
              else "partiel" if juste >= SEUIL_PARTIEL and fa <= LIMITE_FA else "insuffisant")
    print(f"  Adoptés : {', '.join(l for l in adopte if adopte[l]) or 'aucun (F = L0)'}")
    print(f"  F : {juste:.1f} % de justes, {fa:.2f} fausses/min au repos, "
          f"{ps(config['F'], 'non_voulues_min').mean():.2f} non voulues/min -> {niveau}")


def chemin(sujets, suffixe):
    base = f"resultats_banc_essai_test9{suffixe}"
    if sorted(set(sujets)) != TOUS:
        base += "_partiel_sujets" + "-".join(map(str, sujets))
    return DOSSIER / f"{base}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=TOUS)
    args = parser.parse_args()
    sortie, sortie_journal = chemin(args.sujets, ""), chemin(args.sujets, "_commandes")
    DOSSIER.mkdir(parents=True, exist_ok=True)

    lignes, journal, depart = [], [], time.time()
    for sujet in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {sujet} #####")
        try:
            l, j, flux = evaluer(sujet)
        except Exception:
            print(f"!! Échec pour le sujet {sujet} :")
            traceback.print_exc()
            continue
        lignes += l
        journal += j
        pd.DataFrame(lignes).to_csv(sortie, index=False)  # sauvegarde au fur et à mesure
        pd.DataFrame(journal).to_csv(sortie_journal, index=False)
        np.savez_compressed(DOSSIER / f"flux9_sujet{sujet}.npz", **flux)
        print(f"Sujet {sujet} terminé en {time.time() - t0:.0f} s")

    if not lignes:
        print("Aucun résultat.")
        return
    rapport(pd.DataFrame(lignes))
    print(f"\nDurée totale : {(time.time() - depart) / 60:.1f} min")
    print(f"Fichiers sauvegardés : {sortie}\n                       {sortie_journal}")


if __name__ == "__main__":
    main()
