"""
banc_essai_10b.py  --  ETAPE 10b : un détecteur qui APPREND À REFUSER.

Une seule chose change : les exemples de "rien" du détecteur.
  D0  détecteur actuel          rien = avant l'indice
  D1  détecteur qui refuse      rien = avant l'indice + les essais d'UNE autre pensée (pieds ou langue)
Test croisé : D1 apprend les pieds -> son refus est noté sur la langue, jamais vue ; puis l'inverse ; moyenne.

La classe testée n'est JAMAIS apprise par le détecteur. Même règle de seuil pour D0 et D1, visant 15 %
d'acceptation sur la session d'entraînement (chaque run noté par un détecteur qui ne l'a pas vu) :
  règle JUGÉE (D0, D1)      seuil réglé sur les fenêtres de la classe testée (un seul nombre appris d'elle)
  règle d'information (bis) seuil réglé sur la classe que D1 a apprise : désavantage D1 par construction,
                            car D1 la refuse trop bien et le seuil descend trop bas pour une autre pensée
Aucun label de la session testée.
La fenêtre d'écoute et le côté (lu au déclenchement) sont ceux du banc 10a ; "+1 s" est donné pour information.
La ligne D0 sert aussi à confirmer le 10a avec un seuil appris.

Critères figés avant les résultats (décision de l'utilisateur, 2026-12-14) :
  D1 adopté si justes >= +5 pts, IC95 > 0 et acceptation à tort <= +2 pts
  niveau : prototype >= 60 % de justes, partiel >= 40 % ; acceptation à tort <= 20 % (visé 13 %)

    python -m experiments.banc_essai_10b --sujets 1        # essai rapide
    python -m experiments.banc_essai_10b                   # les 9 sujets
Entrées : results/banc_09/flux9_sujetN.npz et CSV du 10a (contrôles).  Sorties : results/banc_10/
"""
import argparse
import time
import traceback
import warnings

import numpy as np
import pandas as pd

from experiments.banc_essai_7 import (
    T_REF, TOUS, charger_continu, cov_essais, cov_flux, ic95, modele, preparer,
)
from experiments.banc_essai_8 import (
    ATTENTE_COTE, SEUIL_PARTIEL, SEUIL_PROTO, detecteur, donnees_detecteurs, flux_decisions,
    scores_hors_pli, situer,
)
from experiments.banc_essai_10a import (
    DOSSIER, LIMITE_ACCEPT, SENS, chemin as chemin10a, courbe, fenetres, meilleur, mesures, repondre,
    scores_fenetres,
)
from src.data_loader import load_and_prepare_data
from src.riemann_utils import apply_euclidean_alignment

warnings.filterwarnings("ignore")

# Réglages et critères fixés AVANT les résultats : ne pas les retoucher après coup
CIBLE_SEUIL = 15.0            # acceptation visée en apprenant le seuil (%)
VISE_ACCEPT = 13.0
GAIN_ADOPTION = 5.0           # justes gagnées (points)
MARGE_ACCEPT = 2.0            # acceptation à tort en plus tolérée (points)
PLIS = (("feet", "tongue"), ("tongue", "feet"))     # (classe apprise par D1, classe testée)
REGLE_JUGEE = "testee"        # "testee" ou "apprise" : classe sur laquelle le seuil jugé est réglé
NOMS = {"feet": "pieds", "tongue": "langue"}


def ajouter_refus(base, covs, runs):
    """Les exemples du détecteur actuel, plus des exemples "rien" supplémentaires."""
    c, y, r = base
    return (np.concatenate([c, covs]), np.concatenate([y, np.zeros(len(covs), int)]),
            np.concatenate([r, runs]))


def seuil_appris(score, idx, cible):
    """Le seuil le plus bas laissant passer au plus `cible` % de ces fenêtres."""
    maxima = np.sort(scores_fenetres(score, idx).max(axis=1))[::-1]
    return maxima[int(np.floor(cible / 100 * len(maxima) + 1e-9))]


# ---------------------------------------------------------------- un sujet
def evaluer(sujet):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    sessions = charger_continu(sujet)
    prep = [preparer(sessions[0], X1, y1), preparer(sessions[1], X2, y2)]
    flux, zones = [], []
    for ses in sessions:
        f = flux_decisions(ses, *cov_flux(ses))
        flux.append(f)
        zones.append(situer(f, ses)[0])

    lignes, a_sauver = [], {}
    for k, (sens, prefixe) in zip((1, 0), SENS):
        app, test = prep[1 - k], prep[k]
        ses_app, ses_test = sessions[1 - k], sessions[k]
        f_app, f_test = flux[1 - k], flux[k]

        def noter(config, vu, mesure, valeur):
            lignes.append({"sujet": sujet, "sens": sens, "vu": vu, "config": config, "mesure": mesure,
                           "valeur": float(valeur)})

        donnees, app_actif = donnees_detecteurs(app, ses_app, f_app, zones[1 - k])
        base = donnees["base"]
        p_cote = modele(app_actif, app["y"]).predict_proba(f_test["cov"])[:, 1]
        idx_app, classes_app, _ = fenetres(f_app, ses_app)
        idx, classes, t0 = fenetres(f_test, ses_test)

        def scores(d):
            """Scores sur la session testée et, hors pli, sur la session d'entraînement."""
            return detecteur(*d[:2]).predict_proba(f_test["cov"])[:, 1], scores_hors_pli(d, f_app)

        d0 = scores(base)

        # contrôles : mêmes modèles que le banc 9, et même seuil idéal que le 10a
        fichier = DOSSIER / "banc_09" / f"flux9_sujet{sujet}.npz"
        if fichier.exists():
            with np.load(fichier) as z:
                ecart = max(np.abs(d0[0] - z[f"{prefixe}_p_det_un"]).max(),
                            np.abs(p_cote - z[f"{prefixe}_p_cote_un"]).max())
            noter("controle", "-", "ecart_banc9", ecart)
        pts = courbe(d0[0], p_cote, f_test, idx, classes, t0, 0)
        noter("controle", "-", "juste_ideal_2classes", meilleur(pts, LIMITE_ACCEPT)[1])

        a_sauver.update({f"{prefixe}_{cle}": f_test[cle] for cle in ("run", "u")})
        a_sauver.update({f"{prefixe}_app_{cle}": f_app[cle] for cle in ("run", "u")})
        a_sauver.update({f"{prefixe}_p_cote": p_cote, f"{prefixe}_p_D0": d0[0], f"{prefixe}_app_p_D0": d0[1],
                         f"{prefixe}_classe": ses_test["classe"].astype(str), f"{prefixe}_t_s": ses_test["t_s"]})

        for vu, inconnu in PLIS:
            ids = np.flatnonzero(ses_app["classe"] == vu)
            refus = apply_euclidean_alignment(cov_essais(ses_app, ids, T_REF), app["ref_tout"])
            d1 = scores(ajouter_refus(base, refus, ses_app["run"][ids]))
            noter("controle", vu, "negatifs_ajoutes", len(ids))
            a_sauver.update({f"{prefixe}_p_D1_{vu}": d1[0], f"{prefixe}_app_p_D1_{vu}": d1[1]})

            classe_seuil = {"testee": inconnu, "apprise": vu}
            garde = classes != vu            # mains + classe testée
            for config, (p_test, p_app) in (("D0", d0), ("D1", d1)):
                for regle, classe in classe_seuil.items():
                    jugee = regle == REGLE_JUGEE
                    nom = config if jugee else config + " bis"
                    idx_seuil = idx_app[classes_app == classe]
                    seuil = seuil_appris(p_app, idx_seuil, CIBLE_SEUIL)
                    noter(nom, vu, "seuil", seuil)
                    noter(nom, vu, "acceptation_appris",
                          100 * np.mean(scores_fenetres(p_app, idx_seuil).max(axis=1) > seuil))
                    lectures = [(nom, 0)] + ([(config + "+", ATTENTE_COTE)] if jugee else [])
                    for etiquette, attente in lectures:
                        m = mesures(*repondre(p_test, seuil, p_cote, f_test, idx, attente), classes, t0, f_test)
                        for mesure in ("juste", "mauvais_cote", "sans_reponse", "latence_s"):
                            noter(etiquette, vu, mesure, m[mesure])
                        noter(etiquette, vu, "acceptation_testee", m[f"acceptation_{inconnu}"])
                        noter(etiquette, vu, "acceptation_apprise", m[f"acceptation_{vu}"])
                pts = courbe(p_test, p_cote, f_test, idx[garde], classes[garde], t0[garde], 0)
                noter(config, vu, "juste_ideal", meilleur(pts, LIMITE_ACCEPT)[1])
    return lignes, a_sauver


# ---------------------------------------------------------------- tableaux et verdicts
def reference_10a(sujets):
    for liste in (TOUS, sujets):
        fichier = chemin10a(liste, "")
        if fichier.exists():
            d = pd.read_csv(fichier)
            d = d[(d.config == "F2") & (d.mesure == "juste") & d.sujet.isin(sujets)]
            if set(sujets) <= set(d.sujet):
                return d.groupby("sujet")["valeur"].mean()
    return None


def rapport(df):
    sujets = sorted(df.sujet.unique())

    def ps(config, mesure, vu=None):
        d = df[(df.config == config) & (df.mesure == mesure)]
        if vu:
            d = d[d.vu == vu]
        return d.groupby("sujet")["valeur"].mean()

    def ok(condition):
        return "OK" if condition else "ÉCHEC"

    def paire(mesure, apres="D1", avant="D0"):
        e = (ps(apres, mesure) - ps(avant, mesure)).to_numpy()
        bas, haut = ic95(e) if len(e) > 1 else (np.nan, np.nan)
        return e, bas, haut

    print("\n=== 0. CONTRÔLES (à vérifier AVANT d'interpréter) ===")
    e9 = df[df.mesure == "ecart_banc9"].valeur
    if len(e9) == 2 * len(sujets):
        print(f"  D0 et côté = modèles du banc 9 : écart {e9.max():.1e} [< 1e-6] {ok(e9.max() < 1e-6)}")
    else:
        print("  D0 et côté = modèles du banc 9 : NON VÉRIFIÉ (flux9 absents de results/banc_09/)")
    ref = reference_10a(sujets)
    if ref is not None:
        e = (ps("controle", "juste_ideal_2classes") - ref).abs().max()
        print(f"  D0 au seuil idéal = ligne F2 du 10a : plus gros écart par sujet {e:.2f} pt [<= 0,15] "
              f"{ok(e <= 0.15)}")
    else:
        print("  D0 au seuil idéal = ligne F2 du 10a : NON VÉRIFIÉ (lancer le 10a d'abord)")
    a = df[df.mesure == "acceptation_appris"].valeur.max()
    print(f"  Seuils appris : acceptation maximale à l'apprentissage {a:.1f} % [<= {CIBLE_SEUIL:.0f}] "
          f"{ok(a <= CIBLE_SEUIL + 1e-9)}")
    n = df[df.mesure == "negatifs_ajoutes"].valeur
    print(f"  Exemples \"rien\" ajoutés à D1, par pli : {int(n.min())} à {int(n.max())} (une seule classe)")

    print("\n=== 1. RÉSULTATS (moyenne des 2 plis, des 2 sens, des sujets) ===\n")
    col = [("juste", "justes %"), ("mauvais_cote", "mauvais côté %"), ("sans_reponse", "sans réponse %"),
           ("acceptation_testee", "accept. à tort %"), ("acceptation_apprise", "accept. classe apprise %"),
           ("latence_s", "délai s")]
    titres = {"D0": "D0  détecteur actuel", "D1": "D1  détecteur qui refuse",
              "D0+": "D0+ côté 1 s après (info)", "D1+": "D1+ côté 1 s après (info)",
              "D0 bis": "D0 bis autre règle de seuil (info)", "D1 bis": "D1 bis autre règle de seuil (info)"}
    print(pd.DataFrame({t: [ps(l, m).mean() for l in titres] for m, t in col},
                       index=list(titres.values())).round(1).to_string())
    print("\n  accept. à tort        : fenêtres de la classe testée (jamais apprise) où une commande part")
    print("  accept. classe apprise : pensée que D1 a apprise à refuser (D0 ne l'a pas apprise)")
    regles = {"testee": "la classe testée", "apprise": "la classe apprise par D1"}
    print(f"  Règle de seuil jugée : réglé sur {regles[REGLE_JUGEE]} ; les lignes bis utilisent l'autre")
    print(f"  Diagnostic, seuil idéal après coup à {LIMITE_ACCEPT:.0f} % : D0 {ps('D0', 'juste_ideal').mean():.1f} "
          f"| D1 {ps('D1', 'juste_ideal').mean():.1f} % de justes (optimiste)")

    print("\n=== 2. D1 - D0 (écart apparié par sujet, IC95) ===\n")
    for mesure, titre, apres, avant in (
            ("juste", "justes", "D1", "D0"), ("acceptation_testee", "acceptation à tort", "D1", "D0"),
            ("juste_ideal", "justes au seuil idéal (diagnostic)", "D1", "D0"),
            ("juste", "justes, autre règle (info)", "D1 bis", "D0 bis"),
            ("acceptation_testee", "acceptation, autre règle (info)", "D1 bis", "D0 bis")):
        e, bas, haut = paire(mesure, apres, avant)
        print(f"  {titre:<36} {e.mean():+.1f} [{bas:+.1f} ; {haut:+.1f}], {(e > 0).sum()}/{len(e)} en hausse")

    print("\n=== 3. PAR PLI ===\n")
    print(pd.DataFrame({
        f"appris {NOMS[vu]}, testé {NOMS[inc]}": [
            ps("D0", "juste", vu).mean(), ps("D1", "juste", vu).mean(),
            ps("D0", "acceptation_testee", vu).mean(), ps("D1", "acceptation_testee", vu).mean()]
        for vu, inc in PLIS
    }, index=["D0 justes %", "D1 justes %", "D0 accept. à tort %", "D1 accept. à tort %"]).round(1).to_string())

    print("\n=== 4. PAR SUJET ===\n")
    t = pd.DataFrame({"D0 justes %": ps("D0", "juste"), "D1 justes %": ps("D1", "juste"),
                      "D0 accept. à tort %": ps("D0", "acceptation_testee"),
                      "D1 accept. à tort %": ps("D1", "acceptation_testee")}).T
    t.columns = [f"S{s}" for s in t.columns]
    print(t.round(1).to_string())

    print("\n=== VERDICTS (critères figés) ===")
    if sujets != TOUS:
        print("  (essai partiel : verdicts donnés pour information seulement)")
    gain, bas, _ = paire("juste")
    plus = paire("acceptation_testee")[0].mean()
    adopte = bool(gain.mean() >= GAIN_ADOPTION and bas > 0 and plus <= MARGE_ACCEPT)
    print(f"  D1 : justes {gain.mean():+.1f} pt (seuil +{GAIN_ADOPTION:.0f}, IC95 bas {bas:+.1f}), acceptation "
          f"{plus:+.1f} pt (max +{MARGE_ACCEPT:.0f}) -> {'ADOPTÉ' if adopte else 'non adopté'}")
    for config, titre in (("D0", "D0 (confirmation du 10a, seuil appris)"), ("D1", "D1")):
        juste, acc = ps(config, "juste").mean(), ps(config, "acceptation_testee").mean()
        if acc > LIMITE_ACCEPT:
            niveau = f"insuffisant (acceptation au-dessus de {LIMITE_ACCEPT:.0f} %)"
        elif juste >= SEUIL_PROTO:
            niveau = "minimum prototype atteint"
        else:
            niveau = "partiel" if juste >= SEUIL_PARTIEL else "insuffisant"
        vise = "" if acc > VISE_ACCEPT else f", cible {VISE_ACCEPT:.0f} % tenue"
        retenu = ("  <- retenue" if config == ("D1" if adopte else "D0")
                  else "  (non adopté : niveau pour information)" if config == "D1" else "  (référence)")
        print(f"  {titre} : {juste:.1f} % de justes, {acc:.1f} % d'acceptation à tort{vise} -> {niveau}{retenu}")


def chemin(sujets):
    base = "resultats_banc_essai_test10b"
    if sorted(set(sujets)) != TOUS:
        base += "_partiel_sujets" + "-".join(map(str, sujets))
    return DOSSIER / "banc_10" / f"{base}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=TOUS)
    args = parser.parse_args()
    sortie = chemin(args.sujets)
    sortie.parent.mkdir(parents=True, exist_ok=True)

    lignes, depart = [], time.time()
    for sujet in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {sujet} #####")
        try:
            l, flux = evaluer(sujet)
        except Exception:
            print(f"!! Échec pour le sujet {sujet} :")
            traceback.print_exc()
            continue
        lignes += l
        pd.DataFrame(lignes).to_csv(sortie, index=False)  # sauvegarde au fur et à mesure
        np.savez_compressed(sortie.parent / f"flux10_sujet{sujet}.npz", **flux)
        print(f"Sujet {sujet} terminé en {time.time() - t0:.0f} s")

    if not lignes:
        print("Aucun résultat.")
        return
    rapport(pd.DataFrame(lignes))
    print(f"\nDurée totale : {(time.time() - depart) / 60:.1f} min")
    print(f"Fichier sauvegardé : {sortie}")


if __name__ == "__main__":
    main()
