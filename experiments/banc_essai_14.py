"""
Banc d'essai 14B : jeu 1 de BCI IV, la MÊME chaîne que le banc 13 avec 17 canaux sensorimoteurs au lieu de 59.
PROTOCOLE : claude/banc_14_protocole.md (FIGÉ le 2026-12-23, avant tout décodage à 17 canaux des vrais fichiers).

QUESTION (une seule) : avec les seuls canaux FC / C / CP du montage de 2a, le détecteur classe-t-il mieux, au point qu'un seuil
fixe parfait (C2 : choisi après coup, <= 2,0 fausses commandes/min) donne >= 40 % de commandes justes en moyenne ?

UNE SEULE VARIABLE : la liste des canaux donnés au décodeur (`CANAUX`, choisis par leur NOM). Lecture, modèles, seuils, zones et
notation sont le code du banc 13, IMPORTÉ tel quel (jamais recopié ni modifié ; son empreinte est vérifiée). La référence à
59 canaux n'est PAS recalculée : elle est relue dans le CSV du banc 13 (empreinte vérifiée), et les grandeurs qui ne dépendent
pas des canaux (zones, imageries, repos de calibration) doivent y être identiques : c'est la ligne de contrôle.

MODES (depuis la racine du dépôt) :
    python -m experiments.banc_essai_14 --autotest        # simulation, sans données : le script se teste lui-même
    python -m experiments.banc_essai_14 --sujets          # le banc : section 0, lignes, écarts appariés, verdict
    python -m experiments.banc_essai_14 --controle a      # FACULTATIF (~10 min) : rejoue le sujet a à 59 canaux et compare au CSV du banc 13
Aucun verdict n'est affiché tant qu'un contrôle de la section 0 n'est pas OK.

Termes. Canal : une électrode. FC / C / CP : les trois rangées d'électrodes au-dessus du cortex moteur (juste devant, dessus, juste
derrière la ligne centrale). Écart apparié : la différence banc 14 moins banc 13 calculée chez le MÊME sujet.
"""
import argparse
import contextlib
import io
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import banc_essai_13 as b13

OK, ECHEC, NON_VERIFIE = b13.OK, b13.ECHEC, b13.NON_VERIFIE

# ---------------------------------------------------------------- constantes FIGÉES (protocole banc 14B)
SORTIE = Path("results/banc_14")
REFERENCE = Path("results/banc_13/resultats_banc_essai_test13.csv")
NOM_CSV = "resultats_banc_essai_test14.csv"
CANAUX = ("FC3", "FC1", "FCz", "FC2", "FC4",                      # les canaux FC, C et CP du montage à 22 canaux de 2a (BNCI2014_001)
          "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
          "CP3", "CP1", "CPz", "CP2", "CP4")
EMPREINTE_BANC13 = "dadc44b2b4c115cc96153a296e4ae0ac57344edff4505e56a6e5a375cfb7babf"      # experiments/banc_essai_13.py (archive)
EMPREINTE_REFERENCE = "5d2f66d3137f9a95480ccaeec895cf9cfda21f5f08b0affc27b82deeec100d8e"   # CSV du banc 13, celui de l'audit
CIBLE_C2, MIN_HAUSSES = 40.0, 3                                   # critère figé : C2 moyen >= 40 % ET >= 3 sujets sur 4 en hausse
ALERTE_SIGNE_MOYEN, ALERTE_SIGNE_SUJET = 5.0, 10.0                # alerte côté (information, ne change pas le verdict), en points
CLES_DECODAGE = ("fa_cal", "fa_cal_hp", "auc_cal", "repos_cal_min", "repos_cal_hp_min", "repos_cal_compte_min",
                 "repos_cal_compte_pauses_min", "repos_cal_compte_hp_min", "futur", "ecart_grille", "secondes", "seuil_r1", "seuil_r1hp")
INVARIANTS_INFO = ("n_imageries", "min_neutre", "min_mains", "min_traine", "min_repos", "min_pause", "minutes_repos_eval",
                   "repos_cal_min", "repos_cal_hp_min")          # ne dépendent PAS des canaux : identiques au banc 13 ou rien ne va
INVARIANTS_R1 = ("imageries_notees", "n_court", "n_long")
ENTETE_FAUX = "(neutre/traîne/repos/pause/mains)"                 # en-tête du banc 13 : ne suit pas l'ordre des nombres
ENTETE_JUSTE = "(" + "/".join(b13.ZONES) + ")"                    # construit depuis ZONES : ne peut plus se décaler


# ================================================================ LA SEULE CHOSE QUI CHANGE : les canaux
def indices_canaux(clab, canaux, ou):
    """Position de chaque canal retenu, cherché par son NOM exact. Absent ou en double : erreur (jamais de remplacement)."""
    clab = list(clab)
    manque = [n for n in canaux if clab.count(n) != 1]
    if manque:
        raise b13.ErreurLecture(f"{ou} : canal(aux) {manque} absent(s) ou en double dans nfo.clab ({len(clab)} noms)")
    return [clab.index(n) for n in canaux]


def reduire(cal, evp, canaux):
    """Copies de la calibration et de l'évaluation qui ne contiennent que `canaux`, dans l'ordre de la liste."""
    i = indices_canaux(cal["clab"], canaux, "calibration")
    j = indices_canaux(evp["clab_ev"], canaux, "évaluation")
    return (dict(cal, x=cal["x"][i], clab=[cal["clab"][k] for k in i]),
            dict(evp, x=evp["x"][j], clab_ev=[evp["clab_ev"][k] for k in j]))


def traiter_sujet(cal, evp, canaux):
    """Décodage + notation du banc 13 sur les canaux demandés. canaux=None : tous (c'est alors exactement le banc 13)."""
    if canaux is not None:
        cal, evp = reduire(cal, evp, canaux)
    cfg = b13.cfg_sujet(cal["classes"])
    dec = b13.decoder_sujet(cal, evp, cfg)
    lignes, extra, ctx = b13.noter_sujet(dec, evp["lab"], evp["sf"], cfg)
    extra.update({k: dec[k] for k in CLES_DECODAGE})
    extra["n_canaux"] = int(cal["x"].shape[0])
    return dec, lignes, extra, ctx


# ================================================================ référence (CSV du banc 13)
def lire_reference(chemin):
    df = pd.read_csv(chemin)
    return {(str(r.sujet), str(r.ligne), str(r.mesure)): float(r.valeur) for r in df.itertuples()}


def valeurs(lignes, extra):
    """Toutes les valeurs d'un sujet, rangées comme dans le CSV : {(ligne, mesure): valeur}."""
    v = {(ligne, k): float(x) for ligne, mesures in lignes.items() for k, x in mesures.items()}
    v.update({("info", k): float(x) for k, x in extra.items() if isinstance(x, (int, float, np.floating, np.integer, bool))})
    return v


def comparer_valeurs(attendu, obtenu, ignorer=("secondes", "n_canaux"), tol=1e-9):
    """(nombre comparé, liste des écarts) entre deux dicts {(ligne, mesure): valeur}. Une valeur attendue manquante est un écart."""
    n, ecarts = 0, []
    for cle, x in attendu.items():
        if cle[1] in ignorer:
            continue
        n += 1
        y = obtenu.get(cle)
        if y is None or not (abs(x - y) <= tol or (np.isnan(x) and np.isnan(y))):
            ecarts.append((cle, x, y))
    return n, ecarts


# ================================================================ section 0
def controles_code(reference, empreinte_ref):
    statut, det = b13.controle_parite()
    c = [("parité bench_utils / riemann_utils", statut, det)]
    ok = b13.empreinte(b13.__file__) == EMPREINTE_BANC13
    c.append(("code du banc 13 importé = archive", OK if ok else NON_VERIFIE,
              "banc_essai_13.py inchangé" if ok else "banc_essai_13.py a changé : le restaurer (git) avant tout verdict"))
    if not Path(reference).exists():
        c.append(("référence banc 13", ECHEC, f"fichier absent : {reference}"))
        return c
    ok = b13.empreinte(reference) == empreinte_ref
    try:
        ref = lire_reference(reference)
        c2 = [ref[(s, "C2", "justes")] for s in b13.SUJETS]
        lu = "C2 justes à 59 canaux : " + ", ".join(f"{s} {v:.2f}" for s, v in zip(b13.SUJETS, c2)) + f" (moyenne {np.mean(c2):.2f})"
    except (KeyError, AttributeError, ValueError) as e:
        ok, lu = False, f"illisible ({type(e).__name__} : {e})"
    c.append(("référence banc 13 = CSV de l'audit", OK if ok else NON_VERIFIE, lu))
    return c


def controle_canaux(lettre, cal, evp, canaux):
    nom = f"sujet {lettre} : {len(canaux)} canaux retenus présents"
    try:
        reduire(cal, evp, canaux)
    except b13.ErreurLecture as e:
        return nom, ECHEC, str(e)
    return nom, OK, f"trouvés par leur nom en calibration et en évaluation, sur {len(cal['clab'])}"


def controles_calcules(res, extra, lettres, ref, canaux):
    """Étape B : les contrôles calculés du banc 13, puis ceux propres au banc 14."""
    ctl = []
    for s in lettres:
        e, cible = extra[s], b13.bu.REGLAGES.cible_fa + b13.TOLERANCE_FA_CAL
        ctl += [(f"sujet {s} : causalité du flux d'évaluation", OK if e["futur"] < 1e-8 else ECHEC, f"écart {e['futur']:.1e} (< 1e-8)"),
                (f"sujet {s} : grille des décisions = grille nominale", OK if e["ecart_grille"] == 0 else ECHEC, f"écart {e['ecart_grille']:.1e}"),
                (f"sujet {s} : repos de calibration >= {b13.REPOS_CAL_MIN} min", OK if e["repos_cal_min"] >= b13.REPOS_CAL_MIN else ECHEC,
                 f"{e['repos_cal_min']:.1f} min"),
                (f"sujet {s} : fausses/min du seuil sur ce repos", OK if e["fa_cal"] <= cible else ECHEC, f"{e['fa_cal']:.2f} (<= {cible:.2f})"),
                (f"sujet {s} : chaque décision dans exactement une zone", OK if e["zones_ok"] else ECHEC, f"{sum(e['min_' + z] for z in b13.ZONES):.1f} min notées"),
                (f"sujet {s} : hasard décalage 0 = mesure directe", OK if abs(res[s]["R1"]["controle_hasard_zero"]) < 1e-9 else ECHEC,
                 f"écart {res[s]['R1']['controle_hasard_zero']:.1e}"),
                (f"sujet {s} : C2 respecte son budget de 2,0 fausses/min", OK if res[s]["C2"]["fausses_min"] <= 2.0 + 1e-9 else ECHEC,
                 f"{res[s]['C2']['fausses_min']:.3f}"),
                (f"sujet {s} : décodage à {len(canaux)} canaux", OK if e["n_canaux"] == len(canaux) else ECHEC, f"{e['n_canaux']:.0f} canaux")]
        attendu = {("info", k): ref.get((s, "info", k), np.inf) for k in INVARIANTS_INFO}
        attendu.update({("R1", k): ref.get((s, "R1", k), np.inf) for k in INVARIANTS_R1})
        n, ecarts = comparer_valeurs(attendu, valeurs(res[s], e))
        ctl.append((f"sujet {s} : zones, imageries et repos de calibration identiques au banc 13", OK if not ecarts else ECHEC,
                    f"{n} grandeurs indépendantes des canaux" if not ecarts else f"{len(ecarts)} écart(s) : {ecarts[:3]}"))
    n_signe = sum(extra[s]["signe_pct"] >= 50 for s in lettres)
    ctl.append(("signe des classes : côté bien lu >= 50 % pour >= 3 sujets sur 4", OK if n_signe >= 3 else ECHEC,
                ", ".join(f"{s} {extra[s]['signe_pct']:.1f} %" for s in lettres)))
    return ctl


# ================================================================ critère et affichage
def verdict_14b(c2_14, c2_13):
    """(réussi, moyenne à 17 canaux, nombre de sujets en hausse STRICTE). Critère figé."""
    c2_14, c2_13 = np.asarray(c2_14, float), np.asarray(c2_13, float)
    moyenne, hausses = float(c2_14.mean()), int((c2_14 > c2_13 + 1e-9).sum())
    return bool(moyenne >= CIBLE_C2 - 1e-9 and hausses >= MIN_HAUSSES), moyenne, hausses


def alerte_cote(signe_14, signe_13):
    """Vrai si le côté bien lu baisse de 5 points ou plus en moyenne, ou de 10 points ou plus chez un sujet (information)."""
    d = np.asarray(signe_14, float) - np.asarray(signe_13, float)
    return bool(d.mean() <= -ALERTE_SIGNE_MOYEN + 1e-9 or d.min() <= -ALERTE_SIGNE_SUJET + 1e-9)


def comparaison(res, extra, ref, lettres):
    """[(grandeur, valeurs à 59 canaux, valeurs à 17 canaux, décimales)] sujet par sujet."""
    old = lambda l, m: [ref[(s, l, m)] for s in lettres]
    new = lambda l, m: [extra[s][m] if l == "info" else res[s][l][m] for s in lettres]
    cote = lambda j, d: [100 * a / b if b else np.nan for a, b in zip(j, d)]
    t = [("C2 justes % (JUGÉ)", old("C2", "justes"), new("C2", "justes"), 1),
         ("C2 hasard %", old("C2", "hasard"), new("C2", "hasard"), 1),
         ("C2 détection %", old("C2", "detection"), new("C2", "detection"), 1),
         ("C2 côté juste si détecté", cote(old("C2", "justes"), old("C2", "detection")), cote(new("C2", "justes"), new("C2", "detection")), 0),
         ("AUC détecteur calib.", old("info", "auc_cal"), new("info", "auc_cal"), 3),
         ("AUC détecteur éval.", old("info", "auc_eval"), new("info", "auc_eval"), 3),
         ("côté bien lu % (suivi)", old("info", "signe_pct"), new("info", "signe_pct"), 1),
         ("R1 justes %", old("R1", "justes"), new("R1", "justes"), 1),
         ("R1 fausses/min", old("R1", "fausses_min"), new("R1", "fausses_min"), 2),
         ("seuil R1", old("R1", "seuil"), new("R1", "seuil"), 3)]
    return t


def afficher_comparaison(t, lettres):
    print("\n--- Écarts appariés : banc 13 (59 canaux) -> banc 14B (17 canaux) ; dernière colonne : écart moyen (14B - 13) ---")
    print(f"{'grandeur':<26}" + "".join(f"{s:>15}" for s in lettres) + f"{'moyenne':>17}{'écart':>9}")
    for nom, a, b, n in t:
        cases = [f"{x:.{n}f}->{y:.{n}f}" for x, y in zip(a, b)]
        moy = f"{np.mean(a):.{n}f}->{np.mean(b):.{n}f}"
        print(f"{nom:<26}" + "".join(f"{c:>15}" for c in cases) + f"{moy:>17}{np.mean(b) - np.mean(a):>+9.{n}f}")


def afficher_details(res, extra, lettres):
    """Le détail du banc 13, avec le seul en-tête « perdues bloc. » corrigé (même longueur : l'alignement ne bouge pas)."""
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        b13.afficher_details(res, extra, lettres)
    print(tampon.getvalue().replace(ENTETE_FAUX, ENTETE_JUSTE), end="")


def afficher_verdict(res, extra, t, lettres):
    par_nom = {nom: (a, b) for nom, a, b, _ in t}
    c2_13, c2_14 = par_nom["C2 justes % (JUGÉ)"]
    reussi, moyenne, hausses = verdict_14b(c2_14, c2_13)
    print(f"\n=== VERDICT 14B (critère figé) : {'RÉUSSI' if reussi else 'NON RÉUSSI'} ===")
    print(f"  C2 justes moyen : {moyenne:.2f} % (exigé >= {CIBLE_C2:.0f} ; banc 13 : {np.mean(c2_13):.2f}) -> {'oui' if moyenne >= CIBLE_C2 - 1e-9 else 'non'}")
    print(f"  sujets en hausse sur C2 : {hausses}/{len(lettres)} (exigé >= {MIN_HAUSSES}) -> {'oui' if hausses >= MIN_HAUSSES else 'non'}")
    fa, ju = [res[s]["R1"]["fausses_min"] for s in lettres], [res[s]["R1"]["justes"] for s in lettres]
    reserve = b13.reserves(extra, lettres)
    print(f"R1 à côté (échelle figée du banc 13 ; ne change pas le verdict 14B) : {b13.verdict(fa, ju)}{' — AVEC RÉSERVE ' + str(reserve) if reserve else ''}")
    print(f"  fausses/min : moyenne {np.mean(fa):.4f} ({', '.join(f'{s} {v:.4f}' for s, v in zip(lettres, fa))}) ; "
          f"sujets <= {b13.CIBLE_TIENT} : {sum(v <= b13.CIBLE_TIENT + 1e-9 for v in fa)}/{len(fa)} ; justes moyens {np.mean(ju):.2f} %")
    s13, s14 = par_nom["côté bien lu % (suivi)"]
    print(f"Côté (information) : {np.mean(s13):.1f} % -> {np.mean(s14):.1f} %"
          + (f" ; ALERTE CÔTÉ (baisse >= {ALERTE_SIGNE_MOYEN:.0f} pts en moyenne ou >= {ALERTE_SIGNE_SUJET:.0f} pts chez un sujet)" if alerte_cote(s14, s13) else " ; pas d'alerte"))
    print("Exploratoire : le jeu 1 a déjà été vu. Aucune adoption sans une validation sur un jeu jamais vu.")


def ecrire_csv(res, extra, sortie):
    rows = [(s, ligne, k, x) for s in res for (ligne, k), x in valeurs(res[s], extra[s]).items()]
    fichier = Path(sortie) / NOM_CSV
    pd.DataFrame(rows, columns=["sujet", "ligne", "mesure", "valeur"]).to_csv(fichier, index=False)
    return fichier


# ================================================================ mode --sujets
def sujets(dossier, sortie, lettres, reference=REFERENCE, n_canaux=b13.N_CANAUX, canaux=CANAUX, empreinte_ref=EMPREINTE_REFERENCE):
    t0 = time.time()
    if Path(sortie).resolve() == Path(reference).resolve().parent:
        print("La sortie du banc 14 ne doit pas être le dossier de la référence (banc 13). Rien n'a été fait.")
        return 1
    print("=== 0. CONTRÔLES (étape A : code, référence, fichiers) ===")
    controles, charges = controles_code(reference, empreinte_ref), {}
    for s in lettres:
        try:
            charges[s] = b13.charger_sujet(s, dossier)
            cal, evp = charges[s]
            controles += b13.controles_donnees(s, cal, evp, b13.cfg_sujet(cal["classes"]), n_canaux)
            controles.append(controle_canaux(s, cal, evp, canaux))
        except b13.ErreurLecture as e:
            controles.append((f"sujet {s} : fichiers", ECHEC, str(e)))
    controles.append(("couverture : 4 sujets sur 4 lus", OK if len(charges) == len(b13.SUJETS) == len(lettres) else ECHEC,
                      f"{len(charges)} lus sur {len(b13.SUJETS)} attendus"))
    b13.afficher_controles(controles)
    if any(st != OK for _, st, _ in controles):
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape A). Rien n'a été décodé. Envoyer cet affichage.")
        return 1

    noms = charges[lettres[0]][0]["clab"]
    print(f"\nCanaux donnés au décodeur ({len(canaux)}, choisis par leur nom) : {', '.join(canaux)}")
    print(f"Canaux écartés ({len(noms) - len(canaux)}) : {', '.join(n for n in noms if n not in canaux)}")
    print(f"Liste nfo.clab identique chez les {len(lettres)} sujets : {'oui' if all(charges[s][0]['clab'] == noms for s in lettres) else 'non (sans effet : choix par nom)'}")

    print("\n=== 1. DÉCODAGE ET NOTATION (aucune étiquette d'évaluation n'est lue avant d'avoir décodé) ===")
    ref = lire_reference(reference)
    Path(sortie).mkdir(parents=True, exist_ok=True)
    res, extra = {}, {}
    for s in lettres:
        cal, evp = charges.pop(s)
        dec, res[s], extra[s], ctx = traiter_sujet(cal, evp, canaux)
        c = dec["cal"]
        np.savez_compressed(Path(sortie) / f"flux14_sujet{s}.npz", u=dec["u"], p_det=dec["p_det"], p1=dec["p1"], zone=ctx["zone"].astype(str),
                            essai=ctx["essai"], periode=ctx["periode"], est_note=ctx["est_note"], tirs_r1=ctx["tirs_r1"],
                            cal_score=c["score"], cal_u=c["u"], cal_run=c["run"], cal_zone=c["zone_brut"].astype(str), cal_periode=c["periode"])
        print(f"  sujet {s} : {extra[s]['n_canaux']} canaux, {extra[s]['n_imageries']} imageries d'évaluation, seuil R1 {dec['seuil_r1']:.3f}, "
              f"décodé en {dec['secondes'] / 60:.1f} min", flush=True)
        del dec, ctx, c, cal, evp

    print("\n=== 0. CONTRÔLES (étape B : calculés) ===")
    ctl = controles_calcules(res, extra, lettres, ref, canaux)
    b13.afficher_controles(ctl)
    verdict_ok = all(st == OK for _, st, _ in ctl)
    if not verdict_ok:
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape B). Résultats écrits pour audit seulement.")

    fichier = ecrire_csv(res, extra, sortie)
    b13.tableau(res, extra, lettres)
    afficher_details(res, extra, lettres)
    t = comparaison(res, extra, ref, lettres)
    afficher_comparaison(t, lettres)
    print(f"\nCSV : {fichier}  ({(time.time() - t0) / 60:.1f} min au total)")
    if not verdict_ok:
        return 2
    afficher_verdict(res, extra, t, lettres)
    return 0


# ================================================================ mode --controle (facultatif)
def controle(dossier, reference, lettre, n_canaux=b13.N_CANAUX, empreinte_ref=EMPREINTE_REFERENCE):
    """Rejoue un sujet avec TOUS les canaux, par le même chemin que --sujets, et compare chaque valeur au CSV du banc 13."""
    print(f"=== CONTRÔLE facultatif : sujet {lettre}, tous les canaux, contre le CSV du banc 13 ===")
    ctl = controles_code(reference, empreinte_ref)
    try:
        cal, evp = b13.charger_sujet(lettre, dossier)
        ctl += b13.controles_donnees(lettre, cal, evp, b13.cfg_sujet(cal["classes"]), n_canaux)
    except b13.ErreurLecture as e:
        ctl.append((f"sujet {lettre} : fichiers", ECHEC, str(e)))
    b13.afficher_controles(ctl)
    if any(st != OK for _, st, _ in ctl):
        print("Contrôle impossible.")
        return 1
    _, lignes, extra, _ = traiter_sujet(cal, evp, None)
    ref = lire_reference(reference)
    n, ecarts = comparer_valeurs({(l, m): v for (s, l, m), v in ref.items() if s == lettre}, valeurs(lignes, extra))
    ok = n > 0 and not ecarts
    print(f"  [{OK if ok else ECHEC}] sujet {lettre} à {extra['n_canaux']} canaux : {n} valeurs comparées, {len(ecarts)} écart(s) > 1e-9"
          + (f" ; premiers : {ecarts[:5]}" if ecarts else f" ; décodé en {extra['secondes'] / 60:.1f} min"))
    return 0 if ok else 2


# ================================================================ mode --autotest (simulation)
MONTAGE_2A = ("Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
              "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz")          # relevé dans moabb 1.7.2, BNCI2014_001
# 59 noms pour la SIMULATION seulement (de mémoire) : les vrais sont lus dans nfo.clab et vérifiés par la section 0.
NOMS_SIM = ("AF3 AF4 F5 F3 F1 Fz F2 F4 F6 FC5 FC3 FC1 FCz FC2 FC4 FC6 CFC7 CFC5 CFC3 CFC1 CFC2 CFC4 CFC6 CFC8 T7 C5 C3 C1 Cz C2 C4 C6 T8 "
            "CCP7 CCP5 CCP3 CCP1 CCP2 CCP4 CCP6 CCP8 CP5 CP3 CP1 CPz CP2 CP4 CP6 P5 P3 P1 Pz P2 P4 P6 PO1 PO2 O1 O2").split()
PORTEURS_DEDANS = ("FC3", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4")          # le signal planté est sur des canaux RETENUS
PORTEURS_DEHORS = ("F3", "Fz", "F4", "P3", "Pz", "P4", "O1", "O2")               # le signal planté est sur des canaux ÉCARTÉS


def elargir(s8, porteurs, graine):
    """Sujet simulé à 59 canaux : les 8 canaux du simulateur du banc 13 placés aux noms `porteurs`, les autres = bruit indépendant."""
    rng = np.random.default_rng(graine)
    ou = [NOMS_SIM.index(n) for n in porteurs]

    def grand(c8):
        x = np.clip(np.rint(rng.standard_normal((len(c8), len(NOMS_SIM))) * 600), -30000, 30000).astype(np.int16)
        x[:, ou] = c8
        return x

    return dict(s8, cnt_cal=grand(s8["cnt_cal"]), cnt_ev=grand(s8["cnt_ev"]), clab=list(NOMS_SIM))


def restreindre(s, noms):
    """Le même sujet simulé dont les FICHIERS ne contiennent que `noms` (sert à la parité)."""
    i = [s["clab"].index(n) for n in noms]
    return dict(s, cnt_cal=s["cnt_cal"][:, i], cnt_ev=s["cnt_ev"][:, i], clab=list(noms))


def muet(f, *args, **kw):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        retour = f(*args, **kw)
    return retour, tampon.getvalue()


def depuis_csv(chemin):
    """(res, extra) reconstruits depuis un CSV de banc."""
    res, extra = {}, {}
    for (s, ligne, k), v in lire_reference(chemin).items():
        (extra.setdefault(s, {}) if ligne == "info" else res.setdefault(s, {}).setdefault(ligne, {}))[k] = v
    return res, extra


def test_liste(T):
    print("\n--- 1. la liste des canaux ---")
    derive = [n for n in MONTAGE_2A if re.fullmatch(r"(FC|C|CP)(\d|z)", n)]
    T.verifier("17 canaux = exactement les FC, C et CP du montage à 22 canaux de 2a (liste redérivée ici), sans doublon",
               list(CANAUX) == derive and len(set(CANAUX)) == 17, f"{len(CANAUX)} canaux ; 153 variables contre 1770 à 59 canaux")
    T.verifier("les 17 noms sont parmi les 59 noms simulés ; CFC, CCP, FC5, FC6, CP5, CP6, T7, T8 sont écartés",
               set(CANAUX) <= set(NOMS_SIM) and not any(n.startswith(("CFC", "CCP")) or n in ("FC5", "FC6", "CP5", "CP6", "T7", "T8") for n in CANAUX))


def test_selection(T):
    print("\n--- 2. sélection par NOM (jamais par position) ---")
    rng = np.random.default_rng(3)
    for essai in range(3):
        ordre_cal = [NOMS_SIM[k] for k in rng.permutation(59)]
        ordre_ev = [NOMS_SIM[k] for k in rng.permutation(59)]
        code = lambda noms: np.array([[NOMS_SIM.index(n)] * 5 for n in noms], float)       # chaque canal porte son propre numéro
        a, b = reduire({"x": code(ordre_cal), "clab": ordre_cal}, {"x": code(ordre_ev), "clab_ev": ordre_ev}, CANAUX)
        attendu = [NOMS_SIM.index(n) for n in CANAUX]
        T.verifier(f"ordre des canaux mélangé (essai {essai + 1}) : bonnes lignes, dans l'ordre de la liste, calibration ET évaluation",
                   a["x"][:, 0].tolist() == attendu and b["x"][:, 0].tolist() == attendu and a["clab"] == list(CANAUX) == b["clab_ev"])
    for nom, clab in (("canal absent", [n for n in NOMS_SIM if n != "Cz"]), ("canal en double", list(NOMS_SIM) + ["C3"]),
                      ("casse différente (CZ)", [n.upper() if n == "Cz" else n for n in NOMS_SIM])):
        try:
            indices_canaux(clab, CANAUX, "test")
            T.verifier(f"refusé : {nom}", False)
        except b13.ErreurLecture as e:
            T.verifier(f"refusé : {nom}", True, str(e)[:70])


def test_verdict(T):
    print("\n--- 3. critère 14B et alerte côté : les bords ---")
    ref = [22.35, 39.13, 31.74, 23.48]
    cas = [([40, 40, 40, 40], ref, True, "moyenne 40,00 et 4 hausses"), ([39.99] * 4, ref, False, "moyenne 39,99"),
           ([60, 60, 31.74, 23.48], ref, False, "moyenne haute mais 2 hausses seulement (égalité = pas une hausse)"),
           ([60, 60, 60, 10], ref, True, "3 hausses, 1 baisse, moyenne 47,5"), ([30, 45, 35, 30], ref, False, "4 hausses, moyenne 35"),
           ([60, 39.13, 60, 10], ref, False, "2 hausses, 1 égalité, 1 baisse")]
    for c14, c13, attendu, nom in cas:
        T.verifier(f"{nom} -> {'RÉUSSI' if attendu else 'NON RÉUSSI'}", verdict_14b(c14, c13)[0] == attendu)
    base = [80.0, 60.0, 75.0, 88.0]
    for c14, attendu, nom in (([80, 60, 75, 88], False, "aucun changement"), ([76, 56, 71, 84], False, "-4 partout"),
                              ([75, 55, 70, 83], True, "-5 partout"), ([80, 50, 75, 88], True, "-10 chez un sujet"),
                              ([80, 50.5, 75, 88], False, "-9,5 chez un sujet"), ([90, 70, 85, 98], False, "hausse de 10")):
        T.verifier(f"alerte côté : {nom} -> {attendu}", alerte_cote(c14, base) == attendu)


def test_affichage(T):
    print("\n--- 4. en-tête « perdues bloc. » et lecture de la référence ---")
    T.verifier("en-tête corrigé = ordre réel des nombres (neutre/mains/traine/repos/pause), même longueur que l'ancien",
               ENTETE_JUSTE == "(neutre/mains/traine/repos/pause)" and len(ENTETE_JUSTE) == len(ENTETE_FAUX))
    r = {k: 0 for k in ("fausses_n", "traine_n", "doublons_n", "neutre_n", "pause_n", "perdues_blocage", "n_court", "n_long")}
    r.update({k: 0.0 for k in ("non_voulues_min", "fa_pause_min", "justes_court", "justes_long", "latence_s", "minutes_repos_comptees",
                               "fausses_min", "justes", "hasard")})
    r.update({f"perdues_par_{z}": i + 1 for i, z in enumerate(("neutre", "mains", "traine", "repos", "pause"))})
    e = {k: 1.0 for k in ("minutes_repos_eval", "repos_cal_min", "repos_cal_compte_min", "repos_cal_compte_pauses_min", "repos_cal_hp_min",
                          "repos_cal_compte_hp_min", "fa_cal", "fa_cal_hp", "signe_pct", "secondes", "n_imageries")}
    e.update({"min_" + z: 1.0 for z in b13.ZONES})
    _, sortie = muet(afficher_details, {"a": {"R1": r}}, {"a": e}, ("a",))
    T.verifier("affichage : neutre=1, mains=2, traine=3, repos=4, pause=5 imprimés « (1/2/3/4/5) » sous l'en-tête corrigé",
               "(1/2/3/4/5)" in sortie and ENTETE_JUSTE in sortie and ENTETE_FAUX not in sortie)
    ref = {(s, l, m): v for i, s in enumerate("abfg") for l, m, v in (("C2", "justes", 20 + i), ("C3", "justes", 90 + i), ("C2", "hasard", 5),
           ("C2", "detection", 40), ("info", "auc_cal", .6), ("info", "auc_eval", .7), ("info", "signe_pct", 80), ("R1", "justes", 11),
           ("R1", "fausses_min", 1), ("R1", "seuil", .9))}
    res = {s: {"C2": {"justes": 30 + i, "hasard": 6, "detection": 50}, "R1": {"justes": 12, "fausses_min": 2, "seuil": .8}} for i, s in enumerate("abfg")}
    ex = {s: {"auc_cal": .65, "auc_eval": .75, "signe_pct": 81} for s in "abfg"}
    t = comparaison(res, ex, ref, tuple("abfg"))
    T.verifier("écarts appariés : C2 (pas C3) lu dans la référence, à gauche le banc 13 et à droite le banc 14",
               t[0][1] == [20, 21, 22, 23] and t[0][2] == [30, 31, 32, 33] and t[3][2][0] == 60)
    _, sortie = muet(afficher_comparaison, t, tuple("abfg"))
    T.verifier("écart moyen affiché = banc 14 - banc 13 (+10.0)", "+10.0" in sortie, "")


def test_code(T):
    print("\n--- 5. empreintes du code importé ---")
    st, det = b13.controle_parite()
    T.verifier("bench_utils.py et riemann_utils.py = version validée", st == OK, det[:80])
    T.verifier("banc_essai_13.py = archive du verdict", b13.empreinte(b13.__file__) == EMPREINTE_BANC13)


def test_bout_en_bout(T, tmp):
    print("\n--- 6. bout en bout : 4 sujets simulés à l'échelle réelle, 59 canaux dont 17 retenus ---")
    paires = {"a": ("left", "foot"), "b": ("left", "right"), "f": ("left", "foot"), "g": ("left", "right")}
    d8, d59, sim8, sim59 = tmp / "c8", tmp / "c59", {}, {}
    for i, (s, classes) in enumerate(paires.items()):
        sim8[s] = b13.fabriquer_sujet(10 + i, classes, effet=2.0)
        sim59[s] = elargir(sim8[s], PORTEURS_DEDANS, 100 + i)
        b13.ecrire_fichiers(d8, s, sim8[s])
        b13.ecrire_fichiers(d59, s, sim59[s])
    print("  fichiers simulés écrits ; référence simulée (code du banc 13, 8 canaux)...", flush=True)
    code, _ = muet(b13.sujets, d8, tmp / "ref", b13.SUJETS, n_canaux=8)
    ref_csv = tmp / "ref" / "resultats_banc_essai_test13.csv"
    T.verifier("référence simulée produite par le banc 13", code == 0 and ref_csv.exists())
    h = b13.empreinte(ref_csv)
    print("  banc 14 sur les fichiers à 59 canaux...", flush=True)
    code, sortie = muet(sujets, d59, tmp / "res", b13.SUJETS, reference=ref_csv, empreinte_ref=h)
    csv = tmp / "res" / NOM_CSV
    T.verifier("--sujets : code 0, section 0 entièrement OK, CSV et 4 fichiers de flux écrits",
               code == 0 and "[ÉCHEC]" not in sortie and csv.exists() and len(list((tmp / "res").glob("flux14_sujet*.npz"))) == 4, f"code {code}")
    if code != 0:
        print(sortie)
        return
    res, extra = depuis_csv(csv)
    T.verifier("chaque sujet est décodé à 17 canaux", all(extra[s]["n_canaux"] == 17 for s in b13.SUJETS))
    T.verifier("signal planté sur des canaux retenus : AUC du détecteur > 0,8 et côté > 70 %",
               all(extra[s]["auc_eval"] > 0.8 and extra[s]["signe_pct"] > 70 for s in b13.SUJETS),
               ", ".join(f"{s} {extra[s]['auc_eval']:.2f}/{extra[s]['signe_pct']:.0f}%" for s in b13.SUJETS))
    ref = lire_reference(ref_csv)
    c14, c13 = [res[s]["C2"]["justes"] for s in b13.SUJETS], [ref[(s, "C2", "justes")] for s in b13.SUJETS]
    mot = "RÉUSSI" if np.mean(c14) >= 40 and sum(x > y for x, y in zip(c14, c13)) >= 3 else "NON RÉUSSI"
    T.verifier("verdict affiché = critère recalculé à part depuis les deux CSV", f"VERDICT 14B (critère figé) : {mot} ===" in sortie,
               f"C2 {np.mean(c13):.1f} -> {np.mean(c14):.1f} : {mot}")
    T.verifier("affichage : en-tête corrigé, R1 à côté, côté, écarts appariés",
               ENTETE_JUSTE in sortie and ENTETE_FAUX not in sortie and all(m in sortie for m in ("R1 à côté", "Côté (information)", "Écarts appariés", "Exploratoire")))
    for s in b13.SUJETS:
        T.verifier(f"sujet {s} : invariants (zones, imageries, repos de calibration) identiques à la référence",
                   all(abs(extra[s][k] - ref[(s, "info", k)]) < 1e-9 for k in INVARIANTS_INFO))

    print("  parité : 59 canaux + sélection = code du banc 13 sur des fichiers à 17 canaux...", flush=True)
    b13.ecrire_fichiers(tmp / "c17", "b", restreindre(sim59["b"], CANAUX))
    cal, evp = b13.charger_sujet("b", tmp / "c17")
    cfg = b13.cfg_sujet(cal["classes"])
    dec = b13.decoder_sujet(cal, evp, cfg)
    lignes, ex, _ = b13.noter_sujet(dec, evp["lab"], evp["sf"], cfg)
    ex.update({k: dec[k] for k in CLES_DECODAGE})
    n, ecarts = comparer_valeurs({(l, m): v for (s, l, m), v in lire_reference(csv).items() if s == "b"}, valeurs(lignes, ex))
    n_attendu = sum(1 for s, _, m in ref if s == "b" and m != "secondes")            # tout ce qu'un banc 13 écrit pour un sujet
    T.verifier("PARITÉ : la seule différence avec le banc 13 est le choix des canaux", n == n_attendu > 200 and not ecarts,
               f"{n} valeurs sur {n_attendu}, {len(ecarts)} écart(s) {ecarts[:2]}")

    print("  signal planté sur des canaux ÉCARTÉS...", flush=True)
    b13.ecrire_fichiers(tmp / "dehors", "b", elargir(sim8["b"], PORTEURS_DEHORS, 101))
    cal, evp = b13.charger_sujet("b", tmp / "dehors")
    _, _, ex_17, _ = traiter_sujet(cal, evp, CANAUX)
    _, _, ex_8, _ = traiter_sujet(cal, evp, PORTEURS_DEHORS)
    T.verifier("avec les 17 canaux retenus : hasard (les canaux écartés ne sont vraiment pas lus)",
               ex_17["auc_eval"] < 0.6 and 35 < ex_17["signe_pct"] < 65, f"AUC {ex_17['auc_eval']:.2f}, côté {ex_17['signe_pct']:.0f} %")
    T.verifier("contrôle positif : en lisant les canaux porteurs, le signal est bien dans le fichier",
               ex_8["auc_eval"] > 0.8 and ex_8["signe_pct"] > 70, f"AUC {ex_8['auc_eval']:.2f}, côté {ex_8['signe_pct']:.0f} %")

    print("  mode --controle et contrôles négatifs...", flush=True)
    code, texte = muet(controle, d8, ref_csv, "b", n_canaux=8, empreinte_ref=h)
    T.verifier("--controle : même sujet, tous les canaux -> identique au CSV de référence", code == 0, texte.strip().splitlines()[-1][:110])
    df = pd.read_csv(ref_csv)
    df.loc[(df.sujet == "b") & (df.ligne == "C2") & (df.mesure == "justes"), "valeur"] += 0.5
    df.to_csv(tmp / "ref_fausse.csv", index=False)
    code, _ = muet(controle, d8, tmp / "ref_fausse.csv", "b", n_canaux=8, empreinte_ref=b13.empreinte(tmp / "ref_fausse.csv"))
    T.verifier("--controle : une valeur de référence modifiée de 0,5 -> ÉCHEC", code == 2, f"code {code}")
    for cle, delta, s_vise in ((("a", "info", "min_repos"), 0.1, "a"), (("g", "R1", "n_court"), 1, "g")):
        faux = dict(ref)
        faux[cle] = faux[cle] + delta
        ctl = controles_calcules(res, extra, b13.SUJETS, faux, CANAUX)
        mauvais = [nom for nom, st, _ in ctl if st != OK]
        T.verifier(f"étape B : invariant {cle} modifié -> ce contrôle et lui seul échoue",
                   mauvais == [f"sujet {s_vise} : zones, imageries et repos de calibration identiques au banc 13"], str(mauvais))
    abime = {s: dict(extra[s]) for s in extra}
    abime["f"]["n_canaux"] = 59
    mauvais = [nom for nom, st, _ in controles_calcules(res, abime, b13.SUJETS, ref, CANAUX) if st != OK]
    T.verifier("étape B : décodage à 59 canaux chez un sujet -> ÉCHEC", mauvais == ["sujet f : décodage à 17 canaux"], str(mauvais))
    code, texte = muet(sujets, d59, tmp / "res_h", b13.SUJETS, reference=ref_csv, empreinte_ref="0" * 64)
    T.verifier("référence non conforme -> AUCUN verdict, code 1, rien n'est écrit", code == 1 and not (tmp / "res_h").exists() and "AUCUN VERDICT" in texte)
    code, _ = muet(sujets, d59, tmp / "ref", b13.SUJETS, reference=ref_csv, empreinte_ref=h)
    T.verifier("sortie = dossier de la référence -> refusé (le CSV du banc 13 ne peut pas être écrasé)", code == 1 and b13.empreinte(ref_csv) == h)
    b13.ecrire_fichiers(d59, "f", dict(sim59["f"], clab=["XX" if n == "Cz" else n for n in NOMS_SIM]))
    code, texte = muet(sujets, d59, tmp / "res_c", b13.SUJETS, reference=ref_csv, empreinte_ref=h)
    T.verifier("canal Cz absent chez un sujet -> AUCUN verdict, code 1, aucun CSV", code == 1 and "Cz" in texte and not (tmp / "res_c" / NOM_CSV).exists(), f"code {code}")
    print(f"  temps de décodage à 17 canaux ici : " + ", ".join(f"{s} {extra[s]['secondes']:.0f} s" for s in b13.SUJETS))


def autotest():
    T = b13.Test()
    t0 = time.time()
    print("=== AUTOTEST banc 14B (simulation : aucun fichier réel lu) ===")
    test_liste(T)
    test_selection(T)
    test_verdict(T)
    test_affichage(T)
    test_code(T)
    with tempfile.TemporaryDirectory() as tmp:
        test_bout_en_bout(T, Path(tmp))
    print(f"\n{len(T.lignes) - T.echecs}/{len(T.lignes)} contrôles OK en {(time.time() - t0) / 60:.1f} min")
    print("AUTOTEST OK" if T.echecs == 0 else f"AUTOTEST ÉCHEC ({T.echecs})")
    return 0 if T.echecs == 0 else 1


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--autotest", action="store_true", help="simulation : le script se teste lui-même (sans données)")
    mode.add_argument("--sujets", nargs="*", metavar="LETTRE", help="le banc complet (défaut : a b f g)")
    mode.add_argument("--controle", choices=b13.SUJETS, metavar="LETTRE", help="facultatif : un sujet à 59 canaux contre le CSV du banc 13")
    ap.add_argument("--dossier", default=str(b13.DOSSIER))
    ap.add_argument("--sortie", default=str(SORTIE))
    ap.add_argument("--reference", default=str(REFERENCE))
    a = ap.parse_args()
    if a.autotest:
        return autotest()
    if a.controle:
        return controle(a.dossier, a.reference, a.controle)
    return sujets(a.dossier, a.sortie, tuple(a.sujets) if a.sujets else b13.SUJETS, reference=a.reference)


if __name__ == "__main__":
    sys.exit(main())
