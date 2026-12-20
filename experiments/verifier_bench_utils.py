"""
verifier_bench_utils.py  --  PARITÉ : `src/bench_utils.py` donne-t-il EXACTEMENT les mêmes nombres que les bancs 7 à 12 ?

Objectif (une phrase) : prouver que le refactor ne change rien au calcul, avant d'écrire le moindre banc 13.

Le même scénario (préparation, flux, D0, côté, fenêtres d'écoute, seuils appris, vrai repos, courbes, flux libre) est
lancé deux fois sur les mêmes entrées : avec les fonctions ARCHIVÉES des bancs 7 à 12, puis avec `src/bench_utils.py`.
Chaque nombre produit doit être identique à moins de 1e-9. Aucun banc archivé n'est modifié.

    python -m experiments.verifier_bench_utils --autotest      # ~3-4 min, sans données : 3 formes de signal simulées
    python -m experiments.verifier_bench_utils --sujets 1      # quelques minutes, EEG réel : archives, bench_utils ET
                                                               # fichiers déjà produits (flux10/11/12, CSV des bancs 8 à 12)
Sorties : affichage seul (rien n'est écrit). Renvoyer l'affichage complet.

`--autotest` contrôle aussi les jeux à 2 classes sans pieds/langue (`pieds_langue=()`, BCI IV jeu 1) : tout ce qui ne dépend
que des classes de l'utilisateur doit rester identique à la session à 4 classes.

Section 0 = tout `OK` (`ÉCHEC` ou `NON VÉRIFIÉ` : la parité n'est pas prouvée, ne brancher aucun banc dessus).
"""
import argparse
import ast
import importlib
import inspect
import sys
import time
import traceback
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src import bench_utils as bu
from src.bench_utils import BUDGETS, REGLAGES, SENS, Reglages

warnings.filterwarnings("ignore")

TOL = 1e-9
DOSSIER = Path(__file__).resolve().parents[1] / "results"
PLIS = (("feet", "tongue"), ("tongue", "feet"))        # (classe apprise par D1 au banc 10b, classe testée)
CONDITIONS_TEST = ("ouverts", "fermes", "mouvements")   # clés des runs de repos (comme le banc 11)
CLASSES_2A = ("left_hand", "right_hand", "feet", "tongue")

# fonction -> banc archivé où elle est définie
ARCHIVES = {
    "filtrer": "banc_essai_7", "reechantillonner": "banc_essai_7", "segments_essais": "banc_essai_7",
    "cov_essais": "banc_essai_7", "cov_flux": "banc_essai_7", "recentrer": "banc_essai_7",
    "recentrage_glissant": "banc_essai_7", "references_flux": "banc_essai_7", "recentrer_chacun": "banc_essai_7",
    "modele": "banc_essai_7",
    "flux_decisions": "banc_essai_8", "situer": "banc_essai_8", "donnees_detecteurs": "banc_essai_8",
    "detecteur": "banc_essai_8", "scores_hors_pli": "banc_essai_8", "lisser": "banc_essai_8",
    "declencher": "banc_essai_8", "fausses_par_minute": "banc_essai_8", "choisir_seuil": "banc_essai_8",
    "periode_notee": "banc_essai_8", "controle_futur": "banc_essai_8",
    "fenetres": "banc_essai_10a", "decalee": "banc_essai_10a", "scores_fenetres": "banc_essai_10a",
    "repondre": "banc_essai_10a", "mesures": "banc_essai_10a", "courbe": "banc_essai_10a",
    "meilleur": "banc_essai_10a",
    "seuil_appris": "banc_essai_10b",
    "decisions_brutes": "banc_essai_11", "blocs": "banc_essai_11", "scorer_repos": "banc_essai_11",
    "maxima_blocs": "banc_essai_11", "acceptation_repos": "banc_essai_11", "fausses_min_repos": "banc_essai_11",
    "reference_amorcee": "banc_essai_11", "courbe_repos": "banc_essai_11",
    "seuil_sur_blocs": "banc_essai_12", "seuil_flux": "banc_essai_12",
}
# réglage de bench_utils -> (banc archivé, nom de la constante) : les défauts doivent être EXACTEMENT les constantes
CONSTANTES = {
    "bande": ("banc_essai_7", "BANDE"), "fs_cible": ("banc_essai_7", "FS"), "duree_s": ("banc_essai_7", "DUREE_S"),
    "pas_flux_s": ("banc_essai_7", "PAS_FLUX_S"), "memoire_s": ("banc_essai_7", "MEMOIRE_S"),
    "fenetre_essais": ("banc_essai_7", "FENETRE_ESSAIS"), "n_calib": ("banc_essai_7", "N_CALIB"),
    "t_ref": ("banc_essai_7", "T_REF"), "instants": ("banc_essai_7", "INSTANTS"),
    "gauche_droite": ("banc_essai_7", "GAUCHE_DROITE"), "pieds_langue": ("banc_essai_7", "PIEDS_LANGUE"),
    "pas_s": ("banc_essai_8", "PAS_S"), "maj_ref_s": ("banc_essai_8", "MAJ_REF_S"),
    "min_flux": ("banc_essai_8", "MIN_FLUX"), "imagerie_s": ("banc_essai_8", "IMAGERIE_S"),
    "refractaire_s": ("banc_essai_8", "REFRACTAIRE_S"), "cible_fa": ("banc_essai_8", "CIBLE_FA"),
    "ouverture_s": ("banc_essai_10a", "OUVERTURE_S"), "cible_seuil": ("banc_essai_10b", "CIBLE_SEUIL"),
    "saut_s": ("banc_essai_11", "SAUT_S"), "n_par_bloc": ("banc_essai_11", "N_PAR_BLOC"),
    "pas_bloc": ("banc_essai_11", "PAS_BLOC"), "cible_flux": ("banc_essai_12", "CIBLE_FLUX"),
}


def module(nom):
    return importlib.import_module(f"experiments.{nom}")


# ---------------------------------------------------------------- les deux implémentations, même interface
class Archives:
    """Les fonctions des bancs 7 à 12, telles qu'archivées (jamais modifiées)."""
    def __init__(self):
        for nom, banc in ARCHIVES.items():
            setattr(self, nom, getattr(module(banc), nom))
        self.cible_seuil = module("banc_essai_10b").CIBLE_SEUIL
        self.budgets = module("banc_essai_10a").BUDGETS

    def preparer(self, ses, x_officiel, y_officiel):
        return module("banc_essai_7").preparer(ses, x_officiel, y_officiel)


class Nouveau:
    """Les mêmes fonctions, prises dans src/bench_utils.py avec la fiche de réglages `cfg`."""
    def __init__(self, cfg=REGLAGES):
        self.cfg = cfg
        for nom in ARCHIVES:
            f = getattr(bu, nom)
            setattr(self, nom, partial(f, cfg=cfg) if "cfg" in inspect.signature(f).parameters else f)
        self.cible_seuil = cfg.cible_seuil
        self.budgets = BUDGETS

    def preparer(self, ses, x_officiel, y_officiel):
        return bu.preparer_session(ses, self.cfg)         # la comparaison au chargeur officiel de 2a reste dans le banc 7


# ---------------------------------------------------------------- comparaison
def ecart(a, b):
    """Plus grand écart absolu entre deux sorties (nombres, tableaux, dictionnaires, textes) ; inf si les formes,
    les NaN ou les textes diffèrent."""
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
            return np.inf
        return max([ecart(a[k], b[k]) for k in a] or [0.0])
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return np.inf
    if a.dtype.kind in "fiub" and b.dtype.kind in "fiub":
        a, b = a.astype(float), b.astype(float)
        if a.size == 0:
            return 0.0
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            return np.inf
        with np.errstate(invalid="ignore"):
            d = np.where(a == b, 0.0, np.abs(a - b))
        d = d[~np.isnan(a)]
        return float(d.max()) if d.size else 0.0
    return 0.0 if np.array_equal(a, b) else np.inf


def comparer(sa, sb):
    """({famille : écart max}, nombre de valeurs comparées) entre deux sorties de `calculer`."""
    familles, n = {}, 0
    for cle in sorted(set(sa) | set(sb)):
        fam = cle.split("|")[0]
        e = ecart(sa[cle], sb[cle]) if cle in sa and cle in sb else np.inf
        familles[fam] = max(familles.get(fam, 0.0), e)
        n += 1
    return familles, n


def resume(familles):
    return " ; ".join(f"{f} {e:.0e}" if e > 0 else f"{f} 0" for f, e in familles.items())


# ---------------------------------------------------------------- le scénario (un sujet, deux sessions)
def calculer(ns, sessions, x_off, y_off, rep, plis=PLIS, futur=True):
    """Tout ce que calculent les bancs 8 à 12 pour un sujet ; identique pour les archives et pour bench_utils.
    `rep[s]` = {condition : {"u", "brut"}} (vrai repos de la session s, {} si absent). Retourne {clé : valeur}."""
    S = {}
    prep = [ns.preparer(sessions[s], x_off[s], y_off[s]) for s in (0, 1)]
    for s, p in enumerate(prep):
        for cle in ("y", "t", "pl", "flux", "ref_tout", "refs_gd", "refs_pl"):
            S[f"prep|S{s}|{cle}"] = p[cle]

    flux, zones, covs_flux = [], [], []
    for s, ses in enumerate(sessions):
        covs_f, fins_f = ns.cov_flux(ses)
        f = ns.flux_decisions(ses, covs_f, fins_f)
        zone, essai = ns.situer(f, ses)
        flux.append(f)
        zones.append(zone)
        covs_flux.append((covs_f, fins_f))
        S[f"flux|S{s}|cov_flux"], S[f"flux|S{s}|fins"] = covs_f, fins_f
        for cle in ("run", "u", "brut", "cov"):
            S[f"flux|S{s}|{cle}"] = f[cle]
        S[f"flux|S{s}|zone"], S[f"flux|S{s}|essai"] = zone.astype(str), essai
        if futur and s == 0:
            S["futur|S0"] = np.array(ns.controle_futur(ses, f))

    for k, (sens, pref) in zip((1, 0), SENS):
        app, test = prep[1 - k], prep[k]
        ses_app, ses_test = sessions[1 - k], sessions[k]
        f_app, f_test = flux[1 - k], flux[k]

        donnees, app_actif = ns.donnees_detecteurs(app, ses_app, f_app, zones[1 - k])
        for nom, (c, y, runs) in donnees.items():
            S[f"det|{pref}|donnees_{nom}_c"], S[f"det|{pref}|donnees_{nom}_y"], S[f"det|{pref}|donnees_{nom}_runs"] = c, y, runs
        S[f"det|{pref}|app_actif"] = app_actif
        d0 = ns.detecteur(*donnees["base"][:2])
        p_det = d0.predict_proba(f_test["cov"])[:, 1]
        p_cote = ns.modele(app_actif, app["y"]).predict_proba(f_test["cov"])[:, 1]
        p_app = ns.scores_hors_pli(donnees["base"], f_app)
        S[f"det|{pref}|p_det"], S[f"det|{pref}|p_cote"], S[f"det|{pref}|p_app"] = p_det, p_cote, p_app
        # détecteur « riche » (exemples de repos + pieds/langue contre mains, classes déséquilibrées : exerce class_weight)
        d_riche = ns.detecteur(*donnees["riche"][:2])
        p_riche = d_riche.predict_proba(f_test["cov"])[:, 1]
        p_app_riche = ns.scores_hors_pli(donnees["riche"], f_app)
        S[f"det|{pref}|p_riche"], S[f"det|{pref}|p_app_riche"] = p_riche, p_app_riche
        S[f"det|{pref}|lisse3"] = ns.lisser(p_det, f_test["run"], 3)

        idx_app, classes_app, _ = ns.fenetres(f_app, ses_app)
        idx, classes, t0 = ns.fenetres(f_test, ses_test)
        S[f"fen|{pref}|idx"], S[f"fen|{pref}|classes"], S[f"fen|{pref}|t0"] = idx, classes, t0
        S[f"fen|{pref}|idx_app"], S[f"fen|{pref}|classes_app"] = idx_app, classes_app

        # banc 10b : D0 jugé (seuil réglé sur la classe testée, cible 15 %)
        for vu, inconnu in plis:
            masque = idx_app[classes_app == inconnu]
            if len(masque) == 0:
                raise RuntimeError(f"Simulation dégénérée : aucune fenêtre notée de la classe {inconnu} (plus d'essais ?)")
            seuil = ns.seuil_appris(p_app, masque, ns.cible_seuil)
            m = ns.mesures(*ns.repondre(p_det, seuil, p_cote, f_test, idx, 0), classes, t0, f_test)
            for mesure in ("juste", "mauvais_cote", "sans_reponse", "latence_s"):
                S[f"10b|{pref}|{vu}|{mesure}"] = m[mesure]
            S[f"10b|{pref}|{vu}|acceptation_testee"] = m[f"acceptation_{inconnu}"]
            S[f"10b|{pref}|{vu}|acceptation_apprise"] = m[f"acceptation_{vu}"]
            S[f"10b|{pref}|{vu}|seuil"] = seuil
            S[f"10b|{pref}|{vu}|acceptation_appris"] = 100 * np.mean(ns.scores_fenetres(p_app, masque).max(axis=1) > seuil)

        # banc 8 (R1) / banc 9 (L0) : règle de déclenchement, seuil appris hors pli
        periode_app = ns.periode_notee(f_app, ses_app)[0]
        periode_test = ns.periode_notee(f_test, ses_test)[0]
        seuil_c = ns.choisir_seuil(ns.lisser(p_app, f_app["run"], 1), f_app, zones[1 - k], periode_app)
        tirs, comptable = ns.declencher(ns.lisser(p_det, f_test["run"], 1), seuil_c, f_test["run"], f_test["u"], zones[k])
        S[f"L0|{pref}|seuil"], S[f"L0|{pref}|tirs"], S[f"L0|{pref}|comptable"] = seuil_c, tirs, comptable
        S[f"L0|{pref}|fa_repos_min"] = ns.fausses_par_minute(tirs, comptable, zones[k], periode_test)
        seuil_r = ns.choisir_seuil(ns.lisser(p_app_riche, f_app["run"], 3), f_app, zones[1 - k], periode_app)
        tirs_r, comptable_r = ns.declencher(ns.lisser(p_riche, f_test["run"], 3), seuil_r, f_test["run"], f_test["u"], zones[k])
        S[f"L0|{pref}|seuil_riche"], S[f"L0|{pref}|tirs_riche"] = seuil_r, tirs_r
        S[f"L0|{pref}|fa_repos_min_riche"] = ns.fausses_par_minute(tirs_r, comptable_r, zones[k], periode_test)

        if not (rep[k] and rep[1 - k]):
            continue
        # banc 11 / 12 : vrai repos
        ref_test, n_ref = ns.reference_amorcee(ses_test, *covs_flux[k])
        rs_test = ns.scorer_repos(rep[k], ref_test, d0)
        rs_app = ns.scorer_repos(rep[1 - k], app["ref_tout"], d0)
        S[f"repos|{pref}|ref"], S[f"repos|{pref}|n_ref"] = ref_test, np.array(n_ref)
        for nom, rs in (("test", rs_test), ("app", rs_app)):
            for cle in ("p", "u", "run", "idx", "cond"):
                S[f"repos|{pref}|{nom}_{cle}"] = rs[cle]
            S[f"repos|{pref}|{nom}_conds"] = np.array(rs["conds"])
            S[f"repos|{pref}|{nom}_maxima"] = ns.maxima_blocs(rs)

        def noter(config, mesure, valeur, cond="-"):
            S[f"csv|{pref}|{config}|{mesure}|{cond}"] = valeur

        seuil_s = ns.seuil_appris(rs_app["p"], rs_app["idx"], ns.cible_seuil)
        S[f"repos|{pref}|seuil_sur_blocs"] = ns.seuil_sur_blocs(rs_app["p"], rs_app["idx"])
        m = ns.mesures(*ns.repondre(p_det, seuil_s, p_cote, f_test, idx, 0), classes, t0, f_test)
        for mesure, valeur in m.items():
            noter("S_repos", mesure, valeur)
        noter("S_repos", "seuil", seuil_s)
        for c, v in ns.acceptation_repos(rs_test, seuil_s).items():
            noter("S_repos", "acceptation_repos", v, c)
        noter("S_repos", "acceptation_appris", 100 * np.mean(ns.maxima_blocs(rs_app) > seuil_s))

        pts = ns.courbe_repos(p_det, p_cote, f_test, idx, classes, t0, rs_test)
        S[f"repos|{pref}|courbe"] = pts
        for budget in ns.budgets:
            acc, juste, s, acc_pl = ns.meilleur(pts, budget)
            for mesure, v in (("acceptation_repos", acc), ("juste", juste), ("seuil", s), ("acceptation_pl", acc_pl)):
                noter(f"CS{budget}", mesure, v)

        noter("S_L0", "seuil", seuil_c)
        for c, v in ns.fausses_min_repos(rs_test, seuil_c).items():
            noter("S_L0", "fa_min", v, c)
        seuil_f = ns.seuil_flux(rs_app, rs_app["p"])
        noter("S_flux", "seuil", seuil_f)
        for c, v in ns.fausses_min_repos(rs_test, seuil_f).items():
            noter("S_flux", "fa_min", v, c)
    return S


DECALAGES_AMORCAGE = tuple(float(d) for d in range(20)) + (-165.0, 330.0, 340.0, 350.0)


def controle_amorcage(ns, ses, covs_f, fins_f):
    """`reference_amorcee` n'est appelée qu'une fois par session dans le scénario : on la rejoue ici pour 24 décalages
    du début des essais notés (toutes les phases du pas de 10 s, le refus « flux trop court », l'oubli au-delà de 480 s).
    Retourne (écart max, nombre de valeurs comparées, plus petit et plus grand nombre de fenêtres de référence)."""
    def sortie(sx):
        try:
            ref, n = sx.reference_amorcee(sx_ses, covs_f, fins_f)
            return {"ref": ref, "n": np.array(n)}, n
        except RuntimeError as e:
            return {"erreur": np.array(str(e))}, None
    pire, compares, tailles = 0.0, 0, []
    for d in DECALAGES_AMORCAGE:
        sx_ses = dict(ses, t_s=ses["t_s"] + d)
        (a, na), (b, nb) = sortie(ns[0]), sortie(ns[1])
        pire, compares = max(pire, ecart(a, b)), compares + 1
        if na is not None:
            tailles.append(na)
    return pire, compares, (min(tailles), max(tailles)) if tailles else (0, 0)


# ---------------------------------------------------------------- données simulées (format de charger_continu, banc 7)
def fabriquer_sessions(rng, n_can, sf, classes=CLASSES_2A, n_runs=3, par_run=24, ecart_s=8.0):
    """Deux sessions simulées : bruit blanc par canal, plus un surcroît d'énergie sur un canal propre à chaque classe
    entre 0,5 et 2,5 s après l'indice. 3 runs d'environ 205 s : la session dépasse la mémoire du flux (480 s), donc
    l'oubli des vieilles covariances est exercé. Les essais viennent par blocs où chaque classe apparaît une fois (comme dans 2a) :
    ainsi, après les 10 essais d'amorçage, toutes les classes ont encore des essais notés."""
    sessions = []
    for _ in range(2):
        runs, run_idx, ech, t_s, cl = [], [], [], [], []
        debut = 0.0
        for r in range(n_runs):
            n = int(round((8.0 + (par_run - 1) * ecart_s + 12.0) * sf))
            x = rng.standard_normal((n_can, n)) * (1.0 + rng.random((n_can, 1)))
            ordre = np.concatenate([rng.permutation(np.array(classes)) for _ in range(par_run // len(classes))])
            for j, c in enumerate(ordre):
                e = int(round((8.0 + j * ecart_s) * sf))
                canal = (2 * list(classes).index(c) + 1) % n_can
                x[canal, e + int(0.5 * sf):e + int(2.5 * sf)] *= 2.0
                run_idx.append(r), ech.append(e), t_s.append(debut + e / sf), cl.append(c)
            runs.append({"sf": float(sf), "debut_s": debut, "causal": bu.filtrer(x, sf, True),
                         "non_causal": bu.filtrer(x, sf, False)})
            debut += n / sf
        sessions.append({"runs": runs, "run": np.array(run_idx), "ech": np.array(ech),
                         "t_s": np.array(t_s), "classe": np.array(cl)})
    return sessions


def fabriquer_officiel(sessions, cfg=REGLAGES):
    """Ce que le chargeur officiel de 2a fournirait (même découpage 0-4 s, un échantillon de plus) : sert au `preparer` archivé."""
    x_off, y_off = [], []
    for ses in sessions:
        gd = np.flatnonzero(np.isin(ses["classe"], cfg.gauche_droite))
        nous = bu.segments_essais(ses, gd, 0.0, 4.0, "non_causal", cfg)
        x_off.append(np.concatenate([nous, nous[..., -1:]], axis=-1))
        y_off.append(ses["classe"][gd])
    return x_off, y_off


def fabriquer_repos(rng, n_can, sf, durees=(50.0, 40.0, 45.0)):
    """Signaux bruts de vrai repos de chaque session : {condition : (canaux, échantillons)}."""
    return [{c: rng.standard_normal((n_can, int(d * sf))) * (1.0 + rng.random((n_can, 1)))
             for c, d in zip(CONDITIONS_TEST, durees)} for _ in range(2)]


def decisions_repos(ns, bruts, sf):
    return [{c: dict(zip(("u", "brut"), ns.decisions_brutes(ns.filtrer(x, sf, True), sf))) for c, x in b.items()}
            for b in bruts]


# ---------------------------------------------------------------- contrôles
def balayage_statique():
    """Valeurs de 2a écrites en dur dans bench_utils (hors fiche `Reglages`) : 22 canaux, 128/250 Hz, 513 points, noms de classes."""
    arbre = ast.parse(Path(bu.__file__).read_text(encoding="utf-8"))
    # exemptés : la fiche `Reglages` et les deux listes de réglages BUDGETS / SENS (le « 25 » est un budget de fausses
    # alertes du banc 10a, pas un nombre de canaux) ; leur égalité avec le banc 10a est contrôlée à part
    exemptes = [c for c in ast.walk(arbre) if (isinstance(c, ast.ClassDef) and c.name == "Reglages")
                or (isinstance(c, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("BUDGETS", "SENS") for t in c.targets))]
    ignores = {id(n) for c in exemptes for n in ast.walk(c)}
    suspects_num, suspects_txt = {22, 25, 64, 128, 250, 320, 513}, {"left_hand", "right_hand", "feet", "tongue"}
    trouves = []
    for n in ast.walk(arbre):
        if id(n) in ignores:
            continue
        if isinstance(n, ast.Constant) and not isinstance(n.value, bool):
            if (isinstance(n.value, (int, float)) and n.value in suspects_num) or n.value in suspects_txt:
                trouves.append((n.lineno, n.value))
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            nom = n.module if isinstance(n, ast.ImportFrom) else n.names[0].name
            if nom and nom.split(".")[0] == "experiments":
                trouves.append((n.lineno, f"import {nom}"))
    return trouves


def defauts_egaux_aux_constantes():
    """Chaque réglage par défaut == la constante du banc archivé qu'il remplace. Retourne la liste des écarts."""
    ecarts = []
    for champ, (banc, constante) in CONSTANTES.items():
        a, b = getattr(REGLAGES, champ), getattr(module(banc), constante)
        if a != b:
            ecarts.append((champ, a, f"{banc}.{constante} = {b}"))
    if BUDGETS != module("banc_essai_10a").BUDGETS or SENS != module("banc_essai_10a").SENS:
        ecarts.append(("BUDGETS/SENS", BUDGETS, "banc_essai_10a"))
    return ecarts


# ---------------------------------------------------------------- AUTOTEST
def controle_deux_classes(rng):
    """Jeu à 2 classes SANS pensée à refuser (BCI IV jeu 1 : `pieds_langue` vide).

    Principe : on prend une session simulée à 4 classes et on en retire les essais pieds/langue ; le signal, lui, ne
    change pas. Tout ce qui ne dépend que des classes de l'utilisateur (covariances des essais, flux, références,
    détecteur « base », ses scores) doit alors être IDENTIQUE (écart 0) entre la session complète avec les réglages 2a et
    la session réduite avec `pieds_langue=()`. Contrôle aussi : le détecteur « riche » (repos seul) et la chaîne de
    seuil se calculent sans erreur, et le jeu à 4 classes SANS essais pieds/langue lève toujours son erreur explicite.
    """
    import dataclasses
    cfg2 = dataclasses.replace(REGLAGES, pieds_langue=())
    ses4 = fabriquer_sessions(rng, 8, 100.0)[0]
    garde = np.isin(ses4["classe"], REGLAGES.gauche_droite)
    ses2 = {**ses4, **{k: ses4[k][garde] for k in ("run", "ech", "t_s", "classe")}}

    prep4, prep2 = bu.preparer_session(ses4), bu.preparer_session(ses2, cfg2)
    ecarts = [ecart(prep4["y"], prep2["y"]), ecart(prep4["flux"], prep2["flux"]), ecart(prep4["ref_tout"], prep2["ref_tout"]),
              ecart(prep4["refs_gd"], prep2["refs_gd"])] + [ecart(prep4["t"][t], prep2["t"][t]) for t in prep4["t"]]
    vides = prep2["pl"].shape == (0, 8, 8) and prep2["refs_pl"].shape == (0, 8, 8)

    f4 = bu.flux_decisions(ses4, prep4["flux"], bu.cov_flux(ses4)[1])
    f2 = bu.flux_decisions(ses2, prep2["flux"], bu.cov_flux(ses2, cfg2)[1], cfg2)
    z4, _ = bu.situer(f4, ses4)
    z2, _ = bu.situer(f2, ses2, cfg2)
    d4, _ = bu.donnees_detecteurs(prep4, ses4, f4, z4)
    d2, _ = bu.donnees_detecteurs(prep2, ses2, f2, z2, cfg2)
    ecarts += [ecart(f4["cov"], f2["cov"]), ecart(d4["base"][0], d2["base"][0]), ecart(d4["base"][1], d2["base"][1])]
    p4 = bu.scores_hors_pli(d4["base"], f4)
    p2 = bu.scores_hors_pli(d2["base"], f2)
    ecarts.append(ecart(p4, p2))

    riche_c, riche_y, riche_runs = d2["riche"]
    n_repos = int((z2 == "repos").sum())
    riche_ok = len(riche_y) == n_repos + len(d2["base"][1]) // 2 and set(np.unique(riche_y)) == {0, 1}
    p_riche = bu.scores_hors_pli(d2["riche"], f2)
    periode, _, _ = bu.periode_notee(f2, ses2, cfg2)
    seuil = bu.choisir_seuil(bu.lisser(bu.scores_hors_pli(d2["riche"], f2), f2["run"], 1), f2, z2, periode, cfg2)
    tirs, comptable = bu.declencher(bu.lisser(p_riche, f2["run"], 1), seuil, f2["run"], f2["u"], z2, cfg2)
    chaine_ok = bool(np.isfinite(p_riche).all() and np.isfinite(seuil) and tirs.shape == z2.shape
                     and np.isfinite(bu.fausses_par_minute(tirs, comptable, z2, periode, cfg2)))

    sans_pl = {**ses4, **{k: ses4[k][garde] for k in ("run", "ech", "t_s", "classe")}}
    try:
        bu.preparer_session(sans_pl)           # réglages 2a + aucun essai pieds/langue : doit toujours échouer
        erreur_gardee = False
    except ValueError as e:
        erreur_gardee = "Aucun essai" in str(e)
    return max(ecarts), vides, riche_ok, chaine_ok, erreur_gardee, len(ecarts)


def autotest():
    t_debut = time.time()
    ok_global = True

    def ok(c):
        nonlocal ok_global
        ok_global &= bool(c)
        return "OK" if c else "ÉCHEC"

    print("=== AUTOTEST : bench_utils contre les bancs 7 à 12, sur simulation ===")
    print("\n=== 0. CONTRÔLES (tout OK avant de brancher quoi que ce soit) ===")
    ecarts = defauts_egaux_aux_constantes()
    print(f"  Réglages par défaut = constantes des bancs archivés ({len(CONSTANTES)} constantes + BUDGETS/SENS) : "
          f"{len(ecarts)} écart(s) [0] {ok(not ecarts)}")
    for e in ecarts:
        print(f"      {e}")
    trouves = balayage_statique()
    print(f"  Valeurs de 2a en dur dans bench_utils (22, 25, 64, 128, 250, 320, 513, noms de classes, imports de bancs) hors "
          f"fiche de réglages : {len(trouves)} [0] {ok(not trouves)}")
    for t in trouves:
        print(f"      ligne {t[0]} : {t[1]}")

    arch = Archives()
    rng = np.random.default_rng(0)
    cas_parite = (("22 canaux, 250 Hz (comme 2a)", 22, 250.0, True), ("8 canaux, 100 Hz", 8, 100.0, False),
                  ("30 canaux, 500 Hz", 30, 500.0, False))
    reference_2a = None
    for nom, n_can, sf, futur in cas_parite:
        t0 = time.time()
        sessions = fabriquer_sessions(rng, n_can, sf)
        x_off, y_off = fabriquer_officiel(sessions)
        bruts = fabriquer_repos(rng, n_can, sf)
        rep_arch, rep_new = decisions_repos(arch, bruts, sf), decisions_repos(Nouveau(), bruts, sf)
        e_rep = max(ecart(rep_arch[s][c][g], rep_new[s][c][g]) for s in (0, 1) for c in CONDITIONS_TEST for g in ("u", "brut"))
        sa = calculer(arch, sessions, x_off, y_off, rep_arch, futur=futur)
        sn = calculer(Nouveau(), sessions, x_off, y_off, rep_arch, futur=futur)
        familles, n = comparer(sa, sn)
        e_am, n_am, (n_min, n_max) = controle_amorcage((arch, Nouveau()), sessions[0], sa["flux|S0|cov_flux"], sa["flux|S0|fins"])
        familles["amorcage"] = e_am
        pire = max([e_rep, *familles.values()])
        print(f"  [{nom}] décisions du repos : {e_rep:.1e} ; {n + n_am} valeurs comparées, écart max {pire:.1e} [< {TOL:.0e}] "
              f"{ok(pire < TOL)}   ({time.time() - t0:.0f} s)")
        print(f"       par famille : {resume(familles)} ; amorçage rejoué {n_am} fois (référence de {n_min} à {n_max} fenêtres)")
        if futur:
            reference_2a = (sessions, x_off, y_off, rep_arch, sa)
        if pire >= TOL:
            for fam, e in familles.items():
                if e >= TOL:
                    print(f"       !! famille en écart : {fam} ({e:.1e})")

    # contrôle négatif : un réglage modifié volontairement DOIT être détecté (sinon le test ne prouve rien)
    sessions, x_off, y_off, rep_arch, sa = reference_2a
    for libelle, cfg in (("maj_ref_s = 5 s au lieu de 10 s", Reglages(maj_ref_s=5.0)),
                         ("refractaire_s = 3 s au lieu de 4 s", Reglages(refractaire_s=3.0))):
        sn = calculer(Nouveau(cfg), sessions, x_off, y_off, rep_arch, futur=False)
        familles, _ = comparer({k: v for k, v in sa.items() if k != "futur|S0"}, sn)
        pire = max(familles.values())
        print(f"  Contrôle négatif ({libelle}) : écart détecté {pire:.1e} [> {TOL:.0e}] {ok(pire > TOL)}")

    # agnostique : autre fréquence cible, autres noms de classes, autre nombre de canaux, autre fréquence d'origine
    cfg = Reglages(fs_cible=100, gauche_droite=("gauche", "droite"), pieds_langue=("pied", "langue"))
    classes = ("gauche", "droite", "pied", "langue")
    t0 = time.time()
    sessions = fabriquer_sessions(rng, 8, 1000.0, classes=classes)
    x_off, y_off = fabriquer_officiel(sessions, cfg)
    bruts = fabriquer_repos(rng, 8, 1000.0)
    rep = decisions_repos(Nouveau(cfg), bruts, 1000.0)
    plis_renommes = (("pied", "langue"), ("langue", "pied"))
    sn = calculer(Nouveau(cfg), sessions, x_off, y_off, rep, plis=plis_renommes, futur=False)
    bon_cov = sn["prep|S0|ref_tout"].shape == (8, 8) and sn["flux|S0|cov"].shape[1:] == (8, 8)
    cles_utiles = [k for k in sn if k.startswith(("prep|", "det|", "10b|", "L0|", "repos|"))
                   and np.asarray(sn[k]).dtype.kind in "fiub" and "courbe" not in k]
    finis = all(np.isfinite(np.asarray(sn[k], float)).all() for k in cles_utiles if "latence" not in k and "seuil" not in k)
    flux0 = bu.flux_decisions(sessions[0], *bu.cov_flux(sessions[0], cfg), cfg=cfg)
    futur = bu.controle_futur(sessions[0], flux0, cfg)
    cle_classes = all(f"10b|{p}|{vu}|acceptation_testee" in sn for p in ("AB", "BA") for vu, _ in plis_renommes)
    print(f"  Autre configuration (8 canaux, 1000 Hz -> {cfg.fs_cible} Hz, classes renommées) : covariances 8x8 {ok(bon_cov)} ; "
          f"valeurs finies ({len(cles_utiles)} sorties) {ok(finis)} ; filtre et décisions causaux (écart {futur:.0e} [< 1e-8]) "
          f"{ok(futur < 1e-8)} ; mesures 10b par classe renommée {ok(cle_classes)}   ({time.time() - t0:.0f} s)")

    t0 = time.time()
    e2, vides, riche_ok, chaine_ok, erreur_gardee, n2 = controle_deux_classes(np.random.default_rng(5))
    ok_global &= e2 < TOL and vides and riche_ok and chaine_ok and erreur_gardee
    print(f"  Jeu à 2 classes, sans pieds/langue (BCI IV jeu 1) : {n2} grandeurs identiques à la session à 4 classes, écart max "
          f"{e2:.1e} [< {TOL:.0e}] {ok(e2 < TOL)} ; tableaux pieds/langue vides {ok(vides)} ; détecteur « riche » = repos seul "
          f"{ok(riche_ok)} ; seuil et commandes calculables {ok(chaine_ok)} ; erreur conservée si 2a n'a aucun essai pieds/langue "
          f"{ok(erreur_gardee)}   ({time.time() - t0:.0f} s)")

    print(f"\nDurée totale : {(time.time() - t_debut) / 60:.1f} min")
    print("AUTOTEST OK" if ok_global else "AUTOTEST ÉCHEC : ne pas brancher bench_utils")
    return ok_global


# ---------------------------------------------------------------- MODE RÉEL (--sujets)
def charger_reel(sujet):
    from src.data_loader import load_and_prepare_data
    b7, b11 = module("banc_essai_7"), module("banc_essai_11")
    x1, y1, x2, y2 = load_and_prepare_data(subject=sujet)
    sessions = b7.charger_continu(sujet)
    chemins = b11.chemins_mat(sujet)
    mats = [b11.lire_runs_mat(chemins[0]), b11.lire_runs_mat(chemins[1])]
    structs = [b11.structure(m)[1] for m in mats]
    rep = [b11.lire_repos(m, st) if st else {} for m, st in zip(mats, structs)]
    return sessions, [x1, x2], [y1, y2], rep, mats, structs


def parite_repos_brut(sessions, mats, structs, rep):
    """décisions_brutes (bench_utils) sur le signal des .mat contre celles que `lire_repos` (banc 11) a produites."""
    pire = 0.0
    for s in (0, 1):
        n_can = sessions[s]["runs"][0]["causal"].shape[0]
        for cond, i in (structs[s] or {}).items():
            sf = mats[s][i]["fs"]
            x = mats[s][i]["X"][:, :n_can].T * 1.0
            u, brut = bu.decisions_brutes(bu.filtrer(x, sf, True), sf)
            pire = max(pire, ecart(u, rep[s][cond]["u"]), ecart(brut, rep[s][cond]["brut"]))
    return pire


def lignes_csv(S, pref, config):
    sortie = {}
    for cle, v in S.items():
        m = cle.split("|")
        if m[0] == "csv" and m[1] == pref and m[2] == config:
            sortie[(m[3], m[4])] = float(v)
    return sortie


def comparer_csv(S, df, sujet, configs):
    """Écart max entre les lignes calculées par bench_utils et celles d'un CSV de banc (colonnes sujet, sens, config,
    condition, mesure, valeur). configs : {config calculée : config du CSV}. Retourne (écart, comparées, introuvables)."""
    pire, n, absentes = 0.0, 0, 0
    for sens, pref in SENS:
        for c_calc, c_csv in configs.items():
            for (mesure, cond), v in lignes_csv(S, pref, c_calc).items():
                x = df[(df.sujet == sujet) & (df.sens == sens) & (df.config == c_csv) & (df.mesure == mesure)
                       & (df.condition == cond)].valeur
                if len(x) != 1:
                    absentes += 1
                    continue
                pire, n = max(pire, ecart(np.float64(v), x.iloc[0])), n + 1
    return pire, n, absentes


def lire_csv(dossier, noms):
    for nom in noms:
        f = DOSSIER / dossier / nom
        if f.exists():
            return pd.read_csv(f, float_precision="round_trip")
    return None


def fichiers_stockes(S, sujet, conds_test):
    """[(libellé, écart max ou None si fichier absent, nombre comparé)] contre les sorties déjà produites par les bancs."""
    sortie = []
    # flux10 : D0, côté, scores hors pli
    f10 = DOSSIER / "banc_10" / f"flux10_sujet{sujet}.npz"
    if f10.exists():
        with np.load(f10) as z:
            for stocke, calcule in (("p_D0", "p_det"), ("p_cote", "p_cote"), ("app_p_D0", "p_app")):
                e = max(ecart(S[f"det|{pref}|{calcule}"], z[f"{pref}_{stocke}"]) for _, pref in SENS)
                sortie.append((f"banc 10 flux10_sujet{sujet}.npz : {stocke}", e, 2))
    else:
        sortie.append((f"banc 10 flux10_sujet{sujet}.npz", None, 0))
    # flux11 et flux12 : scores de D0 sur le vrai repos de la session testée
    for banc, suffixe in (("banc_11", "p_D0"), ("banc_12", "p_S")):
        f = DOSSIER / banc / f"flux{banc[-2:]}_sujet{sujet}.npz"
        if not f.exists():
            sortie.append((f"{banc} {f.name}", None, 0))
            continue
        e, n = 0.0, 0
        with np.load(f) as z:
            for _, pref in SENS:
                if f"repos|{pref}|test_p" not in S:
                    continue
                p, run = S[f"repos|{pref}|test_p"], S[f"repos|{pref}|test_run"]
                for r, c in enumerate(S[f"repos|{pref}|test_conds"]):
                    e, n = max(e, ecart(p[run == r], z[f"{pref}_rep_{c}_{suffixe}"])), n + 1
        sortie.append((f"{banc} {f.name} : scores du repos", e, n))
    # CSV du banc 10b : D0 jugé
    d10 = lire_csv("banc_10", ["resultats_banc_essai_test10b.csv", f"resultats_banc_essai_test10b_partiel_sujets{sujet}.csv"])
    if d10 is None:
        sortie.append(("banc 10 CSV 10b : D0", None, 0))
    else:
        e, n = 0.0, 0
        for sens, pref in SENS:
            for (vu, _) in PLIS:
                for mesure in ("juste", "mauvais_cote", "sans_reponse", "latence_s", "acceptation_testee",
                               "acceptation_apprise", "seuil", "acceptation_appris"):
                    x = d10[(d10.sujet == sujet) & (d10.sens == sens) & (d10.config == "D0") & (d10.vu == vu)
                            & (d10.mesure == mesure)].valeur
                    if len(x) != 1:
                        return sortie + [(f"banc 10 CSV 10b : ligne D0/{vu}/{mesure} introuvable", np.inf, 0)]
                    e, n = max(e, ecart(np.float64(S[f"10b|{pref}|{vu}|{mesure}"]), x.iloc[0])), n + 1
        sortie.append(("banc 10 CSV 10b : D0 jugé", e, n))
    # CSV du banc 8 (R1) et du banc 9 (L0) : seuil appris hors pli et fausses/min
    d8 = lire_csv("banc_08", ["resultats_banc_essai_test8.csv", f"resultats_banc_essai_test8_partiel_sujets{sujet}.csv"])
    if d8 is None:
        sortie.append(("banc 8 CSV : R1 (seuil, fausses/min)", None, 0))
    else:
        e, n = 0.0, 0
        for sens, pref in SENS:
            for mesure, cle in (("seuil", "seuil"), ("fa_repos_min", "fa_repos_min")):
                x = d8[(d8.sujet == sujet) & (d8.sens == sens) & (d8.ligne == "R1") & (d8.mesure == mesure)].valeur
                if len(x) == 1:
                    e, n = max(e, ecart(np.float64(S[f"L0|{pref}|{cle}"]), x.iloc[0])), n + 1
        sortie.append(("banc 8 CSV : R1 (seuil, fausses/min)", e if n else None, n))
    try:
        res9, _ = module("banc_essai_10a").fichiers_banc9([sujet])
        l0 = module("banc_essai_9").LIGNES9["L0"]
        e, n = 0.0, 0
        for sens, pref in SENS:
            x = res9[(res9.sujet == sujet) & (res9.sens == sens) & (res9.config == l0) & (res9.mesure == "seuil")].valeur
            if len(x) != 1:
                return sortie + [(f"banc 9 CSV : ligne de seuil de L0 introuvable ({sens})", np.inf, 0)]
            e, n = max(e, ecart(np.float64(S[f"L0|{pref}|seuil"]), x.iloc[0])), n + 1
        sortie.append(("banc 9 CSV : seuil de L0", e, n))
    except FileNotFoundError:
        sortie.append(("banc 9 CSV : seuil de L0", None, 0))
    # CSV des bancs 11 et 12
    d11 = lire_csv("banc_11", ["resultats_banc_essai_test11.csv"])
    if d11 is None:
        sortie.append(("banc 11 CSV : S_repos, C<b>, S_L0", None, 0))
    else:
        cfgs = {"S_repos": "S_repos", "S_L0": "S_L0", **{f"CS{b}": f"C{b}" for b in BUDGETS}}
        e, n, a = comparer_csv(S, d11, sujet, cfgs)
        sortie.append((f"banc 11 CSV : S_repos, C<b>, S_L0 ({a} ligne(s) introuvable(s))", e if a == 0 else np.inf, n))
    d12 = lire_csv("banc_12", ["resultats_banc_essai_test12.csv", f"resultats_banc_essai_test12_partiel_sujets{sujet}.csv"])
    if d12 is None:
        sortie.append(("banc 12 CSV : S_repos, CS<b>, S_L0, S_flux", None, 0))
    else:
        cfgs = {c: c for c in ("S_repos", "S_L0", "S_flux", *[f"CS{b}" for b in BUDGETS])}
        e, n, a = comparer_csv(S, d12, sujet, cfgs)
        sortie.append((f"banc 12 CSV : S_repos, CS<b>, S_L0, S_flux ({a} ligne(s) introuvable(s))", e if a == 0 else np.inf, n))
    return sortie


def reel(sujets):
    t_debut = time.time()
    tout_ok, verifie = True, True
    arch, nouveau = Archives(), Nouveau()
    print(f"=== PARITÉ SUR EEG RÉEL : sujets {sujets} ===")
    print("\n=== 0. CONTRÔLES (tout OK avant de brancher quoi que ce soit) ===")
    ecarts = defauts_egaux_aux_constantes()
    print(f"  Réglages par défaut = constantes des bancs archivés : {len(ecarts)} écart(s) [0] {'OK' if not ecarts else 'ÉCHEC'}")
    tout_ok &= not ecarts
    trouves = balayage_statique()
    print(f"  Valeurs de 2a en dur dans bench_utils hors fiche de réglages : {len(trouves)} [0] {'OK' if not trouves else 'ÉCHEC'}")
    tout_ok &= not trouves
    for sujet in sujets:
        t0 = time.time()
        print(f"\n##### Sujet {sujet} #####")
        try:
            sessions, x_off, y_off, rep, mats, structs = charger_reel(sujet)
            e_rep = parite_repos_brut(sessions, mats, structs, rep)
            sa = calculer(arch, sessions, x_off, y_off, rep)
            sn = calculer(nouveau, sessions, x_off, y_off, rep)
        except Exception:
            print(f"!! Échec pour le sujet {sujet} :")
            traceback.print_exc()
            tout_ok = False
            continue
        familles, n = comparer(sa, sn)
        pire = max([e_rep, *familles.values()])
        print(f"  archives contre bench_utils : {n} valeurs comparées, écart max {pire:.1e} [< {TOL:.0e}] "
              f"{'OK' if pire < TOL else 'ÉCHEC'}")
        print(f"      décisions du repos (.mat) {e_rep:.0e} ; par famille : {resume(familles)}")
        tout_ok &= pire < TOL
        for libelle, e, n in fichiers_stockes(sn, sujet, None):
            if e is None:
                print(f"  {libelle} : NON VÉRIFIÉ (fichier absent)")
                verifie = False
            else:
                print(f"  bench_utils contre {libelle} : écart max {e:.1e} sur {n} valeur(s) [< {TOL:.0e}] "
                      f"{'OK' if e < TOL else 'ÉCHEC'}")
                tout_ok &= e < TOL
        print(f"  (sujet {sujet} : {time.time() - t0:.0f} s)")

    print(f"\nDurée totale : {(time.time() - t_debut) / 60:.1f} min")
    if not tout_ok:
        print("PARITÉ ÉCHEC : ne brancher aucun banc sur bench_utils ; renvoyer l'affichage complet")
    elif not verifie:
        print("PARITÉ PARTIELLE : archives = bench_utils, mais des fichiers de comparaison manquent (voir NON VÉRIFIÉ)")
    else:
        print("PARITÉ OK")
    return tout_ok and verifie


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--autotest", action="store_true", help="parité sur données simulées, sans fichiers")
    parser.add_argument("--sujets", type=int, nargs="+", help="parité sur EEG réel pour ces sujets")
    args = parser.parse_args()
    if args.autotest:
        sys.exit(0 if autotest() else 1)
    if args.sujets:
        sys.exit(0 if reel(args.sujets) else 1)
    parser.error("choisir --autotest ou --sujets N [N ...]")


if __name__ == "__main__":
    main()
