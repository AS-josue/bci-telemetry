"""
banc_essai_12.py  --  ETAPE 12 : le VRAI REPOS entre dans les exemples « rien » du détecteur D0.

Question : si D0 voit du vrai repos pendant la calibration, refuse-t-il mieux le repos d'un AUTRE jour, sans laisser
passer davantage de pieds / langue ? (banc 11 : le vrai repos n'était pas mieux refusé que pieds / langue.)

Une seule chose change par rapport au banc 11 : la classe « rien » de D0 reçoit, en plus des fenêtres « avant l'indice »,
des fenêtres du vrai repos de la session d'ENTRAÎNEMENT. Côté, recentrage, fenêtres d'écoute, règle de seuil (cible 15 %),
session testée : identiques. La ligne S_repos refait le banc 11 et doit le retrouver (section 0).

Trois mots nouveaux (définis ici, employés ensuite normalement) :
  tranche          morceau consécutif de repos mis de côté. Chaque run de repos est coupé en 4 tranches ; la tranche k est
                   le k-ième quart de TOUS les runs de la session.
  bande de garde   2 s de signal inutilisé de chaque côté d'une tranche mise de côté : aucune fenêtre d'apprentissage ne
                   partage un seul échantillon avec le repos mis de côté.
  hors tranche     score d'une décision de repos donné par un modèle qui n'a vu ni cette tranche ni sa bande de garde.
                   Sert à régler le seuil sur du repos que le modèle n'a pas appris (sinon le seuil serait trop bas).

Noms des runs de repos de 2a (constat du banc 11, vérifié sur les marqueurs d'origine) : les étiquettes des deux premiers
sont inversées. Clé « ouverts » (1er run) = YEUX FERMÉS ; clé « fermes » (2e run) = YEUX OUVERTS ; clé « mouvements » =
mouvements des yeux. Les clés du CSV restent celles du banc 11 (comparaison directe) ; les affichages portent les vrais noms.

Fenêtres d'apprentissage du repos : fenêtres de 2 s SANS recouvrement (une toutes les 2 s), à partir de 2 s de signal,
toutes conditions mêlées, sans pondération par condition. Plafond : jamais plus de fenêtres de repos que de fenêtres
« rien » de la base (sous-échantillon régulier, aucun hasard) : le pré-indice n'est pas noyé. Aucune variante.

Lignes (CSV) :
  S_repos  contrôle : ancien D0, seuil appris sur le repos d'entraînement (banc 11)
  R_repos  nouveau D0 (repos dans « rien »), seuil appris hors tranche (cible 15 %), testé sur l'autre session
  CS<b>, CR<b>  courbe de compromis après coup, ancien / nouveau (diagnostic : le classement s'est-il amélioré ?)
  S_L0     contrôle : seuil du banc 9, flux libre, fausses/min sur le vrai repos (banc 11 : 2,46)
  S_flux, R_flux  INFORMATION : flux libre, seuil appris sur le repos d'entraînement (<= 1,0 fausse/min), ancien / nouveau

Critères figés (validés par l'utilisateur le 2026-12-17, moyenne des 9 sujets, IC95 bootstrap sur les sujets) :
  Adopté     justes(R_repos) - justes(S_repos) >= +5 pts avec IC95 bas > 0, ET repos accepté <= 20 %, ET pieds+langue <= 20 %
  Prototype  justes >= 60 % avec les deux mêmes garde-fous
  Sinon      la piste « mieux refuser » est close définitivement sur 2a
Protocole complet : claude/banc_12_protocole.md.

    python -m experiments.banc_essai_12 --autotest     # < 1 min, sans données : vérifie la validation croisée
    python -m experiments.banc_essai_12 --sujets 1     # essai rapide
    python -m experiments.banc_essai_12                # les 9 sujets (≈ 20 min)
Entrées : .mat de MOABB, results/banc_09/ (CSV complet), results/banc_10/ (flux10_sujetN.npz), results/banc_11/ (CSV complet).
Sorties : results/banc_12/
"""
import argparse
import time
import traceback
import warnings

import numpy as np
import pandas as pd

from experiments.banc_essai_7 import DUREE_S, TOUS, charger_continu, cov_flux, ic95, modele, preparer
from experiments.banc_essai_8 import (
    MIN_FLUX, detecteur, donnees_detecteurs, flux_decisions, situer,
)
from experiments.banc_essai_9 import LIGNES9
from experiments.banc_essai_10a import (
    BUDGETS, DOSSIER, fenetres, fichiers_banc9, meilleur, mesures, repondre, scores_fenetres,
)
from experiments.banc_essai_10b import CIBLE_SEUIL, seuil_appris
from experiments.banc_essai_11 import (
    CONDITIONS, DOSSIER11, PREFIXE, SAUT_S, acceptation_repos, blocs, chemins_mat, courbe_repos,
    fausses_min_repos, lire_repos, lire_runs_mat, maxima_blocs, reference_amorcee, scorer_repos, structure,
)
from src.data_loader import load_and_prepare_data
from src.riemann_utils import apply_euclidean_alignment

warnings.filterwarnings("ignore")

# Réglages et critères fixés AVANT les résultats : ne pas les retoucher après coup
N_TRANCHES = 4                 # tranches par run de repos
GARDE_S = 2.0                  # bande de garde (s) = durée d'une fenêtre : plus aucun échantillon partagé
PAS_APPRENT = 4                # décisions entre deux fenêtres d'apprentissage du repos : 2 s, sans recouvrement
CIBLE_FLUX = 1.0               # fausses/min visées pour le seuil de flux libre (le visé de L0)
MIN_BLOCS_TRANCHE = 5          # blocs minimum par tranche et par run
GAIN_ADOPTION = 5.0            # pts de justes pour adopter (IC95 bas > 0)
LIMITE_ACCEPT = 20.0           # % : repos accepté et pieds+langue acceptés
SEUIL_PROTO, SEUIL_PARTIEL = 60.0, 40.0
TOL_REPRO, TOL_REPRO_FA = 0.15, 0.01       # retrouver le banc 11 (pts ; fausses/min)
DOSSIER12 = DOSSIER / "banc_12"
CSV11 = DOSSIER11 / "resultats_banc_essai_test11.csv"
NOMS_COND = {"ouverts": "yeux fermés", "fermes": "yeux ouverts", "mouvements": "mouvements des yeux"}   # noms corrigés


# ---------------------------------------------------------------- repos : préparation (avec les covariances)
def preparer_repos(rep, ref):
    """Comme scorer_repos (banc 11), mais garde les covariances recentrées par `ref` et ne note rien. None si pas de repos."""
    if not rep:
        return None
    covs, u, run, idx, cond, conds, decalage = [], [], [], [], [], [], 0
    for r, (c, d) in enumerate(rep.items()):
        covs.append(apply_euclidean_alignment(d["brut"], ref))
        b = blocs(d["u"]) + decalage
        u.append(d["u"])
        run.append(np.full(len(d["u"]), r))
        idx.append(b)
        cond += [c] * len(b)
        conds.append(c)
        decalage += len(d["u"])
    return {"cov": np.concatenate(covs), "u": np.concatenate(u), "run": np.concatenate(run),
            "idx": np.concatenate(idx), "cond": np.array(cond), "conds": conds}


def avec_scores(rs, p):
    return {**rs, "p": p}


# ---------------------------------------------------------------- tranches, bande de garde, fenêtres d'apprentissage
def tranche_des_blocs(rs, n_tranches=N_TRANCHES):
    """Numéro de tranche de chaque bloc : chaque run est coupé en `n_tranches` morceaux consécutifs de blocs."""
    run_bloc = rs["run"][rs["idx"][:, 0]]
    t = np.zeros(len(run_bloc), int)
    for r in np.unique(run_bloc):
        ici = np.flatnonzero(run_bloc == r)                 # blocs de ce run, dans l'ordre du temps
        if len(ici) < n_tranches:
            raise ValueError(f"Run de repos {r} : {len(ici)} blocs, moins que {n_tranches} tranches")
        t[ici] = (np.arange(len(ici)) * n_tranches) // len(ici)
    return t


def zones_tranches(rs, n_tranches=N_TRANCHES):
    """{(tranche, run) : (début, fin) en s} : étendue en signal des blocs de la tranche dans ce run."""
    tb = tranche_des_blocs(rs, n_tranches)
    run_bloc = rs["run"][rs["idx"][:, 0]]
    zones = {}
    for k in range(n_tranches):
        for r in np.unique(run_bloc):
            b = np.flatnonzero((tb == k) & (run_bloc == r))
            if len(b):
                zones[(k, r)] = (rs["u"][rs["idx"][b[0], 0]] - DUREE_S, rs["u"][rs["idx"][b[-1], -1]])
    return zones


def tranche_des_decisions(rs, zones, tol=1e-6):
    """Tranche de chaque décision de repos dont la fenêtre de 2 s est ENTIÈRE dans la tranche ; -1 sinon
    (avant le premier bloc, après le dernier, ou à cheval sur le bord de deux tranches : non notée hors tranche)."""
    t = np.full(len(rs["u"]), -1)
    for (k, r), (a, b) in zones.items():
        ici = (rs["run"] == r) & (rs["u"] - DUREE_S >= a - tol) & (rs["u"] <= b + tol)
        t[ici] = k
    return t


def candidats_apprentissage(rs):
    """Décisions formant des fenêtres de 2 s sans recouvrement (une toutes les 2 s) à partir de 2 s de signal, run par run."""
    sortie = []
    for r in np.unique(rs["run"]):
        ici = np.flatnonzero((rs["run"] == r) & (rs["u"] >= SAUT_S + DUREE_S - 1e-6))
        sortie.append(ici[::PAS_APPRENT])
    return np.concatenate(sortie)


def eligibles(rs, cand, zones, tranche=None, garde=GARDE_S):
    """Fenêtres d'apprentissage permises quand la tranche `tranche` est mise de côté (None : rien n'est mis de côté).
    Une fenêtre [u-2, u] est retirée si elle touche la zone mise de côté élargie de `garde` s de chaque côté (même run)."""
    if tranche is None:
        return cand
    ok = np.ones(len(cand), bool)
    u, run = rs["u"][cand], rs["run"][cand]
    for (k, r), (a, b) in zones.items():
        if k == tranche:
            ok &= ~((run == r) & (u > a - garde) & (u - DUREE_S < b + garde))
    return cand[ok]


def echantillonner(cand, n_max):
    """Plafond : au plus n_max fenêtres, indices équidistants (aucun hasard, proportions par run conservées)."""
    if len(cand) <= n_max:
        return cand
    return cand[np.round(np.linspace(0, len(cand) - 1, n_max)).astype(int)]


def avec_repos(X, y, covs, rien):
    """Base de D0 + fenêtres de repos étiquetées « rien »."""
    return (np.concatenate([X, covs]), np.concatenate([y, np.full(len(covs), rien, dtype=np.asarray(y).dtype)]))


def scores_hors_tranche(rs, cand, zones, tr_dec, X_base, y_base, rien, n_max, fabrique, n_tranches=N_TRANCHES):
    """Score de chaque décision de repos par un modèle qui n'a vu ni sa tranche ni la bande de garde autour.
    Retourne (scores, {tranche : fenêtres d'apprentissage utilisées}) ; NaN pour les décisions non notées."""
    p = np.full(len(rs["u"]), np.nan)
    choix = {}
    for k in range(n_tranches):
        ok = echantillonner(eligibles(rs, cand, zones, k), n_max)
        choix[k] = ok
        m = fabrique(*avec_repos(X_base, y_base, rs["cov"][ok], rien))
        ici = np.flatnonzero(tr_dec == k)
        p[ici] = m.predict_proba(rs["cov"][ici])[:, 1]
    return p, choix


def ecart_minimal(rs, choix, tr_dec):
    """Plus petit écart (s) entre une fenêtre d'apprentissage et une décision mise de côté du même run,
    calculé paire par paire, sans passer par les zones (contrôle indépendant). < 0 : recouvrement."""
    pire = np.inf
    for k, ok in choix.items():
        mis = np.flatnonzero(tr_dec == k)
        for r in np.unique(rs["run"][mis]) if len(mis) else []:
            a, b = ok[rs["run"][ok] == r], mis[rs["run"][mis] == r]
            if not len(a):
                continue
            ua, ub = rs["u"][a][:, None], rs["u"][b][None, :]
            pire = min(pire, float(np.maximum(ua - DUREE_S - ub, ub - DUREE_S - ua).min()))
    return pire


def seuil_sur_blocs(p, idx, cible=CIBLE_SEUIL):
    """seuil_appris du banc 10b, sur les seules décisions des blocs (les autres peuvent être non notées)."""
    s = p[idx]
    return seuil_appris(s.reshape(-1), np.arange(s.size).reshape(s.shape), cible)


def seuil_flux(rs, p, cible=CIBLE_FLUX):
    """Plus petit seuil dont les fausses commandes par minute (règle L0, flux libre) sur ce repos sont <= cible.
    Seules les décisions notées comptent. Recherche par dichotomie sur les scores observés."""
    note = np.isfinite(p)
    r = {"p": p[note], "u": rs["u"][note], "run": rs["run"][note], "conds": rs["conds"]}
    cands = np.unique(r["p"])
    cands = np.append(cands, np.nextafter(cands[-1], np.inf))       # au-dessus du maximum : aucune commande
    lo, hi = 0, len(cands) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if fausses_min_repos(r, cands[mid])["tout"] <= cible:
            hi = mid
        else:
            lo = mid + 1
    return float(cands[lo])


# ---------------------------------------------------------------- un sujet
def evaluer(sujet, res9):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    sessions = charger_continu(sujet)
    prep = [preparer(sessions[0], X1, y1), preparer(sessions[1], X2, y2)]
    chemins = chemins_mat(sujet)
    mats = [lire_runs_mat(chemins[0]), lire_runs_mat(chemins[1])]

    flux, zones_flux, covs_flux, repos, structs = [], [], [], [], []
    for s, ses in enumerate(sessions):
        covs_f, fins_f = cov_flux(ses)
        f = flux_decisions(ses, covs_f, fins_f)
        flux.append(f)
        zones_flux.append(situer(f, ses)[0])
        covs_flux.append((covs_f, fins_f))
        avec, struct = structure(mats[s])
        structs.append({"avec": len(avec), "struct": struct})
        repos.append(lire_repos(mats[s], struct) if struct else {})

    lignes, a_sauver = [], {}
    controle = {"structs": structs, "ecart_d0": np.nan, "ecart_repos": 0.0, "ecart_seuil": 0.0, "garde_min": np.inf,
                "min_blocs_tranche": np.inf, "repos_ok": True, "acc_oof_max": 0.0, "classes_ok": True,
                "part_repos": [], "n_rien": [], "n_repos": [], "sans_repos": 0}
    fichier10 = DOSSIER / "banc_10" / f"flux10_sujet{sujet}.npz"

    for k, sens in ((1, "A->B"), (0, "B->A")):
        pref = PREFIXE[sens]
        app, test = prep[1 - k], prep[k]
        ses_app, ses_test = sessions[1 - k], sessions[k]
        f_app, f_test = flux[1 - k], flux[k]

        def noter(config, mesure, valeur, cond="-"):
            lignes.append({"sujet": sujet, "sens": sens, "config": config, "condition": cond,
                           "mesure": mesure, "valeur": float(valeur)})

        # D0 et côté du banc 10 (rien n'est réentraîné pour l'ancien détecteur)
        donnees, app_actif = donnees_detecteurs(app, ses_app, f_app, zones_flux[1 - k])
        X_base, y_base = np.asarray(donnees["base"][0]), np.asarray(donnees["base"][1])
        d0 = detecteur(X_base, y_base)
        p_det_S = d0.predict_proba(f_test["cov"])[:, 1]
        p_cote = modele(app_actif, app["y"]).predict_proba(f_test["cov"])[:, 1]
        if fichier10.exists():
            with np.load(fichier10) as z:
                e = max(np.abs(p_det_S - z[f"{pref}_p_D0"]).max(), np.abs(p_cote - z[f"{pref}_p_cote"]).max())
            controle["ecart_d0"] = e if np.isnan(controle["ecart_d0"]) else max(controle["ecart_d0"], e)
        idx, classes, t0 = fenetres(f_test, ses_test)

        ref_test, _ = reference_amorcee(ses_test, *covs_flux[k])
        rs_test = preparer_repos(repos[k], ref_test)
        rs_app = preparer_repos(repos[1 - k], app["ref_tout"])
        if rs_test is None or rs_app is None:
            controle["sans_repos"] += 1
            print(f"   (sujet {sujet}, {sens} : repos absent de la session {'testée' if rs_test is None else 'd entraînement'}, cellule ignorée)")
            continue
        if X_base.ndim != 3 or X_base.shape[1:] != rs_app["cov"].shape[1:] or len(X_base) != len(y_base):
            raise RuntimeError(f"Base de D0 inattendue : X {X_base.shape}, y {y_base.shape} (attendu : matrices "
                               f"{rs_app['cov'].shape[1:]} et un label par matrice) : renvoyer ce message")

        # ancien détecteur : rien « rien » du repos vu ; classes de predict_proba vérifiées
        rien = d0.classes_[0]
        sc_base = d0.predict_proba(X_base)[:, 1]
        controle["classes_ok"] &= bool(sc_base[y_base != rien].mean() > sc_base[y_base == rien].mean())
        n_rien = int((y_base == rien).sum())

        p_test_S = d0.predict_proba(rs_test["cov"])[:, 1]
        p_app_S = d0.predict_proba(rs_app["cov"])[:, 1]
        rs_test_S, rs_app_S = avec_scores(rs_test, p_test_S), avec_scores(rs_app, p_app_S)

        # contrôle : repos préparé ici = repos préparé au banc 11 (mêmes scores, mêmes blocs)
        ref11 = scorer_repos(repos[k], ref_test, d0)
        controle["ecart_repos"] = max(
            controle["ecart_repos"], float(np.abs(ref11["p"] - p_test_S).max()),
            0.0 if (np.array_equal(ref11["idx"], rs_test["idx"]) and np.array_equal(ref11["cond"], rs_test["cond"]))
            else np.inf)
        a_sauver.update({f"{pref}_rep_{c}_p_S": p_test_S[rs_test["run"] == r] for r, c in enumerate(rs_test["conds"])})

        def evaluer_seuil(config, seuil, p_det, rs):
            m = mesures(*repondre(p_det, seuil, p_cote, f_test, idx, 0), classes, t0, f_test)
            for mesure in ("juste", "mauvais_cote", "sans_reponse", "latence_s", "acceptation",
                           "acceptation_feet", "acceptation_tongue"):
                noter(config, mesure, m[mesure])
            noter(config, "seuil", seuil)
            for c, v in acceptation_repos(rs, seuil).items():
                noter(config, "acceptation_repos", v, c)
            return m

        # --- S_repos : contrôle (banc 11)
        seuil_S = seuil_appris(rs_app_S["p"], rs_app_S["idx"], CIBLE_SEUIL)
        ecart_seuil = abs(seuil_S - seuil_sur_blocs(p_app_S, rs_app["idx"]))
        if ecart_seuil > 1e-12:     # hypothèse sur seuil_appris (il ne regarde que les blocs) fausse : inutile d'aller plus loin
            raise RuntimeError(f"seuil_appris dépend des décisions hors blocs (écart {ecart_seuil:.2e}) : renvoyer ce message")
        controle["ecart_seuil"] = max(controle["ecart_seuil"], ecart_seuil)
        evaluer_seuil("S_repos", seuil_S, p_det_S, rs_test_S)
        noter("S_repos", "acceptation_appris", 100 * np.mean(maxima_blocs(rs_app_S) > seuil_S))

        # --- R_repos : le repos d'entraînement entre dans « rien »
        cand = candidats_apprentissage(rs_app)
        zones = zones_tranches(rs_app)
        tr_dec = tranche_des_decisions(rs_app, zones)
        tb = tranche_des_blocs(rs_app)
        run_bloc = rs_app["run"][rs_app["idx"][:, 0]]
        controle["min_blocs_tranche"] = min(
            controle["min_blocs_tranche"], min(int(((tb == t) & (run_bloc == r)).sum())
                                               for (t, r) in zones))
        p_oof, choix = scores_hors_tranche(rs_app, cand, zones, tr_dec, X_base, y_base, rien, n_rien, detecteur)
        if not np.isfinite(p_oof[rs_app["idx"]]).all():
            raise RuntimeError("Un bloc de repos n'a pas de score hors tranche : renvoyer ce message")
        controle["garde_min"] = min(controle["garde_min"], ecart_minimal(rs_app, choix, tr_dec))
        seuil_R = seuil_sur_blocs(p_oof, rs_app["idx"])
        rs_app_oof = avec_scores(rs_app, p_oof)
        acc_oof = 100 * np.mean(maxima_blocs(rs_app_oof) > seuil_R)
        controle["acc_oof_max"] = max(controle["acc_oof_max"], acc_oof)

        final = echantillonner(cand, n_rien)
        controle["repos_ok"] &= bool(len(final) <= n_rien and all(len(c) <= n_rien for c in choix.values()))
        controle["part_repos"].append(len(final) / (len(final) + n_rien))
        controle["n_rien"].append(n_rien)
        controle["n_repos"].append(len(final))
        d_new = detecteur(*avec_repos(X_base, y_base, rs_app["cov"][final], rien))
        p_det_R = d_new.predict_proba(f_test["cov"])[:, 1]
        p_test_R = d_new.predict_proba(rs_test["cov"])[:, 1]
        rs_test_R = avec_scores(rs_test, p_test_R)
        evaluer_seuil("R_repos", seuil_R, p_det_R, rs_test_R)
        noter("R_repos", "acceptation_appris", acc_oof)
        noter("R_repos", "n_rien", n_rien)
        noter("R_repos", "n_repos_final", len(final))
        noter("R_repos", "n_repos_tranche_min", min(len(c) for c in choix.values()))
        noter("R_repos", "garde_min_s", ecart_minimal(rs_app, choix, tr_dec))
        a_sauver.update({f"{pref}_oof_p_R": p_oof})
        a_sauver.update({f"{pref}_rep_{c}_p_R": p_test_R[rs_test["run"] == r] for r, c in enumerate(rs_test["conds"])})

        # --- courbes après coup (diagnostic) : ancien et nouveau détecteur
        for prefixe, p_det, rs in (("CS", p_det_S, rs_test_S), ("CR", p_det_R, rs_test_R)):
            pts = courbe_repos(p_det, p_cote, f_test, idx, classes, t0, rs)
            for budget in BUDGETS:
                acc, juste, s, acc_pl = meilleur(pts, budget)
                for mesure, v in (("acceptation_repos", acc), ("juste", juste), ("seuil", s), ("acceptation_pl", acc_pl)):
                    noter(f"{prefixe}{budget}", mesure, v)

        # --- flux libre (information) : seuil du banc 9 (contrôle) puis seuil appris sur le repos d'entraînement
        choix9 = res9[(res9.sujet == sujet) & (res9.sens == sens) & (res9.config == LIGNES9["L0"])]
        seuil_l0 = float(choix9[choix9.mesure == "seuil"].valeur.iloc[0])
        noter("S_L0", "seuil", seuil_l0)
        for c, v in fausses_min_repos(rs_test_S, seuil_l0).items():
            noter("S_L0", "fa_min", v, c)
        for config, rs_a, p_a, rs_t in (("S_flux", rs_app_S, p_app_S, rs_test_S), ("R_flux", rs_app, p_oof, rs_test_R)):
            seuil_f = seuil_flux(rs_a, p_a)
            noter(config, "seuil", seuil_f)
            for c, v in fausses_min_repos(rs_t, seuil_f).items():
                noter(config, "fa_min", v, c)
    return lignes, controle, a_sauver


# ---------------------------------------------------------------- tableaux et verdicts
def rapport(df, controles, d11):
    sujets = sorted(df.sujet.unique())
    complet = sujets == TOUS

    def cellules(d, config, mesure, cond="-"):
        x = d[(d.config == config) & (d.mesure == mesure) & (d.condition == cond)]
        return x.set_index(["sujet", "sens"]).valeur

    def ps(config, mesure, cond="-"):
        return cellules(df, config, mesure, cond).groupby("sujet").mean()

    def moy(config, mesure, cond="-"):
        s = ps(config, mesure, cond)
        return s.mean() if len(s) else np.nan

    def nom(c):
        return NOMS_COND[c]

    def ok(c):
        return "OK" if c else "ÉCHEC"

    def ecart(a, b):
        e = (a - b).dropna().to_numpy()
        if len(e) == 0:
            return "non évaluable"
        texte = f"{e.mean():+.1f}"
        if len(e) > 1:
            bas, haut = ic95(e)
            texte += f" [{bas:+.1f} ; {haut:+.1f}]"
        return texte + f", {(e > 0).sum()}/{len(e)} en hausse"

    def repro(c12, c11, mesure, cond="-"):
        a, b = cellules(df, c12, mesure, cond), cellules(d11, c11, mesure, cond)
        e = (a - b.reindex(a.index)).abs().dropna()
        return float(e.max()) if len(e) == len(a) and len(a) else np.nan

    verifs = []                                 # (nom, résultat) pour décider si les verdicts sont valables
    print("\n=== 0. CONTRÔLES (à vérifier AVANT d'interpréter) ===")
    sess = [c for ctl in controles for c in ctl["structs"]]
    imprevu = sum(c["struct"] is None for c in sess)
    n3 = sum(c["struct"] is not None and len(c["struct"]) == 3 for c in sess)
    n1 = sum(c["struct"] is not None and len(c["struct"]) == 1 for c in sess)
    six = all(c["avec"] == 6 for c in sess)
    cond_ok = imprevu == 0 and six
    print(f"  Structure des .mat : {len(sess)} sessions ; 6 runs d'essais partout : {six} ; repos = 3 runs : {n3}, 1 run : {n1}, "
          f"imprévu : {imprevu} [imprévu = 0] {ok(cond_ok)}")
    verifs.append(cond_ok)
    e0 = [c["ecart_d0"] for c in controles if not np.isnan(c["ecart_d0"])]
    if len(e0) == len(controles):
        print(f"  D0 et côté = banc 10 (flux10) : écart {max(e0):.1e} [< 1e-6] {ok(max(e0) < 1e-6)}")
        verifs.append(max(e0) < 1e-6)
    else:
        print("  D0 et côté = banc 10 (flux10) : NON VÉRIFIÉ (flux10_sujetN.npz absents de results/banc_10/)")
        verifs.append(False)
    er = max(c["ecart_repos"] for c in controles)
    print(f"  Repos préparé = banc 11 (scores et blocs identiques) : écart {er:.1e} [< 1e-9] {ok(er < 1e-9)}")
    verifs.append(er < 1e-9)
    es = max(c["ecart_seuil"] for c in controles)
    print(f"  Seuil sur les blocs seuls = seuil_appris du banc 10b : écart {es:.1e} [< 1e-12] {ok(es < 1e-12)}")
    verifs.append(es < 1e-12)
    for libelle, a, tol in (("S_repos retrouve le banc 11 : justes", repro("S_repos", "S_repos", "juste"), TOL_REPRO),
                            ("S_repos retrouve le banc 11 : repos accepté", repro("S_repos", "S_repos", "acceptation_repos", "tout"), TOL_REPRO),
                            ("CS20 retrouve C20 du banc 11 : justes", repro("CS20", "C20", "juste"), TOL_REPRO),
                            ("S_L0 retrouve le banc 11 : fausses/min", repro("S_L0", "S_L0", "fa_min", "tout"), TOL_REPRO_FA)):
        if np.isnan(a):
            print(f"  {libelle} : NON VÉRIFIÉ (cellules du banc 11 absentes)")
            verifs.append(False)
        else:
            print(f"  {libelle} : écart max {a:.3f} [<= {tol}] {ok(a <= tol)}")
            verifs.append(a <= tol)
    g = min(c["garde_min"] for c in controles)
    print(f"  Écart minimal entre fenêtre d'apprentissage et repos mis de côté (paire par paire) : {g:.2f} s "
          f"[>= {GARDE_S:.1f}] {ok(g >= GARDE_S - 1e-9)}")
    verifs.append(g >= GARDE_S - 1e-9)
    mb = min(c["min_blocs_tranche"] for c in controles)
    print(f"  Blocs par tranche et par run : minimum {mb:.0f} [>= {MIN_BLOCS_TRANCHE}] {ok(mb >= MIN_BLOCS_TRANCHE)}")
    verifs.append(mb >= MIN_BLOCS_TRANCHE)
    ro = all(c["repos_ok"] for c in controles)
    nr = [n for c in controles for n in c["n_rien"]]
    nf = [n for c in controles for n in c["n_repos"]]
    pr = [p for c in controles for p in c["part_repos"]]
    print(f"  Repos d'apprentissage <= fenêtres « rien » de la base : {ok(ro)} (« rien » {min(nr)} à {max(nr)} ; repos ajouté "
          f"{min(nf)} à {max(nf)} ; part du repos dans « rien » {100 * min(pr):.0f} à {100 * max(pr):.0f} % [<= 50])")
    verifs.append(ro)
    ao = max(c["acc_oof_max"] for c in controles)
    print(f"  Acceptation hors tranche à l'apprentissage : maximum {ao:.1f} % [<= {CIBLE_SEUIL:.0f}] {ok(ao <= CIBLE_SEUIL + 1e-9)}")
    verifs.append(ao <= CIBLE_SEUIL + 1e-9)
    co = all(c["classes_ok"] for c in controles)
    print(f"  Colonne 1 de predict_proba = « action » (score moyen action > rien sur la base) : {ok(co)}")
    verifs.append(co)
    n_cel = 2 * len(sujets)
    c_a = cellules(df, "R_repos", "acceptation_repos", "tout")
    couverture = len(c_a) == n_cel
    print(f"  Couverture (sujet x sens) : {len(c_a)}/{n_cel} -> {'COMPLÈTE' if couverture else 'INCOMPLÈTE : verdicts pour information'}")
    verifs.append(couverture)
    tout_ok = all(verifs)

    # ---- 1. ancien contre nouveau
    print("\n=== 1. NOUVEAU D0 (repos dans « rien ») CONTRE LE CONTRÔLE : moyenne des sujets ===\n")
    lignes = [("justes %", "juste", "-"), ("mauvais côté %", "mauvais_cote", "-"), ("sans réponse %", "sans_reponse", "-"),
              ("délai s", "latence_s", "-"), ("accept. pieds %", "acceptation_feet", "-"),
              ("accept. langue %", "acceptation_tongue", "-"), ("accept. pieds+langue %", "acceptation", "-"),
              ("repos accepté : tout %", "acceptation_repos", "tout")] + \
             [(f"repos accepté : {nom(c)} %", "acceptation_repos", c) for c in CONDITIONS]
    t = pd.DataFrame({"S_repos (contrôle)": [moy("S_repos", m, c) for _, m, c in lignes],
                      "R_repos (nouveau)": [moy("R_repos", m, c) for _, m, c in lignes]}, index=[n for n, _, _ in lignes])
    t["écart"] = t.iloc[:, 1] - t.iloc[:, 0]
    print(t.round(1).to_string())
    print(f"  n sujets par condition : " + ", ".join(f"{nom(c)} {len(ps('R_repos', 'acceptation_repos', c))}" for c in CONDITIONS))

    # ---- 2. écarts appariés
    print("\n=== 2. ÉCARTS APPARIÉS PAR SUJET (nouveau - contrôle, IC95) ===\n")
    dj = ps("R_repos", "juste") - ps("S_repos", "juste")
    print(f"  justes                  : {ecart(ps('R_repos', 'juste'), ps('S_repos', 'juste'))}")
    print(f"  repos accepté (tout)    : {ecart(ps('R_repos', 'acceptation_repos', 'tout'), ps('S_repos', 'acceptation_repos', 'tout'))}")
    print(f"  accept. pieds+langue    : {ecart(ps('R_repos', 'acceptation'), ps('S_repos', 'acceptation'))}")
    for sens in ("A->B", "B->A"):
        a = cellules(df, "R_repos", "juste")
        b = cellules(df, "S_repos", "juste")
        sel = [i for i in a.index if i[1] == sens]
        print(f"  justes, sens {sens}      : {(a[sel] - b[sel]).mean():+.1f}")
    if len(dj) > 2:
        sans = {s: dj.drop(s).mean() for s in dj.index}
        pire, meilleur_ = min(sans, key=sans.get), max(sans, key=sans.get)
        print(f"  justes, en retirant un sujet : de {sans[pire]:+.1f} (sans S{pire}) à {sans[meilleur_]:+.1f} (sans S{meilleur_})")

    # ---- 3. par sujet
    print("\n=== 3. PAR SUJET ===\n")
    t = pd.DataFrame({"justes, contrôle %": ps("S_repos", "juste"), "justes, nouveau %": ps("R_repos", "juste"),
                      "repos accepté, contrôle %": ps("S_repos", "acceptation_repos", "tout"),
                      "repos accepté, nouveau %": ps("R_repos", "acceptation_repos", "tout"),
                      "pieds+langue, contrôle %": ps("S_repos", "acceptation"),
                      "pieds+langue, nouveau %": ps("R_repos", "acceptation")}).T
    for c in CONDITIONS:
        t.loc[f"accept. {nom(c)}, nouveau %"] = ps("R_repos", "acceptation_repos", c)
    t.columns = [f"S{s}" for s in t.columns]
    print(t.round(1).to_string())

    # ---- 4. courbe après coup
    print("\n=== 4. COURBE DE COMPROMIS sur le vrai repos (seuil connu après coup : diagnostic, pas un niveau) ===\n")
    t = pd.DataFrame({f"<={b}%": [moy(f"CS{b}", "juste"), moy(f"CR{b}", "juste"),
                                  moy(f"CS{b}", "acceptation_pl"), moy(f"CR{b}", "acceptation_pl")] for b in BUDGETS},
                     index=["justes, ancien %", "justes, nouveau %", "pieds+langue, ancien %", "pieds+langue, nouveau %"])
    print(t.round(1).to_string())

    # ---- 5. flux libre (information)
    print("\n=== 5. FLUX LIBRE sur vrai repos : fausses commandes par minute (INFORMATION, non jugé) ===\n")
    cols = ["tout"] + list(CONDITIONS)
    t = pd.DataFrame({tt: [moy(c, "fa_min", k) for c in ("S_L0", "S_flux", "R_flux")]
                      for k, tt in zip(cols, ["tout le repos"] + [nom(c) for c in CONDITIONS])},
                     index=["S_L0 : ancien, seuil du banc 9 (contrôle)", "S_flux : ancien, seuil appris <= 1,0/min",
                            "R_flux : nouveau, seuil appris <= 1,0/min"])
    print(t.round(2).to_string())
    for c, lib in (("S_flux", "ancien"), ("R_flux", "nouveau")):
        s, cel = ps(c, "fa_min", "tout"), cellules(df, c, "fa_min", "tout")
        print(f"  {lib} : sujets <= 2,0 : {(s <= 2.0).sum()}/{len(s)} ; cellules sujet x sens > 2,0 : {(cel > 2.0).sum()}/{len(cel)}")
    fr = moy("R_flux", "fa_min", "tout")
    print(f"  Lecture : le nouveau détecteur {'repasse sous' if fr <= 2.0 else 'ne repasse pas sous'} 2,0 fausses/min "
          f"({fr:.2f}) ; sans verdict : L0 reste « insuffisant » sur vrai repos (décision du 2026-12-17)")

    # ---- verdict
    print("\n=== VERDICT (critères figés) ===")
    if not complet or not couverture:
        print("  (essai partiel ou couverture incomplète : verdict donné pour information seulement)")
    if not tout_ok:
        print("  !! CERTAINS CONTRÔLES NE SONT PAS OK : ne pas interpréter, renvoyer l'affichage complet")
    juste, repos, pl = moy("R_repos", "juste"), moy("R_repos", "acceptation_repos", "tout"), moy("R_repos", "acceptation")
    gain = dj.mean()
    bas, haut = ic95(dj.dropna().to_numpy()) if len(dj.dropna()) > 1 else (np.nan, np.nan)
    c_gain = bool(gain >= GAIN_ADOPTION and bas > 0)
    c_repos, c_pl = bool(repos <= LIMITE_ACCEPT), bool(pl <= LIMITE_ACCEPT)
    coche = {True: "oui", False: "NON"}
    print(f"  gain de justes : {gain:+.1f} pts [{bas:+.1f} ; {haut:+.1f}] (>= +{GAIN_ADOPTION:.0f} et IC95 bas > 0) : {coche[c_gain]}")
    print(f"  repos accepté  : {repos:.1f} % (<= {LIMITE_ACCEPT:.0f}) : {coche[c_repos]}")
    print(f"  pieds+langue acceptés : {pl:.1f} % (<= {LIMITE_ACCEPT:.0f}) : {coche[c_pl]}")
    print(f"  justes du nouveau D0 : {juste:.1f} % (prototype >= {SEUIL_PROTO:.0f}, partiel >= {SEUIL_PARTIEL:.0f}) ; "
          f"contrôle : {moy('S_repos', 'juste'):.1f} %")
    if not (tout_ok and complet):
        print("  -> AUCUN VERDICT : contrôles non OK ou essai partiel (les valeurs ci-dessus sont données pour information)")
    elif juste >= SEUIL_PROTO and c_repos and c_pl:
        print("  -> PROTOTYPE atteint (repos et pieds/langue) ; suite : valider hors 2a (jeu 1 de BCI IV ou autre jeu)")
    elif c_gain and c_repos and c_pl:
        niveau = "partiel" if juste >= SEUIL_PARTIEL else "insuffisant"
        print(f"  -> ADOPTÉ ({niveau}, pas de prototype) ; suite : confirmer hors 2a avant de figer")
    else:
        print("  -> NON ADOPTÉ : la piste « mieux refuser » est close définitivement sur 2a (critères figés) ; "
              "la référence reste D0 du banc 10 (47,0 % de justes)")


# ---------------------------------------------------------------- autotest (sans données)
def autotest():
    """Vérifie, sur du repos simulé (3 runs, puis 1 seul run comme S4 T), les invariants de la validation croisée."""
    from sklearn.linear_model import LogisticRegression

    class Pseudo:
        """Modèle d'essai : régression logistique sur le log des variances (assez pour exercer le code)."""
        def __init__(self):
            self.m = LogisticRegression(max_iter=500)

        @property
        def classes_(self):
            return self.m.classes_

        def fit(self, X, y):
            self.m.fit(np.log(np.diagonal(X, axis1=1, axis2=2)), y)
            return self

        def predict_proba(self, X):
            return self.m.predict_proba(np.log(np.diagonal(X, axis1=1, axis2=2)))

    def fabrique(X, y):
        return Pseudo().fit(X, y)

    rng = np.random.default_rng(0)

    def simuler(durees):
        rep = {}
        for c, d in zip(CONDITIONS, durees):
            u = np.arange(DUREE_S, d + 1e-9, 0.5)
            diag = rng.uniform(0.5, 2.0, (len(u), 22))
            covs = np.stack([np.diag(v) for v in diag])
            rep[c] = {"u": u, "brut": covs}
        return rep

    def verifier(nom, durees):
        rs = preparer_repos(simuler(durees), np.eye(22))
        tb = tranche_des_blocs(rs)
        run_bloc = rs["run"][rs["idx"][:, 0]]
        assert len(tb) == len(rs["idx"])
        for r in np.unique(run_bloc):
            tailles = np.bincount(tb[run_bloc == r], minlength=N_TRANCHES)
            assert tailles.max() - tailles.min() <= 1 and tailles.min() >= MIN_BLOCS_TRANCHE, (nom, tailles)
        zones = zones_tranches(rs)
        tr_dec = tranche_des_decisions(rs, zones)
        for b, t in enumerate(tb):                                    # chaque décision d'un bloc est dans la tranche du bloc
            assert (tr_dec[rs["idx"][b]] == t).all()
        cand = candidats_apprentissage(rs)
        X_base = np.stack([np.diag(v) for v in rng.uniform(0.5, 2.0, (120, 22))])
        y_base = np.r_[np.zeros(60, int), np.ones(60, int)]
        X_base[y_base == 1, 3] *= 2.5
        n_max = int((y_base == 0).sum())
        p, choix = scores_hors_tranche(rs, cand, zones, tr_dec, X_base, y_base, 0, n_max, fabrique)
        assert np.isfinite(p[rs["idx"]]).all(), "bloc sans score"
        assert np.array_equal(np.isfinite(p), tr_dec >= 0), "notation hors tranche incohérente"
        for k, ok in choix.items():
            assert len(ok) <= n_max and not np.isin(ok, np.flatnonzero(tr_dec == k)).any()
        g = ecart_minimal(rs, choix, tr_dec)
        assert g >= GARDE_S - 1e-9, f"{nom} : écart minimal {g} s"
        fuite = {k: echantillonner(eligibles(rs, cand, zones, k, garde=-DUREE_S), 10 ** 9) for k in range(N_TRANCHES)}
        assert ecart_minimal(rs, fuite, tr_dec) < 0, "le contrôle ne détecte pas une fuite voulue"
        p2, _ = scores_hors_tranche(rs, cand, zones, tr_dec, X_base, y_base, 0, n_max, fabrique)
        assert np.array_equal(p, p2, equal_nan=True), "résultat non déterministe"
        s = seuil_sur_blocs(p, rs["idx"])
        acc = 100 * np.mean(maxima_blocs(avec_scores(rs, p)) > s)
        assert acc <= CIBLE_SEUIL + 1e-9, f"acceptation hors tranche {acc}"
        sf = seuil_flux(rs, p)
        fa = fausses_min_repos({"p": p[np.isfinite(p)], "u": rs["u"][np.isfinite(p)], "run": rs["run"][np.isfinite(p)],
                                "conds": rs["conds"]}, sf)["tout"]
        assert fa <= CIBLE_FLUX + 1e-9, f"flux libre {fa}"
        nb = [int((tb == t).sum()) for t in range(N_TRANCHES)]
        print(f"  {nom} : OK (blocs {len(tb)} en tranches de {nb} ; décisions non notées {int((tr_dec < 0).sum())}/{len(tr_dec)} ; "
              f"fenêtres d'apprentissage par tranche {[len(c) for c in choix.values()]} sur {len(cand)} ; "
              f"écart minimal {g:.1f} s ; acceptation hors tranche {acc:.1f} % ; flux libre {fa:.2f}/min)")

    print("=== AUTOTEST : validation croisée du repos, sur simulation ===")
    verifier("3 runs (118,7 / 80,7 / 165,9 s, comme S1 T)", [118.7, 80.7, 165.9])
    verifier("1 run (79,6 s, comme S4 T)", [79.6])
    print("AUTOTEST OK")


# ---------------------------------------------------------------- lancement
def chemin(sujets):
    base = "resultats_banc_essai_test12"
    if sorted(set(sujets)) != TOUS:
        base += "_partiel_sujets" + "-".join(map(str, sujets))
    return DOSSIER12 / f"{base}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=TOUS)
    parser.add_argument("--autotest", action="store_true", help="vérifie la validation croisée sur simulation, puis s'arrête")
    args = parser.parse_args()
    if args.autotest:
        autotest()
        return
    if not CSV11.exists():
        raise FileNotFoundError(f"CSV du banc 11 introuvable : {CSV11} (nécessaire aux contrôles)")
    d11 = pd.read_csv(CSV11, float_precision="round_trip")
    sortie = chemin(args.sujets)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    res9, _ = fichiers_banc9(args.sujets)

    lignes, controles, depart = [], [], time.time()
    for sujet in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {sujet} #####")
        try:
            l, c, flux = evaluer(sujet, res9)
        except Exception:
            print(f"!! Échec pour le sujet {sujet} :")
            traceback.print_exc()
            continue
        lignes += l
        controles.append(c)
        pd.DataFrame(lignes).to_csv(sortie, index=False)  # sauvegarde au fur et à mesure
        np.savez_compressed(sortie.parent / f"flux12_sujet{sujet}.npz", **flux)
        print(f"Sujet {sujet} terminé en {time.time() - t0:.0f} s")

    if not lignes:
        print("Aucun résultat.")
        return
    rapport(pd.DataFrame(lignes), controles, d11)
    print(f"\nDurée totale : {(time.time() - depart) / 60:.1f} min")
    print(f"Fichier sauvegardé : {sortie}")


if __name__ == "__main__":
    main()
