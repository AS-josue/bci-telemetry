"""
banc_essai_11.py  --  ETAPE 11 : le VRAI REPOS de 2a (yeux ouverts / yeux fermés / mouvements des yeux).

Question : un vrai moment de repos est-il mieux refusé par le détecteur D0 que les pensées pieds / langue ?
Avant chaque session, 2a enregistre ~2 min yeux ouverts, 1 min yeux fermés, 1 min de mouvements des yeux
(sujet 4, session T : mouvements seulement). Ces runs n'ont JAMAIS servi à apprendre : test indépendant.

Aucun réentraînement : D0 et le côté sont refaits à l'identique du banc 10 (contrôlés contre flux10_sujetN.npz).
Les runs de repos sont lus dans les fichiers .mat d'origine (MOABB ignore les runs sans essai).

Fenêtre d'écoute simulée sur le repos : blocs de 3 décisions consécutives (fins de fenêtre à +0 / +0,5 / +1 s,
soit 3 s de signal), sans recouvrement ; une commande sort si UNE des 3 dépasse le seuil (comme au banc 10).
On saute les 2 premières secondes de chaque run (amorçage du filtre causal).

Recentrage du repos (limite connue : non causal pour le test) :
  session d'entraînement : référence = moyenne de tout son flux (comme au banc 10)
  session testée         : référence du flux telle qu'elle est au premier essai noté (les 10 premiers amorcent),
                           figée pendant tout le repos. Le repos a été enregistré AVANT les essais : on simule
                           une pause en cours de partie avec la référence qu'aurait alors le jeu.

Lignes (une seule chose change par rapport au banc 10 : ce qui est noté comme « rien ») :
  S_pieds   seuil D0 du banc 10 réglé sur pieds   -> acceptation sur le vrai repos          (question 1)
  S_langue  seuil D0 du banc 10 réglé sur langue  -> idem                                    (question 1)
  S_L0      seuil L0 du banc 9, flux libre, règle L0 (4 s entre deux commandes) -> fausses/min (question 3)
  S_repos   seuil réglé sur le vrai repos de la session d'entraînement (cible 15 %), testé sur l'autre
            session : justes sur les 134 fenêtres main + acceptation repos + acceptation pieds/langue (question 2)
  C<b>      courbe de compromis : meilleur seuil CONNU APRÈS COUP pour une acceptation sur le vrai repos <= b %
            (diagnostic, pas un niveau)

Critères figés avant tout résultat réel (proposés 2026-12-15, VALIDÉS par l'utilisateur le 2026-12-16) :
  Q1  moyenne de S_pieds et S_langue sur le repos (tous runs) : <= 10 % mieux refusé que pieds/langue ;
      10 à 20 % comparable ; > 20 % moins bien refusé. La pire condition est toujours affichée.
  Q2  S_repos : prototype si >= 60 % de justes ET acceptation repos <= 20 % ; partiel si >= 40 % ET <= 20 % ;
      sinon insuffisant. Niveau valable pour LE REPOS : l'acceptation pieds/langue est affichée à côté.
  Q3  S_L0 : <= 2,0 fausses/min (visé 1,0) ; référence 1,38 (banc 9, « repos » avant l'indice).
Les verdicts Q1 à Q3 utilisent le repos GROUPÉ (tous les runs de repos) : ils ne dépendent pas du nom donné à
chaque run. Seul le découpage par condition en dépend : ses noms (yeux ouverts / fermés / mouvements) suivent
l'ordre de la description 2a et sont marqués « ? » tant que l'empreinte physiologique ne les confirme pas.

Correction du 2026-12-16 (après l'essai sur le sujet 1) : j'avais supposé des durées de 120 / 60 / 60 s ; les
fichiers ont des runs de 80 à 166 s. Le contrôle de durée devient une simple information (le nombre de blocs
suffit), et l'inventaire affiche une empreinte physiologique de chaque run (alpha arrière, énergie oculaire).

    python -m experiments.banc_essai_11 --inventaire          # ~2 min : structure des .mat + empreinte des runs
    python -m experiments.banc_essai_11 --sujets 1            # essai rapide
    python -m experiments.banc_essai_11                       # les 9 sujets
Entrées : fichiers .mat de MOABB, results/banc_09/ (CSV complet), results/banc_10/ (CSV 10b + flux10_sujetN.npz).
Sorties : results/banc_11/  (le CSV contient aussi des lignes config = "physio" : une empreinte par run de repos)
"""
import argparse
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch

from experiments.banc_essai_7 import (
    DUREE_S, GAUCHE_DROITE, MEMOIRE_S, N_CALIB, TOUS, charger_continu, cov_flux, filtrer, ic95, modele,
    preparer, reechantillonner,
)
from experiments.banc_essai_8 import (
    LIMITE_FA, MAJ_REF_S, MIN_FLUX, PAS_S, SEUIL_PARTIEL, SEUIL_PROTO, declencher, detecteur,
    donnees_detecteurs, fausses_par_minute, flux_decisions, situer,
)
from experiments.banc_essai_9 import LIGNES9
from experiments.banc_essai_10a import (
    BUDGETS, DOSSIER, LIMITE_ACCEPT, SENS, fenetres, fichiers_banc9, meilleur, mesures, repondre,
    scores_fenetres,
)
from experiments.banc_essai_10b import CIBLE_SEUIL, chemin as chemin10b, seuil_appris
from src.data_loader import load_and_prepare_data
from src.riemann_utils import apply_euclidean_alignment, compute_reference_matrix, estimate_covariances

warnings.filterwarnings("ignore")

# Réglages et critères fixés AVANT les résultats : ne pas les retoucher après coup
CONDITIONS = ("ouverts", "fermes", "mouvements")
NOMS_COND = {"ouverts": "yeux ouverts", "fermes": "yeux fermés", "mouvements": "mouvements des yeux"}
SAUT_S = 2.0                  # secondes ignorées au début de chaque run de repos (amorçage du filtre)
N_PAR_BLOC = 3                # décisions par fenêtre d'écoute simulée (comme 10a : 3 décisions)
PAS_BLOC = 6                  # décisions entre deux débuts de bloc : 3 s, sans recouvrement
POSTERIEURS = slice(18, 22)   # P1, Pz, P2, POz
FRONTAUX = slice(0, 6)        # Fz, FC3, FC1, FCz, FC2, FC4 : voient les clignements et les mouvements des yeux
BANDE_OCULAIRE = (1.0, 10.0)  # Hz : bande des clignements et des mouvements des yeux
SEUIL_ETIQUETTES = 80.0       # % de sessions où l'empreinte physiologique confirme l'ordre nominal des runs
MIN_BLOCS = 15                # blocs de repos minimum par condition et par session
REPOS_MIEUX, REPOS_PAREIL = 10.0, 20.0     # question 1 (%)
FA_REF_B9 = 1.38              # fausses/min de L0 au banc 9 (repos = avant l'indice)
DOSSIER11 = DOSSIER / "banc_11"
PREFIXE = {"A->B": "AB", "B->A": "BA"}


# ---------------------------------------------------------------- lecture des .mat
def chemins_mat(sujet):
    """{0 : fichier T (session 0train), 1 : fichier E (session 1test)}."""
    sortie = {}
    for c in BNCI2014_001().data_path(sujet):
        sortie[0 if Path(c).name.upper().endswith("T.MAT") else 1] = c
    if sorted(sortie) != [0, 1]:
        raise RuntimeError(f"Fichiers T/E introuvables pour le sujet {sujet}")
    return sortie


def lire_runs_mat(chemin):
    """Tous les runs d'un fichier .mat : signal (échantillons, colonnes), fréquence, nombre d'essais."""
    data = loadmat(chemin, simplify_cells=True)["data"]
    runs = []
    for r in np.atleast_1d(data):
        X = np.asarray(r["X"], dtype=float)
        if X.ndim != 2:
            raise ValueError("Signal .mat de forme inattendue")
        if X.shape[0] < X.shape[1]:
            X = X.T
        runs.append({"X": X, "fs": float(np.ravel(r["fs"])[0]), "n_essais": int(np.size(r.get("trial", [])))})
    return runs


def structure(runs):
    """(runs avec essais, {condition: numéro de run} ou None si structure imprévue)."""
    avec = [i for i, r in enumerate(runs) if r["n_essais"] > 0]
    sans = [i for i, r in enumerate(runs) if r["n_essais"] == 0]
    if len(sans) == 3:
        return avec, dict(zip(CONDITIONS, sans))
    if len(sans) == 1:
        return avec, {"mouvements": sans[0]}
    return avec, ({} if not sans else None)


def inventaire(sujets):
    print("=== INVENTAIRE des fichiers .mat (structure + empreinte physiologique des runs de repos) ===")
    ligne_s = []
    for s in sujets:
        for session, chemin in chemins_mat(s).items():
            runs = lire_runs_mat(chemin)
            avec, repos = structure(runs)
            nom_s = f"S{s} {'T' if session == 0 else 'E'}"
            print(f"\n{nom_s} ({'0train' if session == 0 else '1test'}) : {Path(chemin).name}, "
                  f"{len(runs)} runs, {len(avec)} avec essais, repos : {repos if repos is not None else 'IMPRÉVU'}")
            for i, r in enumerate(runs):
                x = r["X"]
                print(f"   run {i} : {x.shape[0]:>7d} éch. x {x.shape[1]} colonnes, {r['fs']:.0f} Hz, "
                      f"{x.shape[0] / r['fs']:6.1f} s, {r['n_essais']:>3d} essais, "
                      f"écart-type EEG {np.nanstd(x[:, :22]):6.1f}, valeurs manquantes {int((~np.isfinite(x)).sum())}")
            if not repos:
                continue
            ph = {c: physio_run(runs[i]["X"], runs[i]["fs"]) for c, i in repos.items()}
            print("   empreinte des runs de repos (signal brut ; nom = ordre nominal de la description 2a, à confirmer) :")
            print("      run  nom nominal            durée s  alpha arrière  alpha relatif  oculaire avant  oculaire EOG")
            print("                                              (µV²/Hz)           (%)           (µV)          (µV)")
            for c, i in repos.items():
                p = ph[c]
                print(f"      {i:>3d}  {NOMS_COND[c]:<21s}{p['duree']:>8.1f}{p['alpha_abs']:>15.2f}{p['alpha_rel']:>15.1f}"
                      f"{p['ocul_avant']:>16.1f}{p['ocul_eog']:>14.1f}")
            ligne_s.append((nom_s, ph))

    print("\n=== RÉSUMÉ PHYSIOLOGIQUE : les noms nominaux (1er run = yeux ouverts, 2e = fermés, 3e = mouvements) "
          "sont-ils plausibles ? ===")
    print("  (alpha = rythme de repos 8-13 Hz à l'arrière : il monte yeux fermés ; énergie oculaire = clignements et "
          "mouvements des yeux : maximale pendant les mouvements)\n")
    en_tete = ["session", "alpha 1er", "alpha 2e", "alpha 3e", "2e / 1er", "ocul. 1er", "ocul. 2e", "ocul. 3e",
               "alpha max", "ocul. max"]
    print("  " + f"{en_tete[0]:<9s}" + "".join(f"{t:>11s}" for t in en_tete[1:]))
    rapports, ordre_a, ordre_o = [], [], []
    for nom_s, ph in ligne_s:
        a = [ph[c]["alpha_abs"] if c in ph else np.nan for c in CONDITIONS]
        o = [ph[c]["ocul_avant"] if c in ph else np.nan for c in CONDITIONS]
        trois = len(ph) == 3
        rap = a[1] / a[0] if trois else np.nan
        am = CONDITIONS.index(max(ph, key=lambda c: ph[c]["alpha_abs"])) + 1 if trois else "-"
        om = CONDITIONS.index(max(ph, key=lambda c: ph[c]["ocul_avant"])) + 1 if trois else "-"

        def f(v, d):
            return "-" if np.isnan(v) else f"{v:.{d}f}"

        cases = [f(a[0], 2), f(a[1], 2), f(a[2], 2), "x" + f(rap, 2) if trois else "-", f(o[0], 1), f(o[1], 1), f(o[2], 1),
                 f"{am}e" if trois else "-", f"{om}e" if trois else "-"]
        print("  " + f"{nom_s:<9s}" + "".join(f"{t:>11s}" for t in cases))
        if trois:
            rapports.append(rap)
            ordre_a.append(am)
            ordre_o.append(om)
    if rapports:
        r = np.array(rapports)
        print(f"\n  alpha du 2e run > alpha du 1er run : {int((r > 1).sum())}/{len(r)} sessions (médiane x{np.median(r):.2f})")
        print(f"  run au plus fort alpha arrière     : 1er {ordre_a.count(1)}, 2e {ordre_a.count(2)}, 3e {ordre_a.count(3)}")
        print(f"  run à la plus forte énergie oculaire : 1er {ordre_o.count(1)}, 2e {ordre_o.count(2)}, "
              f"3e {ordre_o.count(3)}  (sessions à 3 runs de repos : {len(r)})")


# ---------------------------------------------------------------- repos : décisions et blocs
def decisions_brutes(x_causal, sf):
    """Même découpage que flux_decisions (banc 8) : fenêtres de 2 s toutes les 0,5 s ; covariances brutes."""
    n, pas = int(round(DUREE_S * sf)), int(round(PAS_S * sf))
    fins = np.arange(n, x_causal.shape[1] + 1, pas)
    seg = np.stack([x_causal[:, e - n:e] for e in fins])
    return fins / sf, estimate_covariances(reechantillonner(seg, sf))


def alpha_posterieur(x, sf):
    """Puissance 8-13 Hz à l'arrière de la tête (signal brut, sans filtre)."""
    f, p = welch(x[POSTERIEURS], fs=sf, nperseg=int(4 * sf), axis=-1)
    return float(p[:, (f >= 8) & (f <= 13)].mean())


def physio_run(X, sf):
    """Empreinte physiologique d'un run de repos (signal brut des .mat, sans notre filtre) :
    alpha arrière (absolu et relatif), énergie oculaire 1-10 Hz sur les canaux avant et sur les 3 canaux EOG."""
    eeg = X[:, :22].T * 1.0
    f, p = welch(eeg[POSTERIEURS], fs=sf, nperseg=int(4 * sf), axis=-1)
    alpha, large = (f >= 8) & (f <= 13), (f >= 1) & (f <= 40)
    sos = butter(4, BANDE_OCULAIRE, btype="bandpass", fs=sf, output="sos")

    def rms(z):
        return float(np.sqrt(np.mean(sosfiltfilt(sos, z, axis=-1) ** 2)))

    return {"duree": X.shape[0] / sf, "std_eeg": float(np.std(eeg)), "alpha_abs": alpha_posterieur(eeg, sf),
            "alpha_rel": float(100 * np.mean(p[:, alpha].sum(axis=1) / p[:, large].sum(axis=1))),
            "ocul_avant": rms(eeg[FRONTAUX]), "ocul_eog": rms(X[:, 22:25].T * 1.0) if X.shape[1] >= 25 else np.nan}


def lire_repos(runs, repos):
    sortie = {}
    for cond, i in repos.items():
        x = runs[i]["X"][:, :22].T * 1.0
        if x.shape[0] != 22 or not np.isfinite(x).all():
            raise ValueError(f"Run de repos {cond} : {x.shape[0]} canaux ou valeurs manquantes")
        sf = runs[i]["fs"]
        u, brut = decisions_brutes(filtrer(x, sf, True), sf)
        ph = physio_run(runs[i]["X"], sf)
        sortie[cond] = {"u": u, "brut": brut, "duree": x.shape[1] / sf, "alpha": ph["alpha_abs"], "physio": ph}
    return sortie


def empreinte_session(rep):
    """Verdicts physiologiques d'une session (noms nominaux) : alpha fermés/ouverts ; run le plus oculaire = mouvements ?"""
    berger = (rep["fermes"]["alpha"] / rep["ouverts"]["alpha"]) if {"ouverts", "fermes"} <= set(rep) else np.nan
    if len(rep) == 3:
        ocul_max3 = float(max(rep, key=lambda k: rep[k]["physio"]["ocul_avant"]) == "mouvements")
    else:
        ocul_max3 = np.nan
    return berger, ocul_max3


def blocs(u):
    """Numéros des 3 décisions de chaque fenêtre d'écoute simulée, sans recouvrement."""
    premiers = np.flatnonzero(u >= SAUT_S + DUREE_S - 1e-6)
    if not len(premiers):
        return np.zeros((0, N_PAR_BLOC), int)
    debut = np.arange(premiers[0], len(u) - N_PAR_BLOC + 1, PAS_BLOC)
    return debut[:, None] + np.arange(N_PAR_BLOC)


def scorer_repos(rep, ref, d0):
    """Scores de D0 sur tout le repos d'une session, recentré par `ref`. None si pas de repos."""
    if not rep:
        return None
    p, u, run, idx, cond, conds, decalage = [], [], [], [], [], [], 0
    for r, (c, d) in enumerate(rep.items()):
        score = d0.predict_proba(apply_euclidean_alignment(d["brut"], ref))[:, 1]
        b = blocs(d["u"]) + decalage
        p.append(score)
        u.append(d["u"])
        run.append(np.full(len(score), r))
        idx.append(b)
        cond += [c] * len(b)
        conds.append(c)
        decalage += len(score)
    return {"p": np.concatenate(p), "u": np.concatenate(u), "run": np.concatenate(run),
            "idx": np.concatenate(idx), "cond": np.array(cond), "conds": conds}


def maxima_blocs(rs):
    return scores_fenetres(rs["p"], rs["idx"]).max(axis=1)


def acceptation_repos(rs, seuil):
    """% de blocs de repos où une commande sortirait : tout, puis par condition."""
    m = maxima_blocs(rs)
    sortie = {"tout": 100 * np.mean(m > seuil)}
    for c in rs["conds"]:
        sortie[c] = 100 * np.mean(m[rs["cond"] == c] > seuil)
    return sortie


def fausses_min_repos(rs, seuil):
    """Fausses commandes par minute en flux libre (règle de L0), tout le repos puis par condition."""
    garde = rs["u"] >= SAUT_S + DUREE_S - 1e-6
    p, u, run = rs["p"][garde], rs["u"][garde], rs["run"][garde]
    zone = np.full(len(p), "repos", dtype=object)
    tirs, comptable = declencher(p, seuil, run, u, zone)
    periode = np.ones(len(p), bool)
    sortie = {"tout": fausses_par_minute(tirs, comptable, zone, periode)}
    for r, c in enumerate(rs["conds"]):
        ici = run == r
        sortie[c] = fausses_par_minute(tirs[ici], comptable[ici], zone[ici], periode[ici])
    return sortie


def reference_amorcee(ses, covs_f, fins_f):
    """Référence du flux au premier essai noté (celle que le jeu aurait alors), figée."""
    gd = np.flatnonzero(np.isin(ses["classe"], GAUCHE_DROITE))
    debut_note = ses["t_s"][gd[N_CALIB]] - 2.0
    t = np.floor((debut_note - DUREE_S + 1e-6) / MAJ_REF_S) * MAJ_REF_S
    garde = (fins_f <= t + 1e-6) & (fins_f > t - MEMOIRE_S)
    if garde.sum() < MIN_FLUX:
        raise RuntimeError("Référence du premier essai noté : flux trop court")
    return compute_reference_matrix(covs_f[garde]), int(garde.sum())


def courbe_repos(p_det, p_cote, f_test, idx, classes, t0, rs):
    """Tous les seuils utiles : (acceptation repos, justes, seuil, acceptation pieds/langue)."""
    m_rep = maxima_blocs(rs)
    s_fen = scores_fenetres(p_det, idx)
    candidats = np.concatenate([[-np.inf], np.unique(np.concatenate([m_rep, s_fen[np.isfinite(s_fen)]]))])
    points = []
    for s in candidats:
        m = mesures(*repondre(p_det, s, p_cote, f_test, idx, 0), classes, t0, f_test)
        points.append((100 * np.mean(m_rep > s), m["juste"], s, m["acceptation"]))
    return np.array(points)


# ---------------------------------------------------------------- entrées du banc 10 et du banc 9
def seuils_10b(sujets):
    """Seuils D0 du banc 10 : {(sujet, sens, classe sur laquelle il est réglé): seuil}, et leurs justes."""
    for liste in (TOUS, sujets):
        fichier = chemin10b(liste)
        if fichier.exists():
            d = pd.read_csv(fichier, float_precision="round_trip")
            d0 = d[d.config == "D0"]
            if set(sujets) <= set(d0.sujet):
                seuil, ref = {}, {}
                for r in d0[d0.mesure == "seuil"].itertuples():
                    regle = "tongue" if r.vu == "feet" else "feet"       # D0 jugé : réglé sur la classe testée
                    seuil[(r.sujet, r.sens, regle)] = r.valeur
                for r in d0[d0.mesure.isin(["juste", "acceptation_testee"])].itertuples():
                    regle = "tongue" if r.vu == "feet" else "feet"
                    ref[(r.sujet, r.sens, regle, r.mesure)] = r.valeur
                return seuil, ref
    raise FileNotFoundError("CSV du banc 10b introuvable dans results/banc_10/")


# ---------------------------------------------------------------- un sujet
def evaluer(sujet, seuils, ref10, res9):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    sessions = charger_continu(sujet)
    prep = [preparer(sessions[0], X1, y1), preparer(sessions[1], X2, y2)]
    chemins = chemins_mat(sujet)
    mats = [lire_runs_mat(chemins[0]), lire_runs_mat(chemins[1])]

    flux, zones, covs_flux, repos, info = [], [], [], [], []
    for s, ses in enumerate(sessions):
        covs_f, fins_f = cov_flux(ses)
        f = flux_decisions(ses, covs_f, fins_f)
        flux.append(f)
        zones.append(situer(f, ses)[0])
        covs_flux.append((covs_f, fins_f))
        avec, struct = structure(mats[s])
        c = {"avec": len(avec), "struct": struct}
        if len(avec) == len(ses["runs"]):
            c["ecart_moabb"] = max(
                np.abs(filtrer(mats[s][i]["X"][:, :22].T * 1.0, mats[s][i]["fs"], True) - run["causal"]).max()
                / (np.std(run["causal"]) + 1e-12) for i, run in zip(avec, ses["runs"]))
        else:
            c["ecart_moabb"] = np.inf
        u0, brut0 = decisions_brutes(ses["runs"][0]["causal"], ses["runs"][0]["sf"])
        ici = np.flatnonzero(f["run"] == 0)
        pos = np.searchsorted(u0, f["u"][ici] - 1e-6)
        c["ecart_methode"] = float(np.abs(brut0[pos] - f["brut"][ici]).max())
        rep = lire_repos(mats[s], struct) if struct else {}
        repos.append(rep)
        c["durees"] = [d["duree"] for d in rep.values()]
        c["berger"], c["ocul_max3"] = empreinte_session(rep)
        c["physio"] = {k: d["physio"] for k, d in rep.items()}
        info.append(c)

    lignes, a_sauver = [], {}
    controle = {"sessions": info, "ecart_d0": np.nan, "ecart_juste": 0.0, "ecart_acc": 0.0,
                "acc_app_repos": 0.0, "blocs": [], "ref_fenetres": []}
    fichier10 = DOSSIER / "banc_10" / f"flux10_sujet{sujet}.npz"

    for k, sens in ((1, "A->B"), (0, "B->A")):
        pref = PREFIXE[sens]
        app, test = prep[1 - k], prep[k]
        ses_app, ses_test = sessions[1 - k], sessions[k]
        f_app, f_test = flux[1 - k], flux[k]

        def noter(config, mesure, valeur, cond="-"):
            lignes.append({"sujet": sujet, "sens": sens, "config": config, "condition": cond,
                           "mesure": mesure, "valeur": float(valeur)})

        donnees, app_actif = donnees_detecteurs(app, ses_app, f_app, zones[1 - k])
        d0 = detecteur(*donnees["base"][:2])
        p_det = d0.predict_proba(f_test["cov"])[:, 1]
        p_cote = modele(app_actif, app["y"]).predict_proba(f_test["cov"])[:, 1]
        if fichier10.exists():
            with np.load(fichier10) as z:
                e = max(np.abs(p_det - z[f"{pref}_p_D0"]).max(), np.abs(p_cote - z[f"{pref}_p_cote"]).max())
            controle["ecart_d0"] = e if np.isnan(controle["ecart_d0"]) else max(controle["ecart_d0"], e)
        idx, classes, t0 = fenetres(f_test, ses_test)

        ref_test, n_ref = reference_amorcee(ses_test, *covs_flux[k])
        controle["ref_fenetres"].append(n_ref)
        rs_test = scorer_repos(repos[k], ref_test, d0)
        rs_app = scorer_repos(repos[1 - k], app["ref_tout"], d0)
        for rs, role in ((rs_test, "test"), (rs_app, "app")):
            if rs is not None:
                for c in rs["conds"]:
                    n = int((rs["cond"] == c).sum())
                    noter("controle", f"n_blocs_{role}", n, c)
                    controle["blocs"].append(n)
        if rs_test is not None:
            a_sauver.update({f"{pref}_rep_{c}_p_D0": rs_test["p"][rs_test["run"] == r]
                             for r, c in enumerate(rs_test["conds"])})

        def evaluer_seuil(config, seuil):
            m = mesures(*repondre(p_det, seuil, p_cote, f_test, idx, 0), classes, t0, f_test)
            for mesure in ("juste", "mauvais_cote", "sans_reponse", "latence_s", "acceptation",
                           "acceptation_feet", "acceptation_tongue"):
                noter(config, mesure, m[mesure])
            noter(config, "seuil", seuil)
            if rs_test is not None:
                for c, v in acceptation_repos(rs_test, seuil).items():
                    noter(config, "acceptation_repos", v, c)
            return m

        # question 1 : seuils D0 du banc 10 (pieds, langue) sur le vrai repos ; contrôle : D0 du banc 10 reproduit
        for config, classe in (("S_pieds", "feet"), ("S_langue", "tongue")):
            seuil = seuils[(sujet, sens, classe)]
            m = evaluer_seuil(config, seuil)
            controle["ecart_juste"] = max(controle["ecart_juste"], abs(m["juste"] - ref10[(sujet, sens, classe, "juste")]))
            controle["ecart_acc"] = max(controle["ecart_acc"], abs(
                m[f"acceptation_{classe}"] - ref10[(sujet, sens, classe, "acceptation_testee")]))
            noter(config, "acceptation_classe_reglee", m[f"acceptation_{classe}"])

        # question 3 : seuil L0 du banc 9 en flux libre
        if rs_test is not None:
            choix = res9[(res9.sujet == sujet) & (res9.sens == sens) & (res9.config == LIGNES9["L0"])]
            seuil_l0 = float(choix[choix.mesure == "seuil"].valeur.iloc[0])
            noter("S_L0", "seuil", seuil_l0)
            for c, v in fausses_min_repos(rs_test, seuil_l0).items():
                noter("S_L0", "fa_min", v, c)

        # question 2 : seuil réglé sur le vrai repos de la session d'entraînement, puis courbe après coup
        if rs_app is not None and rs_test is not None:
            seuil = seuil_appris(rs_app["p"], rs_app["idx"], CIBLE_SEUIL)
            evaluer_seuil("S_repos", seuil)
            noter("S_repos", "acceptation_appris", 100 * np.mean(maxima_blocs(rs_app) > seuil))
            controle["acc_app_repos"] = max(controle["acc_app_repos"], 100 * np.mean(maxima_blocs(rs_app) > seuil))
            pts = courbe_repos(p_det, p_cote, f_test, idx, classes, t0, rs_test)
            for budget in BUDGETS:
                acc, juste, s, acc_pl = meilleur(pts, budget)
                for mesure, v in (("acceptation_repos", acc), ("juste", juste), ("seuil", s),
                                  ("acceptation_pl", acc_pl)):
                    noter(f"C{budget}", mesure, v)

    # empreinte physiologique de chaque run de repos (une ligne par session ; sens = T ou E) : sert à confirmer les noms
    for s, c in enumerate(info):
        for cond, ph in c["physio"].items():
            for mesure, v in ph.items():
                lignes.append({"sujet": sujet, "sens": "T" if s == 0 else "E", "config": "physio",
                               "condition": cond, "mesure": mesure, "valeur": float(v)})
    return lignes, controle, a_sauver


# ---------------------------------------------------------------- tableaux et verdicts
def rapport(df, controles, res9, ref10):
    sujets = sorted(df.sujet.unique())
    complet = sujets == TOUS

    def ps(config, mesure, cond="-"):
        d = df[(df.config == config) & (df.mesure == mesure) & (df.condition == cond)]
        return d.groupby("sujet")["valeur"].mean()

    def moy(config, mesure, cond="-"):
        s = ps(config, mesure, cond)
        return s.mean() if len(s) else np.nan

    def cellules(config, mesure, cond="-"):
        d = df[(df.config == config) & (df.mesure == mesure) & (df.condition == cond)]
        return d.set_index(["sujet", "sens"]).valeur

    def reglee_alignee(config):
        """Acceptation de la classe réglée, seulement sur les cellules sujet x sens où le repos existe."""
        r = cellules(config, "acceptation_classe_reglee")
        return r.loc[cellules(config, "acceptation_repos", "tout").index].groupby("sujet").mean()

    def ok(condition):
        return "OK" if condition else "ÉCHEC"

    def fmt(x, d=1):
        return "-" if x is None or np.isnan(x) else f"{x:.{d}f}"

    def ecart(a, b):
        e = (a - b).dropna().to_numpy()
        if len(e) == 0:
            return "non évaluable"
        texte = f"{e.mean():+.1f}"
        if len(e) > 1:
            bas, haut = ic95(e)
            texte += f" [{bas:+.1f} ; {haut:+.1f}]"
        return texte + f", {(e > 0).sum()}/{len(e)} en hausse"

    sess = [c for ctl in controles for c in ctl["sessions"]]
    n_sess = len(sess)
    print("\n=== 0. CONTRÔLES (à vérifier AVANT d'interpréter) ===")
    imprevu = sum(c["struct"] is None for c in sess)
    n3 = sum(c["struct"] is not None and len(c["struct"]) == 3 for c in sess)
    n1 = sum(c["struct"] is not None and len(c["struct"]) == 1 for c in sess)
    n0 = sum(c["struct"] is not None and len(c["struct"]) == 0 for c in sess)
    six = all(c["avec"] == 6 for c in sess)
    print(f"  Structure des .mat : {n_sess} sessions ; 6 runs d'essais partout : {six} ; repos = 3 runs : {n3}, "
          f"1 run : {n1}, aucun : {n0}, imprévu : {imprevu} [imprévu = 0] {ok(imprevu == 0 and six)}")
    cond_dispo = {c: sum(c in x["struct"] for x in sess if x["struct"]) for c in CONDITIONS}
    print("  Sessions avec repos (noms nominaux) : " + ", ".join(f"{NOMS_COND[c]} {n}/{n_sess}" for c, n in cond_dispo.items()))
    pire = max(c["ecart_moabb"] for c in sess)
    print(f"  Signal .mat = signal MOABB (filtre causal), écart relatif maximal : {pire:.1e} [< 1e-6] {ok(pire < 1e-6)}")
    durees = [d for c in sess for d in c["durees"]]
    if durees:
        print(f"  Durées des runs de repos : {min(durees):.0f} à {max(durees):.0f} s "
              f"(information ; ce qui compte est le nombre de blocs, plus bas)")
    # noms des conditions : empreinte physiologique (alpha arrière fermés/ouverts ; run le plus oculaire = mouvements)
    b = np.array([c["berger"] for c in sess], float)
    b = b[~np.isnan(b)]
    o3 = np.array([c["ocul_max3"] for c in sess], float)
    o3 = o3[~np.isnan(o3)]
    part_b = 100 * np.mean(b > 1) if len(b) else np.nan
    part_o = 100 * np.mean(o3 > 0) if len(o3) else np.nan
    if len(b):
        print(f"  Noms des conditions : alpha arrière, 2e run > 1er run : {int((b > 1).sum())}/{len(b)} sessions "
              f"({part_b:.0f} %, médiane x{np.median(b):.2f}) [>= {SEUIL_ETIQUETTES:.0f} %] "
              f"{'confirmé' if part_b >= SEUIL_ETIQUETTES else 'NON CONFIRMÉ'}")
    if len(o3):
        print(f"  Noms des conditions : énergie oculaire maximale dans le 3e run : {int((o3 > 0).sum())}/{len(o3)} sessions "
              f"({part_o:.0f} %) [>= {SEUIL_ETIQUETTES:.0f} %] {'confirmé' if part_o >= SEUIL_ETIQUETTES else 'NON CONFIRMÉ'}")
    etiq_ok = bool(len(b) and len(o3) and part_b >= SEUIL_ETIQUETTES and part_o >= SEUIL_ETIQUETTES)
    if etiq_ok:
        print("  -> NOMS CONFIRMÉS : les colonnes par condition portent leur nom")
    else:
        print("  -> NOMS NON CONFIRMÉS : les colonnes par condition portent un nom provisoire (« ? ») ; les verdicts "
              "Q1 à Q3 utilisent le repos groupé et n'en dépendent pas ; les noms se fixent avec --inventaire")

    def nom(c):
        return NOMS_COND[c] + ("" if etiq_ok else " ?")

    em = max(c["ecart_methode"] for c in sess)
    print(f"  Décisions du repos = méthode du flux (même code sur un run d'essais) : {em:.1e} [< 1e-9] {ok(em < 1e-9)}")
    e0 = [c["ecart_d0"] for c in controles if not np.isnan(c["ecart_d0"])]
    if len(e0) == len(controles):
        print(f"  D0 et côté = banc 10 (flux10) : écart {max(e0):.1e} [< 1e-6] {ok(max(e0) < 1e-6)}")
    else:
        print("  D0 et côté = banc 10 (flux10) : NON VÉRIFIÉ (flux10_sujetN.npz absents de results/banc_10/)")
    ej, ea = max(c["ecart_juste"] for c in controles), max(c["ecart_acc"] for c in controles)
    print(f"  D0 jugé du banc 10 reproduit : justes {ej:.2f} pt, acceptation {ea:.2f} pt [<= 0,15] "
          f"{ok(ej <= 0.15 and ea <= 0.15)}")
    aa = max(c["acc_app_repos"] for c in controles)
    print(f"  Seuil réglé sur le repos : acceptation maximale à l'apprentissage {aa:.1f} % [<= {CIBLE_SEUIL:.0f}] "
          f"{ok(aa <= CIBLE_SEUIL + 1e-9)}")
    nb = [n for c in controles for n in c["blocs"]]
    if nb:
        print(f"  Blocs de repos par condition et session : {min(nb)} à {max(nb)} [>= {MIN_BLOCS}] "
              f"{ok(min(nb) >= MIN_BLOCS)}")
    else:
        print("  Blocs de repos par condition et session : ÉCHEC (aucun repos lu)")
    n_cel = 2 * len(sujets)
    c_test, c_deux = cellules("S_pieds", "acceptation_repos", "tout"), cellules("S_repos", "acceptation_repos", "tout")
    couverture = len(c_test) == n_cel and len(c_deux) == n_cel
    print(f"  Couverture (sujet x sens) : repos dans la session testée {len(c_test)}/{n_cel}, dans les deux sessions "
          f"{len(c_deux)}/{n_cel} -> {'COMPLÈTE' if couverture else 'INCOMPLÈTE : verdicts pour information'}")
    n_ref = [n for c in controles for n in c["ref_fenetres"]]
    print(f"  Fenêtres de flux dans la référence du premier essai noté : {min(n_ref)} à {max(n_ref)} "
          f"[>= {MIN_FLUX}] {ok(min(n_ref) >= MIN_FLUX)}")

    cols = ["tout"] + list(CONDITIONS)
    titres = ["tout le repos"] + [nom(c) for c in CONDITIONS]
    print("\n=== 1. VRAI REPOS ET SEUILS D0 DU BANC 10 : acceptation à tort (%, moyenne des sujets) ===\n")
    lignes = [("seuil réglé sur pieds", "S_pieds"), ("seuil réglé sur langue", "S_langue")]
    t = pd.DataFrame({tt: [moy(c, "acceptation_repos", k) for _, c in lignes] for k, tt in zip(cols, titres)},
                     index=[n for n, _ in lignes])
    t.loc["moyenne des deux seuils"] = t.mean()
    t["pour mémoire : classe réglée"] = [reglee_alignee("S_pieds").mean(), reglee_alignee("S_langue").mean(), np.nan]
    t.loc["moyenne des deux seuils", "pour mémoire : classe réglée"] = t["pour mémoire : classe réglée"].iloc[:2].mean()
    print(t.round(1).to_string())
    print("  n sujets : " + ", ".join(f"{nom(c)} {len(ps('S_pieds', 'acceptation_repos', c))}" for c in CONDITIONS))
    print("  « classe réglée » : acceptation de la pensée sur laquelle le seuil a été réglé (banc 10 : 17,0 % en moyenne)")

    print("\n=== 2. FLUX LIBRE, seuil L0 du banc 9 : fausses commandes par minute de vrai repos ===\n")
    ref_l0 = res9[(res9.config == LIGNES9["L0"]) & (res9.mesure == "fa_repos_min") & res9.sujet.isin(sujets)]
    ref_l0 = ref_l0.groupby("sujet").valeur.mean().mean()
    t = pd.DataFrame({tt: [moy("S_L0", "fa_min", k)] for k, tt in zip(cols, titres)}, index=["S_L0 (règle L0)"])
    print(t.round(2).to_string())
    print(f"  Pour mémoire, « repos » avant l'indice au banc 9 : {ref_l0:.2f} fausses/min (limite {LIMITE_FA:.1f}, visé 1,0)")

    print("\n=== 3. SEUIL RÉGLÉ SUR LE VRAI REPOS (cible 15 %), testé sur l'autre session ===\n")
    col = [("juste", "justes %"), ("mauvais_cote", "mauvais côté %"), ("sans_reponse", "sans réponse %"),
           ("acceptation_feet", "accept. pieds %"), ("acceptation_tongue", "accept. langue %"),
           ("acceptation", "accept. pieds+langue %"), ("latence_s", "délai s")]
    t = pd.DataFrame({tt: [moy("S_repos", m)] for m, tt in col}, index=["S_repos"])
    for k, tt in zip(cols, titres):
        t[f"repos : {tt} %"] = moy("S_repos", "acceptation_repos", k)
    print(t.round(1).T.to_string(header=False))
    d0_juste = pd.Series({s: np.mean([v for (su, se, cl, me), v in ref10.items()
                                      if su == s and me == "juste"]) for s in sujets})
    print(f"  Pour mémoire, D0 du banc 10 (seuil réglé sur pieds/langue) : {d0_juste.mean():.1f} % de justes")

    print("\n=== 4. COURBE DE COMPROMIS sur le vrai repos (seuil connu après coup : diagnostic, pas un niveau) ===\n")
    t = pd.DataFrame({f"<={b}%": [moy(f"C{b}", "juste"), moy(f"C{b}", "acceptation_repos"),
                                  moy(f"C{b}", "acceptation_pl")] for b in BUDGETS},
                     index=["justes %", "accept. repos obtenue %", "accept. pieds+langue %"])
    print(t.round(1).to_string())

    print("\n=== 5. ÉCARTS (appariés par sujet, IC95) ===\n")
    pl = (ps("S_pieds", "acceptation_repos", "tout") + ps("S_langue", "acceptation_repos", "tout")) / 2
    reglee = (reglee_alignee("S_pieds") + reglee_alignee("S_langue")) / 2
    print(f"  accept. vrai repos - accept. de la classe réglée (seuils banc 10) : {ecart(pl, reglee)}")
    print(f"  justes S_repos - D0 du banc 10                                     : {ecart(ps('S_repos', 'juste'), d0_juste)}")

    print("\n=== 6. PAR SUJET ===\n")
    t = pd.DataFrame({"S_repos justes %": ps("S_repos", "juste"), "D0 banc 10 justes %": d0_juste,
                      "accept. repos (S_repos) %": ps("S_repos", "acceptation_repos", "tout"),
                      "accept. pieds+langue (S_repos) %": ps("S_repos", "acceptation"),
                      "accept. repos, seuils banc 10 %": pl}).T
    for c in CONDITIONS:
        t.loc[f"accept. {nom(c)} (S_repos) %"] = ps("S_repos", "acceptation_repos", c)
    t.columns = [f"S{s}" for s in t.columns]
    print(t.round(1).to_string())

    print("\n=== VERDICTS (critères figés) ===")
    if not complet or not couverture:
        print("  (essai partiel ou couverture incomplète : verdicts donnés pour information seulement)")
    if not etiq_ok:
        print("  (noms des conditions non confirmés : « pire cas » désigne un run, son nom est provisoire ; "
              "les moyennes groupées ne dépendent pas des noms)")
    q1 = pl.mean()
    pire = max(((moy(c, "acceptation_repos", k), nom(k)) for c in ("S_pieds", "S_langue") for k in CONDITIONS
                if not np.isnan(moy(c, "acceptation_repos", k))), default=(np.nan, "-"))
    if np.isnan(q1):
        print("  Q1 : non évaluable (pas de repos dans la session testée)")
    else:
        verdict = ("MIEUX refusé que pieds/langue" if q1 <= REPOS_MIEUX else
                   "à peu près comme pieds/langue" if q1 <= REPOS_PAREIL else "MOINS bien refusé que pieds/langue")
        print(f"  Q1 vrai repos, seuils du banc 10 : {q1:.1f} % d'acceptation (<= {REPOS_MIEUX:.0f} mieux, "
              f"<= {REPOS_PAREIL:.0f} pareil) -> {verdict} ; pire cas {pire[0]:.1f} % ({pire[1]})")
    fa = moy("S_L0", "fa_min", "tout")
    if not np.isnan(fa):
        print(f"  Q3 flux libre, seuil L0 : {fa:.2f} fausses/min (limite {LIMITE_FA:.1f}) -> "
              f"{'tient' if fa <= LIMITE_FA else 'ne tient pas'} ; banc 9 : {ref_l0:.2f}")
    juste, acc = moy("S_repos", "juste"), moy("S_repos", "acceptation_repos", "tout")
    if np.isnan(juste):
        print("  Q2 : non évaluable (repos absent de la session d'entraînement ou testée)")
        return
    pire2 = max(((moy("S_repos", "acceptation_repos", k), nom(k)) for k in CONDITIONS
                 if not np.isnan(moy("S_repos", "acceptation_repos", k))), default=(np.nan, "-"))
    if acc > LIMITE_ACCEPT:
        niveau = f"insuffisant (acceptation repos au-dessus de {LIMITE_ACCEPT:.0f} %)"
    elif juste >= SEUIL_PROTO:
        niveau = "minimum prototype atteint (pour le REPOS)"
    else:
        niveau = "partiel" if juste >= SEUIL_PARTIEL else "insuffisant"
    pl_acc = moy("S_repos", "acceptation")
    print(f"  Q2 S_repos : {juste:.1f} % de justes, {acc:.1f} % d'acceptation sur le vrai repos -> {niveau}")
    print(f"     pire condition : {pire2[0]:.1f} % ({pire2[1]}) [limite {LIMITE_ACCEPT:.0f} %] ; "
          f"pieds+langue laissent passer {pl_acc:.1f} % à ce seuil"
          + (" : le niveau ne vaut PAS pour une distraction pieds/langue" if pl_acc > LIMITE_ACCEPT else ""))
    if juste >= SEUIL_PROTO and acc <= LIMITE_ACCEPT:
        print("  -> lecture : le repos se refuse assez bien pour un prototype ; suite = valider hors 2a (jeu 1 de BCI IV)")
    else:
        print("  -> lecture : le vrai repos n'ouvre pas le niveau prototype ; la référence reste D0 du banc 10 "
              "(47,0 % de justes)")


def chemin(sujets):
    base = "resultats_banc_essai_test11"
    if sorted(set(sujets)) != TOUS:
        base += "_partiel_sujets" + "-".join(map(str, sujets))
    return DOSSIER11 / f"{base}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=TOUS)
    parser.add_argument("--inventaire", action="store_true", help="liste la structure des .mat puis s'arrête")
    args = parser.parse_args()
    if args.inventaire:
        inventaire(args.sujets)
        return
    sortie = chemin(args.sujets)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    seuils, ref10 = seuils_10b(args.sujets)
    res9, _ = fichiers_banc9(args.sujets)

    lignes, controles, depart = [], [], time.time()
    for sujet in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {sujet} #####")
        try:
            l, c, flux = evaluer(sujet, seuils, ref10, res9)
        except Exception:
            print(f"!! Échec pour le sujet {sujet} :")
            traceback.print_exc()
            continue
        lignes += l
        controles.append(c)
        pd.DataFrame(lignes).to_csv(sortie, index=False)  # sauvegarde au fur et à mesure
        np.savez_compressed(sortie.parent / f"flux11_sujet{sujet}.npz", **flux)
        print(f"Sujet {sujet} terminé en {time.time() - t0:.0f} s")

    if not lignes:
        print("Aucun résultat.")
        return
    rapport(pd.DataFrame(lignes), controles, res9, ref10)
    print(f"\nDurée totale : {(time.time() - depart) / 60:.1f} min")
    print(f"Fichier sauvegardé : {sortie}")


if __name__ == "__main__":
    main()
