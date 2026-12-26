"""
Banc d'essai 16 (diagnostic), jeu 1 de BCI IV : le détecteur est-il limité par la calibration ou par la méthode ?
PROTOCOLE : claude/banc_16_protocole.md (FIGÉ le 2026-12-25, avant tout décodage des lignes K et E).

QUESTION (une seule) : à méthode et quantité d'exemples égales, le détecteur classe-t-il mieux l'évaluation quand il apprend sur
l'évaluation elle-même plutôt que sur la calibration ?

LIGNES (mêmes matrices du cache, même notation, même modèle de côté) :
    T      = D0 du banc 13 (contrôle : doit retrouver son CSV à 1e-9 près)
    K      = recette R apprise sur la calibration
    E      = recette R apprise sur l'évaluation, HORS TRANCHE (chaque tranche est notée par un modèle appris sur les autres)
    E_tout = comme E, avec toutes les fenêtres hors tranche (information, hors grille)
E et E_tout utilisent les réponses de l'évaluation : ce ne sont JAMAIS des performances.

Matrices : cache du banc 15, lu par `banc_essai_15.lire_cache`. Choix des fenêtres : `compter_banc_16`.
Aucun fichier dont dépend le cache n'est modifié.

MODES (depuis la racine du dépôt) :
    python -m experiments.banc_essai_16 --autotest   # simulation, sans données : le script se teste lui-même
    python -m experiments.banc_essai_16 --sujets     # le banc, depuis le cache
Aucun résultat n'est affiché tant qu'un contrôle de la section 0 n'est pas OK.

Termes. Tranche : un run de l'évaluation, entre deux pauses longues. Hors tranche : noté par un modèle qui n'a rien appris de cette
tranche. Fuite : une réponse que le modèle devait deviner se retrouve dans ce qu'il a appris.
"""
import argparse
import contextlib
import io
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments import banc_essai_13 as b13
from experiments import banc_essai_15 as b15
from experiments import compter_banc_16 as c16
from src import bench_utils as bu

OK, ECHEC, NON_VERIFIE = b13.OK, b13.ECHEC, b13.NON_VERIFIE

# ---------------------------------------------------------------- constantes FIGÉES (protocole banc 16)
SORTIE = Path("results/banc_16")
NOM_CSV = "resultats_banc_essai_test16.csv"
EMPREINTE_BANC15 = "e798931ca23a60799de111161d92b23c58f9829f859fd9f720779579c1815021"
EMPREINTE_COMPTAGE = "ae581f2af71d231798b05ef6463b0ba411c229461067e5d809c59b449e55d74f"
# Protocole §4 : (action, rien). « cal » = disponibles en calibration ; « mini » / « maxi » = disponibles par modèle de E ; « n » = retenus.
EFFECTIFS = {"a": {"cal": (200, 188), "mini": (189, 187), "maxi": (213, 203), "n": (189, 187)},
             "b": {"cal": (230, 188), "mini": (321, 308), "maxi": (338, 312), "n": (230, 188)},
             "f": {"cal": (216, 187), "mini": (294, 304), "maxi": (309, 317), "n": (216, 187)},
             "g": {"cal": (217, 188), "mini": (318, 286), "maxi": (337, 316), "n": (217, 188)}}
E_VISE, E_PLAFOND, D_MIN, MIN_SUJETS = 40.0, 35.0, 5.0, 3                          # grille figée, protocole §6
LIGNES = ("T", "K", "E", "E_tout")
SOURCES = {"K": "cal_cov", "E": "ev_cov", "E_tout": "ev_cov"}                      # matrices apprises par chaque ligne
INVARIANTS = ("n_imageries", "min_neutre", "min_mains", "min_traine", "min_repos", "min_pause", "minutes_repos_eval", "signe_pct")
SUITES = {
    "ÉCART ENTRE CALIBRATION ET ÉVALUATION": "un seul test ciblé : électrodes sensorimotrices sans les occipitales (la flèche visuelle)",
    "PLAFOND DE LA MÉTHODE": "arrêter de régler la calibration sur ce jeu ; changer de représentation, à confirmer sur un jeu neuf",
    "PAS DE CONCLUSION": "décision de l'utilisateur",
}


# ================================================================ 1. quelles fenêtres, pour quel modèle (aucune covariance lue)
def planifier(mat, cal, evp, cfg):
    """Pour chaque ligne, une liste de modèles ; chaque modèle = (indices « action », indices « rien ») dans les matrices du cache."""
    ses = b13.session_calibration(cal, cfg, signal=False)
    k_action, k_rien = c16.choisir_calibration(ses, {"u": mat["cal_u"], "run": mat["cal_run"]}, cfg)
    ana = b13.analyser_etiquettes(evp["lab"], evp["sf"], cfg)
    action, rien, coupures = c16.choisir_evaluation(ana, mat["ev_u"], evp["sf"], cfg)
    tranche = np.searchsorted(coupures, mat["ev_u"])
    hors = [(action[tranche[action] != f], rien[tranche[rien] != f]) for f in range(len(coupures) + 1)]
    n_a = min([len(k_action)] + [len(a) for a, _ in hors])
    n_r = min([len(k_rien)] + [len(r) for _, r in hors])

    def egaliser(a, r):
        return c16.prelever(a, n_a), c16.prelever(r, n_r)

    return {"K": [egaliser(k_action, k_rien)], "E": [egaliser(a, r) for a, r in hors], "E_tout": hors,
            "tranche": tranche, "coupures": coupures, "n": (n_a, n_r)}


# ================================================================ 2. apprentissage et scores
def exemples(cov, action, rien):
    """(matrices, étiquettes 0 = « rien » / 1 = « action », indices)."""
    idx = np.concatenate([rien, action])
    return cov[idx], np.repeat([0, 1], [len(rien), len(action)]), idx


def apprendre_et_noter(mat, plan):
    """Scores de K, E et E_tout sur toutes les décisions d'évaluation, et ce que chaque modèle a RÉELLEMENT reçu."""
    n = len(mat["ev_u"])
    scores, modeles = {}, {}
    for nom, source in SOURCES.items():
        p, modeles[nom] = np.full(n, np.nan), []
        for f, (action, rien) in enumerate(plan[nom]):
            X, y, idx = exemples(mat[source], action, rien)
            d = bu.detecteur(X, y)                                   # Tangent Space + LR, C = 1, classes équilibrées (banc 13)
            note = np.arange(n) if nom == "K" else np.flatnonzero(plan["tranche"] == f)
            p[note] = d.predict_proba(mat["ev_cov"][note])[:, 1]
            modeles[nom].append({"x": X, "y": y, "idx": idx, "note": note})
        scores[nom] = p
    return scores, modeles


def auc_par_tranche(ctx, p, tranche):
    sortie = []
    for f in range(int(tranche.max()) + 1):
        sel = ctx["periode"] & np.isin(ctx["zone"], ("mains", "repos")) & (tranche == f)
        vrai = ctx["zone"][sel] == "mains"
        sortie.append(float(roc_auc_score(vrai, p[sel])) if vrai.any() and not vrai.all() else np.nan)
    return sortie


def noter(dec_t, p, evp, cfg, tranche, ligne):
    """Notation du banc 13, appelée telle quelle avec les scores `p` ; le côté reste celui de D0 (`dec_t["p1"]`)."""
    lignes, extra, ctx = b13.noter_sujet(dict(dec_t, p_det=p), evp["lab"], evp["sf"], cfg)
    if ligne == "T":
        extra.update({k: dec_t[k] for k in b15.CLES_DECODAGE})
    else:                                                            # R1, R0, R1hp : seuils de D0, sans objet pour un autre détecteur
        lignes = {k: v for k, v in lignes.items() if k.startswith("C")}
    par = auc_par_tranche(ctx, p, tranche)
    extra.update({f"auc_tranche_{f + 1}": v for f, v in enumerate(par)})
    extra["auc_moy_tranches"] = float(np.nanmean(par))
    return lignes, extra, ctx


def traiter(mat, cal, evp, cfg):
    """Tout un sujet : T, puis K, E, E_tout, puis la notation des quatre lignes."""
    dec_t, _, _ = b15.detecter(mat, cfg, "T")
    plan = planifier(mat, cal, evp, cfg)
    scores, modeles = apprendre_et_noter(mat, plan)
    scores["T"] = dec_t["p_det"]
    out = {}
    for ligne in LIGNES:
        lignes, extra, ctx = noter(dec_t, scores[ligne], evp, cfg, plan["tranche"], ligne)
        if ligne != "T":
            na, nr = [int((m["y"] == 1).sum()) for m in modeles[ligne]], [int((m["y"] == 0).sum()) for m in modeles[ligne]]
            extra.update({"n_modeles": len(na), "n_action_min": min(na), "n_action_max": max(na), "n_rien_min": min(nr), "n_rien_max": max(nr)})
        out[ligne] = {"lignes": lignes, "extra": extra, "ctx": ctx}
    return {"dec_t": dec_t, "plan": plan, "scores": scores, "modeles": modeles, "out": out}


# ================================================================ 3. section 0 : contrôles recalculés à part
def masque_calibration(cal, cfg):
    """Échantillons de la calibration où le sujet imagine : de chaque flèche à flèche + 4 s."""
    m = np.zeros(cal["x"].shape[1], bool)
    n = int(round(cfg.imagerie_s * cal["sf"]))
    for p in cal["pos"] - 1:
        m[p:p + n] = True
    return m


def masque_evaluation(lab):
    """Échantillons de l'évaluation où le sujet imagine, relus directement dans les étiquettes : les -1 / +1, et le NaN de consigne
    qui précède chaque suite."""
    v = np.where(np.isnan(lab), 9, lab).astype(int)
    m = np.abs(v) == 1
    val, deb, fin = b13.segmenter(v)
    for j in np.flatnonzero(val == 9):
        if j + 1 < len(val) and abs(val[j + 1]) == 1:
            m[deb[j]:fin[j]] = True
    return m


def parts_imagerie(masque, u, sf, cfg):
    n = int(round(cfg.duree_s * sf))
    return np.array([masque[f - n:f].mean() for f in np.rint(u * sf).astype(int)])


def plus_petit_ecart(u_appris, u_notes, duree):
    """Plus petit écart (s) entre une fenêtre apprise et une fenêtre notée ; négatif = elles se recouvrent."""
    d = np.maximum((u_appris - duree)[:, None] - u_notes[None, :], (u_notes - duree)[None, :] - u_appris[:, None])
    return float(d.min())


def controles_sujet(s, mat, cal, evp, cfg, r, comptage, ref):
    c = []
    add = lambda nom, ok, det: c.append((f"sujet {s} : {nom}", OK if ok else ECHEC, det))
    plan, modeles, out, n_ev = r["plan"], r["modeles"], r["out"], len(mat["ev_u"])

    ses = b13.session_calibration(cal, cfg, signal=False)
    g_c = b13.grille_decisions(b13.longueurs(ses), cfg)
    g_e = b13.grille_decisions(b13.longueurs(b13.session_signal_evaluation(evp["x"], evp["sf"], cfg, signal=False)), cfg)
    meme = all(a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-9) for a, b in
               ((g_c["u"], mat["cal_u"]), (g_c["run"], mat["cal_run"]), (g_e["u"], mat["ev_u"])))
    add("grille des décisions du cache = grille du comptage", meme, f"{len(mat['cal_u'])} calibration, {n_ev} évaluation")

    n_a, n_r = plan["n"]
    tout = [(len(a), len(b)) for a, b in plan["E_tout"]]
    add("effectifs = comptage refait à part", (n_a, n_r) == (comptage["n_action"], comptage["n_rien"])
        and tout == list(zip(comptage["apprend_action"], comptage["apprend_rien"])), f"N = {n_a} « action » / {n_r} « rien »")

    # ce qui est RÉELLEMENT entré dans chaque détecteur (source attendue écrite ici, pas relue dans SOURCES)
    attendu = {"K": ("cal_cov", "cal_u", masque_calibration(cal, cfg), cal["sf"]),
               "E": ("ev_cov", "ev_u", masque_evaluation(evp["lab"]), evp["sf"])}
    attendu["E_tout"] = attendu["E"]
    zone_ev = out["T"]["ctx"]["zone"]
    bonne_source, bonnes_etiquettes, bons_effectifs, sans_recouvrement = [], [], [], []
    for nom, (source, temps, masque, sf) in attendu.items():
        zone = mat["zone_hp"] if nom == "K" else zone_ev
        for f, m in enumerate(modeles[nom]):
            bonne_source.append(np.array_equal(m["x"], mat[source][m["idx"]]) and len(m["x"]) == len(m["y"]))
            u = mat[temps][m["idx"]]
            part = parts_imagerie(masque, u, sf, cfg)
            bonnes_etiquettes.append(np.array_equal(part, m["y"].astype(float)) and bool((zone[m["idx"][m["y"] == 0]] == "repos").all()))
            voulu = tout[f] if nom == "E_tout" else (n_a, n_r)
            bons_effectifs.append((int((m["y"] == 1).sum()), int((m["y"] == 0).sum())) == voulu)
            sans_recouvrement.append(bool((np.diff(np.sort(u)) >= cfg.duree_s - 1e-6).all()))
    total = len(bonne_source)
    add("exemples appris = les matrices de la bonne source (K : calibration ; E : évaluation)", all(bonne_source), f"{sum(bonne_source)}/{total} modèles")
    add("étiquettes apprises vraies (« action » 100 % imagerie, « rien » 0 % et hors pause)", all(bonnes_etiquettes),
        f"{sum(bonnes_etiquettes)}/{total} modèles, recalcul échantillon par échantillon")
    add("exactement N par classe (K, E) ; E_tout = tout le hors tranche", all(bons_effectifs), f"{sum(bons_effectifs)}/{total} modèles")
    add("fenêtres apprises sans recouvrement", all(sans_recouvrement), f"{sum(sans_recouvrement)}/{total} modèles")

    for nom in ("E", "E_tout"):
        fois = np.bincount(np.concatenate([m["note"] for m in modeles[nom]]), minlength=n_ev)
        add(f"{nom} : chaque décision notée par exactement un modèle", len(fois) == n_ev and bool((fois == 1).all())
            and len(modeles[nom]) == comptage["n_coupures"] + 1 and bool(np.isfinite(r["scores"][nom]).all()), f"{len(modeles[nom])} modèles")
        ecart = min(plus_petit_ecart(mat["ev_u"][m["idx"]], mat["ev_u"][m["note"]], cfg.duree_s) for m in modeles[nom])
        add(f"FUITE {nom} : aucune fenêtre apprise à moins de {c16.GARDE_S:g} s d'une décision notée par le même modèle",
            ecart >= c16.GARDE_S - 1e-6, f"plus petit écart {ecart:.2f} s (paire par paire)")

    n, ecarts = b15.comparer_valeurs({(l, m): v for (suj, l, m), v in ref.items() if suj == s}, b15.valeurs(out["T"]["lignes"], out["T"]["extra"]))
    add("CONTRÔLE : la ligne T redonne le banc 13", n > 0 and not ecarts,
        f"{n} valeurs égales à 1e-9 près" if not ecarts else f"{len(ecarts)} écart(s) sur {n} : {ecarts[:3]}")
    attendus = {("info", k): ref.get((s, "info", k), np.inf) for k in INVARIANTS}
    faux = [ligne for ligne in LIGNES[1:] if b15.comparer_valeurs(attendus, b15.valeurs({}, out[ligne]["extra"]))[1]]
    add("zones, imageries, repos et côté bien lu identiques au banc 13 pour K, E, E_tout", not faux, "identiques" if not faux else f"diffèrent : {faux}")
    add("modèle de côté identique dans toutes les lignes", all(np.array_equal(out[l]["ctx"]["p1"], r["dec_t"]["p1"]) for l in LIGNES),
        "probabilités de côté de D0")
    p = r["scores"]
    d_kt, d_ek = float(np.abs(p["K"] - p["T"]).max()), float(np.nanmax(np.abs(p["E"] - p["K"])))
    add("les détecteurs K et E sont bien différents (et différents de D0)", d_kt > 1e-6 and d_ek > 1e-6, f"écarts maximaux {d_kt:.2f} et {d_ek:.2f}")
    pires = max(out[l]["lignes"]["C2"]["fausses_min"] for l in LIGNES)
    add("C2 respecte son budget de 2,0 fausses/min (4 lignes)", pires <= 2.0 + 1e-9, f"maximum {pires:.3f}")
    hasard = max(abs(out[l]["lignes"]["C2"]["controle_hasard_zero"]) for l in LIGNES)
    add("hasard à décalage 0 = mesure directe (4 lignes)", hasard < 1e-9, f"écart {hasard:.1e}")
    return c


def effectifs_comptes(k):
    """Les mêmes quatre couples, pris dans le comptage d'un sujet."""
    return {"cal": (k["k_action"], k["k_rien"]), "mini": (min(k["apprend_action"]), min(k["apprend_rien"])),
            "maxi": (max(k["apprend_action"]), max(k["apprend_rien"])), "n": (k["n_action"], k["n_rien"])}


# ================================================================ 4. grille figée et affichage
def lecture_16(c2_e, c2_k):
    """(lecture, moyenne de E, nombre de sujets avec E - K >= +5). Protocole §6."""
    e, k = np.asarray(c2_e, float), np.asarray(c2_k, float)
    moyenne, n = float(e.mean()), int((e - k >= D_MIN - 1e-9).sum())
    if moyenne >= E_VISE - 1e-9 and n >= MIN_SUJETS:
        return "ÉCART ENTRE CALIBRATION ET ÉVALUATION", moyenne, n
    if moyenne < E_PLAFOND - 1e-9:
        return "PLAFOND DE LA MÉTHODE", moyenne, n
    return "PAS DE CONCLUSION", moyenne, n


def ligne_tableau(nom, valeurs, n=1, signe=False):
    f = f"{{:>{'+' if signe else ''}10.{n}f}}"
    return f"{nom:<10}" + "".join(f.format(v) for v in valeurs)


def afficher_resultats(res, extra, lettres):
    entete = f"{'':<10}" + "".join(f"{s:>10}" for s in lettres) + f"{'moyenne':>10}"
    avec_moy = lambda v: list(v) + [float(np.mean(v))]
    c2 = lambda l: np.array([res[s][l]["C2"]["justes"] for s in lettres])

    print("\n--- Exemples par classe et par modèle : « action » / « rien » ---")
    for s in lettres:
        e = {l: extra[s][l] for l in LIGNES[1:]}
        t = e["E_tout"]
        print(f"  {s} : K et E {e['E']['n_action_min']} / {e['E']['n_rien_min']} ({e['E']['n_modeles']} modèles pour E) ; "
              f"E_tout {t['n_action_min']}-{t['n_action_max']} / {t['n_rien_min']}-{t['n_rien_max']}")

    print("\n--- C2 justes % (meilleur seuil choisi après coup, 2,0 fausses/min au plus) ---\n" + entete)
    for l in LIGNES:
        print(ligne_tableau(l, avec_moy(c2(l))))
    print(ligne_tableau("E - K", avec_moy(c2("E") - c2("K")), signe=True))

    print("\n--- Au seuil C2 : détection % (imageries qui reçoivent une commande) ---\n" + entete)
    for l in LIGNES:
        print(ligne_tableau(l, avec_moy([res[s][l]["C2"]["detection"] for s in lettres])))
    print("--- Au seuil C2 : fausses commandes/min pendant les pauses (information) ---")
    for l in LIGNES:
        print(ligne_tableau(l, avec_moy([res[s][l]["C2"]["fa_pause_min"] for s in lettres]), n=2))

    for cle, titre in (("auc_eval", "AUC d'évaluation, scores de tous les modèles regroupés"),
                       ("auc_moy_tranches", "AUC d'évaluation, moyenne des tranches (insensible au regroupement)")):
        v = lambda l: np.array([extra[s][l][cle] for s in lettres])
        print(f"\n--- {titre} ---\n" + entete)
        for l in LIGNES:
            print(ligne_tableau(l, avec_moy(v(l)), n=3))
        print(ligne_tableau("E - K", avec_moy(v("E") - v("K")), n=3, signe=True))

    print("\n--- Courbe après coup, moyenne des sujets : fausses/min obtenues | justes % ---")
    for l in LIGNES:
        points = [(b, np.mean([res[s][l][f"C{b:g}"]["fausses_min"] for s in lettres]), np.mean([res[s][l][f"C{b:g}"]["justes"] for s in lettres]))
                  for b in b13.BUDGETS_APRES_COUP]
        print(f"  {l:<7}" + "   ".join(f"<= {b:g} : {fa:.2f} | {j:.1f}" for b, fa, j in points))


def afficher_lecture(res, extra, lettres):
    v = lambda l: [res[s][l]["C2"]["justes"] for s in lettres]
    lecture, moyenne, n = lecture_16(v("E"), v("K"))
    reserve = [s for s in lettres if min(extra[s]["E"]["n_action_min"], extra[s]["E"]["n_rien_min"]) < c16.RESERVE_N]
    print(f"\n=== LECTURE (grille figée) : {lecture}{' — AVEC RÉSERVE ' + str(reserve) if reserve else ''} ===")
    print(f"  E, C2 justes moyen : {moyenne:.2f} % (écart : exige >= {E_VISE:.0f} ; plafond si < {E_PLAFOND:.0f})")
    print(f"  sujets avec E - K >= +{D_MIN:.0f} points : {n}/{len(lettres)} (écart : exige >= {MIN_SUJETS}) ; "
          + ", ".join(f"{s} {e - k:+.1f}" for s, e, k in zip(lettres, v("E"), v("K"))))
    auc = [extra[s]["E"]["auc_eval"] - extra[s]["K"]["auc_eval"] for s in lettres]
    print(f"  E - K sur l'AUC d'évaluation (affiché, non jugé) : moyenne {np.mean(auc):+.3f} ; " + ", ".join(f"{s} {d:+.3f}" for s, d in zip(lettres, auc)))
    tout = float(np.mean(v("E_tout")))
    print(f"  E_tout (information, hors grille) : C2 justes moyen {tout:.2f} %")
    if lecture == "PLAFOND DE LA MÉTHODE" and tout >= E_PLAFOND:
        print("  ATTENTION : E_tout dépasse 35 % alors que E non : le « plafond » tient surtout au nombre d'exemples.")
    print(f"  suite prévue : {SUITES[lecture]}.")
    print("E apprend avec les réponses : ce n'est jamais une performance. Exploratoire (jeu déjà vu) : aucune adoption.")


def ecrire_csv(res, extra, lettres, sortie):
    rows = [(s, l, ligne, k, x) for s in lettres for l in LIGNES for (ligne, k), x in b15.valeurs(res[s][l], extra[s][l]).items()]
    fichier = Path(sortie) / NOM_CSV
    pd.DataFrame(rows, columns=["sujet", "variante", "ligne", "mesure", "valeur"]).to_csv(fichier, index=False)
    return fichier


# ================================================================ 5. mode --sujets
def sujets(dossier, sortie, lettres=b13.SUJETS, reference=b15.REFERENCE, cache=b15.CACHE, n_canaux=b13.N_CANAUX,
           empreinte_ref=b15.EMPREINTE_REFERENCE, effectifs=EFFECTIFS):
    t0 = time.time()
    if Path(sortie).resolve() == Path(reference).resolve().parent:
        print("La sortie du banc 16 ne doit pas être le dossier de la référence (banc 13). Rien n'a été fait.")
        return 1
    print("=== 0. CONTRÔLES (étape A : code, référence, fichiers, cache, effectifs) ===")
    controles, charges, comptages = b15.controles_code(reference, empreinte_ref), {}, {}
    for nom, module, attendu in (("banc 15 importé", b15, EMPREINTE_BANC15), ("comptage importé", c16, EMPREINTE_COMPTAGE)):
        ok = b13.empreinte(module.__file__) == attendu
        controles.append((f"code du {nom} = version validée", OK if ok else NON_VERIFIE, Path(module.__file__).name + (" inchangé" if ok else " a changé")))
    for s in lettres:
        add = lambda nom, ok, det: controles.append((f"sujet {s} : {nom}", OK if ok else ECHEC, det))
        try:
            charges[s] = cal, evp = b13.charger_sujet(s, dossier)
            cfg = b13.cfg_sujet(cal["classes"])
            controles += b13.controles_donnees(s, cal, evp, cfg, n_canaux)
            meta = b15.lire_meta(cache, s, dossier)
            autres = {k: (v, b15.versions()[k]) for k, v in meta["versions"].items() if b15.versions()[k] != v}
            add("cache conforme aux fichiers bruts et au code", True, "empreintes identiques" + (f" ; versions différentes (information) : {autres}" if autres else ""))
            k = comptages[s] = c16.compter_sujet(cal, evp, cfg)
            add("pauses longues entre les runs", k["n_coupures"] == c16.COUPURES_ATTENDUES[s], f"{k['n_coupures']} (attendu {c16.COUPURES_ATTENDUES[s]})")
            add("fenêtres pures et écart appris / noté >= 2 s", k["action_pure"] and k["rien_pur"] and k["ecart_s"] >= c16.GARDE_S - 1e-6,
                f"plus petit écart {k['ecart_s']:.1f} s")
            if effectifs is not None:
                vus = effectifs_comptes(k)
                faux = [f"{c} {vus[c]} au lieu de {effectifs[s][c]}" for c in effectifs[s] if vus[c] != effectifs[s][c]]
                add("effectifs = ceux du protocole (§4)", not faux,
                    f"N = {k['n_action']} / {k['n_rien']}" if not faux else "protocole non retrouvé : " + " ; ".join(faux))
        except (b13.ErreurLecture, ValueError) as e:
            add("fichiers", False, str(e))
    controles.append(("couverture : 4 sujets sur 4", OK if len(comptages) == len(b13.SUJETS) == len(lettres) else ECHEC,
                      f"{len(comptages)} prêts sur {len(b13.SUJETS)} attendus"))
    b13.afficher_controles(controles)
    if any(st != OK for _, st, _ in controles):
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape A). Rien n'a été décodé. Envoyer cet affichage.")
        return 1

    print("\n=== 1. APPRENTISSAGE ET NOTATION (matrices relues dans le cache) ===", flush=True)
    ref = b15.lire_reference(reference)
    Path(sortie).mkdir(parents=True, exist_ok=True)
    res, extra, ctl = {}, {}, []
    for s in lettres:
        debut = time.time()
        cal, evp = charges.pop(s)
        cfg = b13.cfg_sujet(cal["classes"])
        try:
            mat = b15.lire_cache(cache, s, dossier, cfg)
        except b13.ErreurLecture as e:
            print(f"\nAUCUN VERDICT : {e}")
            return 1
        r = traiter(mat, cal, evp, cfg)
        res[s] = {l: r["out"][l]["lignes"] for l in LIGNES}
        extra[s] = {l: r["out"][l]["extra"] for l in LIGNES}
        ctl += controles_sujet(s, mat, cal, evp, cfg, r, comptages[s], ref)
        ctx = r["out"]["T"]["ctx"]
        appris = {f"{champ}_{nom}_{f + 1}": m[champ] for nom, liste in r["modeles"].items() for f, m in enumerate(liste) for champ in ("idx", "y")}
        np.savez_compressed(Path(sortie) / f"flux16_sujet{s}.npz", u=mat["ev_u"], tranche=r["plan"]["tranche"], p1=r["dec_t"]["p1"],
                            zone=ctx["zone"].astype(str), periode=ctx["periode"], cal_u=mat["cal_u"],
                            **{f"p_{l}": r["scores"][l] for l in LIGNES}, **appris)
        print(f"  sujet {s} : {r['plan']['n'][0]} « action » / {r['plan']['n'][1]} « rien » par modèle, {len(r['modeles']['E'])} tranches ; "
              f"{(time.time() - debut) / 60:.1f} min", flush=True)
        del mat, r, ctx, cal, evp

    print("\n=== 0. CONTRÔLES (étape B : calculés) ===")
    ctl.append(b15.controle_signe_global({"T": {s: extra[s]["T"] for s in lettres}}, lettres))
    b13.afficher_controles(ctl)
    verdict_ok = all(st == OK for _, st, _ in ctl)
    fichier = ecrire_csv(res, extra, lettres, sortie)
    if not verdict_ok:                                               # aucun chiffre à l'écran : on répare avant de regarder
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape B). Aucun résultat n'est affiché.")
        print(f"CSV écrit pour audit : {fichier}. Envoyer cet affichage en entier.")
        return 2
    afficher_resultats(res, extra, lettres)
    print(f"\nCSV : {fichier}  ({(time.time() - t0) / 60:.1f} min au total)")
    afficher_lecture(res, extra, lettres)
    return 0


# ================================================================ 6. mode --autotest (simulation)
def fabriquer16(graine, classes, n_canaux=8, effet=2.0, leurre=1.0):
    """Sujet simulé : calibration comme au banc 13 ; évaluation en 4 runs séparés par des pauses longues. Canal 0 ou 1 plus fort pendant
    l'imagerie (selon la classe). `leurre` > 1 plante exprès un écart calibration / évaluation : le canal 2 devient plus fort pendant
    l'IMAGERIE en calibration, et pendant le REPOS en évaluation."""
    rng = np.random.default_rng(graine)
    sf = b13.FS
    pos, t = [], 20.9
    for k in range(200):
        pos.append(int(round(t * sf)) + 1)
        t += 8.0 + (22.0 if (k + 1) % 15 == 0 else 0.0)
    y = np.concatenate([rng.permutation([-1] * 50 + [1] * 50) for _ in range(2)]).astype(float)
    tache_cal = np.zeros(int(round((t + 2.0) * sf)), int)
    for p0, classe in zip(pos, y):
        tache_cal[p0 - 1:p0 - 1 + 4 * sf] = int(classe)
    lab = c16.etiquettes_par_runs(rng, sf)
    tache_ev = np.zeros(len(lab), int)
    for im in b13.analyser_etiquettes(lab, sf, b13.cfg_sujet(classes))["imageries"]:
        tache_ev[im["debut"]:im["fin"]] = im["val"]
    melange = rng.standard_normal((n_canaux, n_canaux)) * 0.4 + 1.5 * np.eye(n_canaux)

    def signal(tache, fort_canal_2):
        src = rng.standard_normal((n_canaux, len(tache)))
        src[0] *= np.where(tache == -1, effet, 1.0)
        src[1] *= np.where(tache == 1, effet, 1.0)
        src[2] *= np.where(fort_canal_2, leurre, 1.0)
        return np.clip(np.rint(melange @ src * 300), -30000, 30000).astype(np.int16).T

    return {"cnt_cal": signal(tache_cal, tache_cal != 0), "pos": np.asarray(pos, float), "y": y, "cnt_ev": signal(tache_ev, tache_ev == 0),
            "lab_ev": lab, "classes": list(classes), "clab": [f"C{i}" for i in range(n_canaux)], "sf": float(sf)}


PAIRES = {"a": ("left", "foot"), "b": ("left", "right"), "f": ("left", "foot"), "g": ("left", "right")}


def fabriquer_scene(dossier, graine, **reglages):
    for i, (s, classes) in enumerate(PAIRES.items()):
        b13.ecrire_fichiers(dossier, s, fabriquer16(graine + i, classes, **reglages))


def c2_de_la_scene(dossier):
    """{ligne: C2 justes des 4 sujets} par le même chemin que --sujets (matrices en mémoire, sans cache ni référence)."""
    c2 = {l: [] for l in LIGNES}
    for s in PAIRES:
        cal, evp = b13.charger_sujet(s, dossier)
        cfg = b13.cfg_sujet(cal["classes"])
        r = traiter(b15.construire_matrices(cal, evp, cfg), cal, evp, cfg)
        for l in LIGNES:
            c2[l].append(r["out"][l]["lignes"]["C2"]["justes"])
    return c2


def test_grille(T):
    print("\n--- 1. grille figée : les bords ---")
    cas = (([40] * 4, [35, 35, 35, 40], "ÉCART ENTRE CALIBRATION ET ÉVALUATION", "Ē = 40,00 et 3 sujets à +5,00"),
           ([39.99] * 4, [0] * 4, "PAS DE CONCLUSION", "Ē = 39,99"),
           ([40] * 4, [35.01, 35.01, 35.01, 35], "PAS DE CONCLUSION", "3 sujets à +4,99"),
           ([60, 60, 20, 20], [0, 0, 20, 20], "PAS DE CONCLUSION", "Ē = 40 mais 2 sujets seulement"),
           ([35] * 4, [0] * 4, "PAS DE CONCLUSION", "Ē = 35,00 n'est pas < 35"),
           ([34.99] * 4, [0] * 4, "PLAFOND DE LA MÉTHODE", "Ē = 34,99 même avec un grand écart"))
    for e, k, attendu, nom in cas:
        T.verifier(f"{nom} -> {attendu}", lecture_16(e, k)[0] == attendu)


def test_plan(T):
    print("\n--- 2. plan d'apprentissage (scène écrite à la main, réponses connues) ---")
    cfg = b13.cfg_sujet(("left", "right"))
    cal = c16.scene_calibration()
    u_c = np.concatenate([np.arange(2.0, 41.1, 0.5), np.arange(43.0, 80.0 + 1e-9, 0.5)])
    mat = {"cal_u": u_c, "cal_run": (u_c > 41.1).astype(int), "ev_u": np.arange(2.0, 84.5 + 1e-9, 0.5)}
    lab = c16.scene_evaluation()
    p = planifier(mat, cal, {"lab": lab, "sf": 100.0}, cfg)
    temps = lambda nom, u: [(u[a].tolist(), u[r].tolist()) for a, r in p[nom]]
    T.verifier("N = le plus petit effectif : 2 et 2", p["n"] == (2, 2), str(p["n"]))
    T.verifier("K : premier et dernier de la calibration", temps("K", u_c) == [([12.0, 72.0], [16.5, 78.5])])
    T.verifier("E : chaque modèle apprend sur l'autre tranche", temps("E", mat["ev_u"]) ==
               [([77.5, 79.5], [73.0, 75.0]), ([16.0, 34.5], [10.5, 23.5])])
    T.verifier("E_tout : tout ce qui est hors tranche", temps("E_tout", mat["ev_u"]) ==
               [([77.5, 79.5], [73.0, 75.0]), ([16.0, 18.0, 30.5, 32.5, 34.5], [10.5, 12.5, 21.5, 23.5])])
    T.verifier("recalcul à part des imageries : 5 + 1,5 + 7 + 4 s", int(masque_evaluation(lab).sum()) == 1750)


def test_bout_en_bout(T, tmp):
    print("\n--- 3. bout en bout : 4 sujets simulés à l'échelle réelle (8 canaux), sans écart planté ---")
    d, cache = tmp / "donnees", tmp / "cache"
    fabriquer_scene(d, 10)
    print("  référence : banc 13 sur ces fichiers...", flush=True)
    code, _ = b15.muet(b13.sujets, d, tmp / "ref", b13.SUJETS, n_canaux=8)
    ref_csv = tmp / "ref" / "resultats_banc_essai_test13.csv"
    T.verifier("référence simulée produite par le banc 13", code == 0 and ref_csv.exists())
    print("  cache...", flush=True)
    for s in PAIRES:
        cal, evp = b13.charger_sujet(s, d)
        cfg = b13.cfg_sujet(cal["classes"])
        b15.ecrire_cache(cache, s, b15.construire_matrices(cal, evp, cfg), d)
    h = b13.empreinte(ref_csv)
    args = dict(reference=ref_csv, cache=cache, n_canaux=8, empreinte_ref=h, effectifs=None)
    print("  banc 16...", flush=True)
    code, sortie = b15.muet(sujets, d, tmp / "res", **args)
    csv = tmp / "res" / NOM_CSV
    T.verifier("--sujets : code 0, section 0 entièrement OK, CSV et 4 fichiers de flux", code == 0 and "[ÉCHEC]" not in sortie
               and "[NON VÉRIFIÉ]" not in sortie and csv.exists() and len(list((tmp / "res").glob("flux16_sujet*.npz"))) == 4, f"code {code}")
    if code != 0:
        print(sortie)
        return
    df, ref = pd.read_csv(csv), b15.lire_reference(ref_csv)
    bilan = [b15.comparer_valeurs({(l, m): x for (su, l, m), x in ref.items() if su == s},
                                  {(r.ligne, r.mesure): r.valeur for r in df[(df.sujet == s) & (df.variante == "T")].itertuples()})
             for s in b13.SUJETS]
    T.verifier("PARITÉ de T : toutes les valeurs du banc 13 retrouvées (depuis les deux CSV)", all(n > 200 and not e for n, e in bilan),
               ", ".join(f"{s} {n} valeurs, {len(e)} écart(s)" for s, (n, e) in zip(b13.SUJETS, bilan)))
    T.verifier("K, E, E_tout : lignes C<b> seulement (pas de R1 / R0 / R1hp)",
               sorted(df[df.variante != "T"].ligne.unique()) == sorted([f"C{b:g}" for b in b13.BUDGETS_APRES_COUP] + ["info"]))
    g = lambda s, v, l, m: float(df[(df.sujet == s) & (df.variante == v) & (df.ligne == l) & (df.mesure == m)].valeur.iloc[0])
    e, k = [g(s, "E", "C2", "justes") for s in b13.SUJETS], [g(s, "K", "C2", "justes") for s in b13.SUJETS]
    mot = "ÉCART" if np.mean(e) >= 40 and sum(x - y >= 5 for x, y in zip(e, k)) >= 3 else ("PLAFOND" if np.mean(e) < 35 else "PAS DE CONCLUSION")
    T.verifier("lecture affichée = grille recalculée à part depuis le CSV", f"LECTURE (grille figée) : {mot}" in sortie
               and f"C2 justes moyen : {np.mean(e):.2f} %" in sortie, f"K {np.mean(k):.1f}, E {np.mean(e):.1f} : {mot}")
    deltas = ", ".join(f"{s} {x - y:+.1f}" for s, x, y in zip(b13.SUJETS, e, k))
    T.verifier("écarts affichés sujet par sujet = C2(E) - C2(K) du CSV (et non - T)", deltas in sortie, deltas)
    auc = []
    for s in b13.SUJETS:
        with np.load(tmp / "res" / f"flux16_sujet{s}.npz") as z:
            sel = z["periode"] & np.isin(z["zone"], ("mains", "repos"))
            auc += [abs(roc_auc_score(z["zone"][sel] == "mains", z[f"p_{l}"][sel]) - g(s, l, "info", "auc_eval")) for l in LIGNES]
    T.verifier("chaque ligne du CSV vient bien de ses propres scores (AUC recalculée depuis les fichiers de flux)", max(auc) < 1e-9,
               f"écart maximal {max(auc):.1e}")
    T.verifier("sans écart planté, la lecture n'est pas « écart » et le détecteur trouve le signal", mot != "ÉCART"
               and min(g(s, "E", "info", "auc_eval") for s in b13.SUJETS) > 0.7)
    fuites = []
    for s in b13.SUJETS:
        with np.load(tmp / "res" / f"flux16_sujet{s}.npz") as z:
            n_tr = int(z["tranche"].max()) + 1
            fuites.append(n_tr == (3 if s == "a" else 4) and all(not (z["tranche"][z[f"idx_E_{f + 1}"]] == f).any() for f in range(n_tr))
                          and all(len(z[f"y_E_{f + 1}"]) == len(z["y_K_1"]) for f in range(n_tr)))
    T.verifier("fichiers de flux : 3 tranches (a) ou 4, aucune fenêtre de la tranche notée, même effectif que K", all(fuites))

    print("  contrôles négatifs (erreurs glissées exprès dans le banc entier)...", flush=True)

    def relancer(nom, **autres):
        return b15.muet(sujets, d, tmp / nom, **dict(args, **autres))

    def sans_verdict(code, sortie, marque, attendu=2):
        return (code == attendu and any("[ÉCHEC]" in l and marque in l for l in sortie.splitlines())
                and "LECTURE (grille" not in sortie and "C2 justes %" not in sortie)

    vrai_plan, vrais_exemples = planifier, exemples

    def une_fenetre_en_fuite(*a, **kw):
        p = vrai_plan(*a, **kw)
        action, rien = p["E"][0]
        autres = p["E_tout"][1][0]                                   # hors tranche 2 = contient la tranche 1
        intrus = autres[p["tranche"][autres] == 0][3]                # UNE fenêtre de la tranche notée, à effectif constant
        p["E"][0] = (np.r_[action[1:], intrus], rien)
        return p

    def modeles_decales(*a, **kw):
        p = vrai_plan(*a, **kw)
        p["E"] = p["E"][1:] + p["E"][:1]                             # chaque modèle note une tranche qu'il a apprise
        return p

    def une_etiquette_fausse(*a, **kw):
        X, y, idx = vrais_exemples(*a, **kw)
        i, j = np.flatnonzero(y == 0)[0], np.flatnonzero(y == 1)[0]
        y = y.copy()
        y[i], y[j] = 1, 0
        return X, y, idx

    def matrices_decalees(cov, action, rien):
        return vrais_exemples(np.roll(cov, -1, axis=0), action, rien)        # étiquettes justes, matrices prises un cran plus loin

    vrai_apprendre = apprendre_et_noter

    def e_sur_la_calibration(mat, plan):
        autre = np.resize(mat["cal_cov"], mat["ev_cov"].shape)     # matrices de calibration, répétées jusqu'à la longueur voulue
        SOURCES["E"] = "autre"
        try:
            return vrai_apprendre(dict(mat, autre=autre), plan)
        finally:
            SOURCES["E"] = "ev_cov"

    try:
        globals()["planifier"] = une_fenetre_en_fuite
        T.verifier("FUITE d'UNE fenêtre dans un modèle de E -> ÉCHEC, aucune lecture", sans_verdict(*relancer("n1"), "FUITE E "))
        globals()["planifier"] = modeles_decales
        T.verifier("modèles de E décalés d'une tranche -> ÉCHEC, aucune lecture", sans_verdict(*relancer("n2"), "FUITE E "))
        globals()["planifier"] = vrai_plan
        globals()["exemples"] = une_etiquette_fausse
        T.verifier("deux étiquettes échangées -> ÉCHEC, aucune lecture", sans_verdict(*relancer("n3"), "étiquettes apprises"))
        globals()["exemples"] = matrices_decalees
        T.verifier("matrices décalées d'une décision par rapport aux étiquettes -> ÉCHEC, aucune lecture",
                   sans_verdict(*relancer("n4"), "bonne source"))
        globals()["exemples"] = vrais_exemples
        globals()["apprendre_et_noter"] = e_sur_la_calibration
        T.verifier("E apprend sur les matrices de la calibration -> ÉCHEC, aucune lecture", sans_verdict(*relancer("n4b"), "bonne source"))
    finally:
        globals()["planifier"], globals()["exemples"], globals()["apprendre_et_noter"] = vrai_plan, vrais_exemples, vrai_apprendre

    faux_csv = tmp / "ref_fausse.csv"
    x = pd.read_csv(ref_csv)
    x.loc[(x.sujet == "f") & (x.ligne == "C2") & (x.mesure == "justes"), "valeur"] += 0.5
    x.to_csv(faux_csv, index=False)
    T.verifier("référence modifiée de 0,5 -> la ligne de contrôle échoue, aucune lecture",
               sans_verdict(*relancer("n5", reference=faux_csv, empreinte_ref=b13.empreinte(faux_csv)), "la ligne T"))
    code, sortie = relancer("n6", effectifs={s: {"n": (1, 1)} for s in PAIRES})
    T.verifier("effectifs différents du protocole -> arrêt avant tout décodage, rien n'est écrit",
               sans_verdict(code, sortie, "protocole", attendu=1) and not (tmp / "n6").exists())
    code, sortie = relancer("n7", empreinte_ref="0" * 64)
    T.verifier("référence non conforme -> aucune lecture, rien n'est écrit", code == 1 and not (tmp / "n7").exists())
    code, _ = relancer("ref")
    T.verifier("sortie = dossier de la référence -> refusé", code == 1 and b13.empreinte(ref_csv) == h)
    b13.ecrire_fichiers(d, "b", fabriquer16(99, PAIRES["b"]))
    code, sortie = relancer("n8")
    T.verifier("fichier brut changé depuis le cache -> arrêt avant tout décodage", code == 1 and "cache périmé" in sortie
               and not (tmp / "n8").exists())


def test_instrument(T, tmp):
    print("\n--- 4. l'instrument voit-il ce qu'il doit voir ? (scènes à réponse connue) ---")
    fabriquer_scene(tmp / "ecart", 30, leurre=3.0)
    c2 = c2_de_la_scene(tmp / "ecart")
    T.verifier("écart planté (le canal 2 signale l'imagerie en calibration, le repos en évaluation) -> « écart »",
               lecture_16(c2["E"], c2["K"])[0] == "ÉCART ENTRE CALIBRATION ET ÉVALUATION", f"K {np.mean(c2['K']):.1f}, E {np.mean(c2['E']):.1f}")
    fabriquer_scene(tmp / "bruit", 50, effet=1.0)
    c2 = c2_de_la_scene(tmp / "bruit")
    T.verifier("aucun signal -> « plafond » (E reste au niveau du hasard : pas de fuite cachée)",
               lecture_16(c2["E"], c2["K"])[0] == "PLAFOND DE LA MÉTHODE" and max(c2["E"] + c2["E_tout"]) < 20,
               f"E {np.mean(c2['E']):.1f}, E_tout {np.mean(c2['E_tout']):.1f}")


def autotest():
    T = b13.Test()
    t0 = time.time()
    print("=== AUTOTEST banc 16 (simulation : aucun fichier réel lu) ===")
    T.verifier("bench_utils.py et riemann_utils.py = version validée", b13.controle_parite()[0] == OK)
    T.verifier("banc 13, banc 15 et comptage = versions validées", b13.empreinte(b13.__file__) == b15.EMPREINTE_BANC13
               and b13.empreinte(b15.__file__) == EMPREINTE_BANC15 and b13.empreinte(c16.__file__) == EMPREINTE_COMPTAGE)
    test_grille(T)
    test_plan(T)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        test_bout_en_bout(T, Path(tmp))
        test_instrument(T, Path(tmp))
    print(f"\n{len(T.lignes) - T.echecs}/{len(T.lignes)} contrôles OK en {(time.time() - t0) / 60:.1f} min")
    print("AUTOTEST OK" if T.echecs == 0 else f"AUTOTEST ÉCHEC ({T.echecs})")
    return 0 if T.echecs == 0 else 1


def main():
    with contextlib.suppress(AttributeError, io.UnsupportedOperation):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Banc 16 : calibration ou méthode ?")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--autotest", action="store_true", help="simulation : le script se teste lui-même (sans données)")
    mode.add_argument("--sujets", action="store_true", help="le banc, sur les 4 sujets, depuis le cache")
    ap.add_argument("--dossier", default=str(b13.DOSSIER))
    ap.add_argument("--sortie", default=str(SORTIE))
    ap.add_argument("--reference", default=str(b15.REFERENCE))
    ap.add_argument("--cache", default=str(b15.CACHE))
    a = ap.parse_args()
    if a.autotest:
        return autotest()
    return sujets(a.dossier, Path(a.sortie), reference=a.reference, cache=a.cache)


if __name__ == "__main__":
    sys.exit(main())
