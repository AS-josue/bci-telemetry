"""
Banc d'essai 15 (piste 14A), jeu 1 de BCI IV : le repos des pauses de calibration entre dans la classe « rien » du détecteur.
PROTOCOLE : claude/banc_15_protocole.md (FIGÉ le 2026-12-24, avant tout décodage de cette variante sur les vrais fichiers).

QUESTION (une seule) : montrer au détecteur D0 le repos des pauses de calibration l'aide-t-il à mieux séparer repos et imagerie
sur l'évaluation ?

UNE SEULE VARIABLE : les exemples « rien » de D0. Deux lignes calculées sur les MÊMES matrices :
    T = D0 du banc 13 (contrôle : doit retrouver son CSV à 1e-9 près)
    P = D0 du banc 13 + des fenêtres des pauses de calibration
Lecture, matrices, modèle de côté, seuils, zones et notation : code du banc 13 et de `src/bench_utils.py`, importés.

CACHE : les matrices longues à calculer sont gardées dans results/cache_bci_iv_1/ (hors Git) pour les bancs suivants. On y range
les covariances BRUTES (exactement symétriques : triangle supérieur sans perte) et les MOYENNES DE RÉFÉRENCE déjà calculées ; les
matrices recentrées en sont refaites à l'identique en quelques secondes, sans recalculer aucune moyenne.

MODES (depuis la racine du dépôt) :
    python -m experiments.banc_essai_15 --autotest   # simulation, sans données : le script se teste lui-même
    python -m experiments.banc_essai_15 --sujets     # le banc, depuis les fichiers bruts (~50 min) ; écrit le cache
    python -m experiments.banc_essai_15 --rejouer    # le même banc depuis le cache (quelques minutes), sorties dans rejeu/
Aucun verdict n'est affiché tant qu'un contrôle de la section 0 n'est pas OK.

Termes. Exemple : une fenêtre de 2 s montrée au détecteur pendant son apprentissage, avec son étiquette. Cache : résultat
intermédiaire gardé sur le disque pour ne pas le recalculer. Empreinte : nombre calculé sur le contenu d'un fichier ; il change si
le fichier change.
"""
import argparse
import contextlib
import hashlib
import inspect
import io
import json
import os
import platform
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pyriemann
import scipy
import sklearn
from sklearn.metrics import roc_auc_score

from experiments import banc_essai_13 as b13
from src import bench_utils as bu
from src.riemann_utils import apply_euclidean_alignment

OK, ECHEC, NON_VERIFIE = b13.OK, b13.ECHEC, b13.NON_VERIFIE

# ---------------------------------------------------------------- constantes FIGÉES (protocole banc 15)
SORTIE = Path("results/banc_15")
CACHE = Path("results/cache_bci_iv_1")
REFERENCE = Path("results/banc_13/resultats_banc_essai_test13.csv")
NOM_CSV = "resultats_banc_essai_test15.csv"
EMPREINTE_BANC13 = "dadc44b2b4c115cc96153a296e4ae0ac57344edff4505e56a6e5a375cfb7babf"
EMPREINTE_REFERENCE = "5d2f66d3137f9a95480ccaeec895cf9cfda21f5f08b0affc27b82deeec100d8e"
CIBLE_C2, MIN_HAUSSES = 40.0, 3          # critère figé : C2 moyen >= 40 % ET >= 3 sujets sur 4 en hausse
GARDE_S = 2.0                            # aucune fenêtre ajoutée à moins de 2 s de la coupure entre les 2 runs
FORMAT_CACHE = 1
VARIANTES = ("T", "P")
CLES_DECODAGE = ("fa_cal", "fa_cal_hp", "auc_cal", "repos_cal_min", "repos_cal_hp_min", "repos_cal_compte_min",
                 "repos_cal_compte_pauses_min", "repos_cal_compte_hp_min", "futur", "ecart_grille", "secondes", "seuil_r1", "seuil_r1hp")
INVARIANTS = ("n_imageries", "min_neutre", "min_mains", "min_traine", "min_repos", "min_pause", "minutes_repos_eval",
              "repos_cal_min", "repos_cal_hp_min", "signe_pct")          # ne dépendent pas du détecteur
ENTETE_FAUX = "(neutre/traîne/repos/pause/mains)"                         # en-tête du banc 13 : ne suit pas l'ordre des nombres
ENTETE_JUSTE = "(" + "/".join(b13.ZONES) + ")"
MATRICES = ("cal_brut", "ev_brut", "avant_brut", "actif_brut", "cal_refs", "ev_refs", "ref_tout")
TABLEAUX = ("cal_u", "cal_run", "zone_brut", "zone_hp", "periode_cal", "ev_u", "ev_run", "t_s", "essai_run", "classe", "y")
TEXTES = ("zone_brut", "zone_hp", "classe", "y")


# ================================================================ 1. les matrices (la partie longue, commune à T et P)
def blocs_reference(u, cfg):
    """Pour chaque décision, le début du bloc de 10 s qui fixe sa référence de recentrage (formule de `flux_decisions`)."""
    return np.floor((u - cfg.duree_s + 1e-6) / cfg.maj_ref_s) * cfg.maj_ref_s


def capturer_references(ses, covs, fins, cfg):
    """`bu.flux_decisions` appelée TELLE QUELLE, en notant au passage chaque moyenne de référence qu'elle calcule."""
    refs, vraie = [], bu.compute_reference_matrix

    def notee(c):
        r = vraie(c)
        refs.append(r)
        return r

    bu.compute_reference_matrix = notee
    try:
        flux = bu.flux_decisions(ses, covs, fins, cfg)
    finally:
        bu.compute_reference_matrix = vraie
    if len(refs) != len(np.unique(blocs_reference(flux["u"], cfg))):
        raise RuntimeError("nombre de références notées différent du nombre de blocs")
    return flux, np.stack(refs)


def recentrer_par_blocs(brut, u, refs, cfg):
    """Refait les matrices recentrées à partir des brutes et des références : mêmes opérations, donc mêmes nombres."""
    blocs = blocs_reference(u, cfg)
    sortie = np.empty_like(brut)
    for t, ref in zip(np.unique(blocs), refs):
        ici = blocs == t
        sortie[ici] = apply_euclidean_alignment(brut[ici], ref)
    return sortie


def construire_matrices(cal, evp, cfg):
    """Tout ce qui ne dépend pas du détecteur. Même enchaînement que `decoder_sujet` du banc 13."""
    t0 = time.time()
    ses = b13.session_calibration(cal, cfg)
    covs_c, fins_c = bu.cov_flux(ses, cfg)
    f_cal, refs_c = capturer_references(ses, covs_c, fins_c, cfg)
    zone_brut, _ = bu.situer(f_cal, ses, cfg)
    zone_hp = b13.zone_calibration(f_cal, ses, zone_brut, cfg)
    prep = b13.preparer_leger(ses, covs_c, cfg)
    mat = {"classes": tuple(cal["classes"]), "coupe_s": float(ses["runs"][1]["debut_s"]), "t_s": ses["t_s"], "essai_run": ses["run"],
           "classe": ses["classe"], "y": prep["y"], "ref_tout": prep["ref_tout"], "avant_brut": prep["t"][cfg.t_avant],
           "actif_brut": prep["t"][cfg.t_ref], "cal_u": f_cal["u"], "cal_run": f_cal["run"], "cal_brut": f_cal["brut"],
           "cal_cov": f_cal["cov"], "cal_refs": refs_c, "zone_brut": zone_brut, "zone_hp": zone_hp,
           "periode_cal": bu.periode_notee(f_cal, ses, cfg)[0]}
    del ses, covs_c
    ses_ev = b13.session_signal_evaluation(evp["x"], evp["sf"], cfg)
    covs_e, fins_e = bu.cov_flux(ses_ev, cfg)
    f_ev, refs_e = capturer_references(ses_ev, covs_e, fins_e, cfg)
    grille = b13.grille_decisions(b13.longueurs(ses_ev), cfg)
    mat.update({"ev_u": f_ev["u"], "ev_run": f_ev["run"], "ev_brut": f_ev["brut"], "ev_cov": f_ev["cov"], "ev_refs": refs_e,
                "futur": float(bu.controle_futur(ses_ev, f_ev, cfg)),
                "ecart_grille": float(max(np.abs(f_ev["u"] - grille["u"]).max() if len(grille["u"]) == len(f_ev["u"]) else np.inf,
                                          np.abs(f_ev["run"] - grille["run"]).max() if len(grille["run"]) == len(f_ev["run"]) else np.inf)),
                "secondes_matrices": time.time() - t0})
    return mat


# ================================================================ 2. le cache
def emballer(m):
    """Triangle supérieur si les matrices sont EXACTEMENT symétriques, sinon les matrices entières : jamais de perte."""
    if np.array_equal(m, np.swapaxes(m, 1, 2)):
        i, j = np.triu_indices(m.shape[1])
        return m[:, i, j]
    return m


def deballer(a, c):
    if a.ndim == 3:
        return a
    m = np.empty((len(a), c, c))
    i, j = np.triu_indices(c)
    m[:, i, j] = a
    m[:, j, i] = a
    return m


def empreinte_brute(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def empreintes_cache(lettre, dossier):
    """Tout ce dont les matrices dépendent : les 2 fichiers bruts et le code qui les fabrique."""
    f_cal, f_ev, _ = b13.chemins(dossier, lettre)
    code = "".join(inspect.getsource(f) for f in (blocs_reference, capturer_references, recentrer_par_blocs, construire_matrices,
                                                   emballer, deballer))
    return {"calibration": empreinte_brute(f_cal), "evaluation": empreinte_brute(f_ev),
            "bench_utils.py": b13.empreinte(bu.__file__), "riemann_utils.py": b13.empreinte(Path(bu.__file__).with_name("riemann_utils.py")),
            "banc_essai_13.py": b13.empreinte(b13.__file__), "construction": hashlib.sha256(code.encode("utf-8")).hexdigest()}


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "pyriemann": pyriemann.__version__, "mne": mne.__version__}


def fichier_cache(dossier_cache, lettre):
    return Path(dossier_cache) / f"cache_sujet{lettre}.npz"


def ecrire_cache(dossier_cache, lettre, mat, dossier):
    dossier_cache = Path(dossier_cache)
    dossier_cache.mkdir(parents=True, exist_ok=True)
    if not (dossier_cache / ".gitignore").exists():
        (dossier_cache / ".gitignore").write_text("*\n", encoding="utf-8")          # le cache ne peut pas partir dans Git par erreur
    tableaux = {k: emballer(mat[k] if mat[k].ndim == 3 else mat[k][None]) for k in MATRICES}
    tableaux.update({k: np.asarray(mat[k]).astype(str) if k in TEXTES else np.asarray(mat[k]) for k in TABLEAUX})
    meta = {"format": FORMAT_CACHE, "sujet": lettre, "classes": list(mat["classes"]), "n_canaux": int(mat["ev_brut"].shape[1]),
            "scalaires": [mat["coupe_s"], mat["futur"], mat["ecart_grille"]], "empreintes": empreintes_cache(lettre, dossier),
            "versions": versions()}
    tmp = dossier_cache / f"cache_sujet{lettre}.tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta)), **tableaux)
    os.replace(tmp, fichier_cache(dossier_cache, lettre))                           # jamais de fichier à moitié écrit
    return fichier_cache(dossier_cache, lettre)


def lire_meta(dossier_cache, lettre, dossier):
    """Vérifie que le cache existe et correspond aux fichiers bruts et au code d'aujourd'hui. Retourne sa fiche."""
    f = fichier_cache(dossier_cache, lettre)
    if not f.exists():
        raise b13.ErreurLecture(f"cache absent : {f}")
    try:
        with np.load(f, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
        raise b13.ErreurLecture(f"cache illisible ou abîmé : {f} ({type(e).__name__})")
    if meta.get("format") != FORMAT_CACHE or meta.get("sujet") != lettre:
        raise b13.ErreurLecture(f"cache d'un autre format ou d'un autre sujet : {f}")
    attendu = empreintes_cache(lettre, dossier)
    diff = [k for k in attendu if meta["empreintes"].get(k) != attendu[k]]
    if diff:
        raise b13.ErreurLecture(f"cache périmé : {', '.join(diff)} a changé depuis son écriture (relancer --sujets)")
    return meta


def lire_cache(dossier_cache, lettre, dossier, cfg):
    meta = lire_meta(dossier_cache, lettre, dossier)
    try:
        with np.load(fichier_cache(dossier_cache, lettre), allow_pickle=False) as z:
            tableaux = {k: z[k] for k in MATRICES + TABLEAUX}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
        raise b13.ErreurLecture(f"cache abîmé : sujet {lettre} ({type(e).__name__} : {e})")
    mat = {k: deballer(tableaux[k], meta["n_canaux"]) for k in MATRICES}
    mat["ref_tout"] = mat["ref_tout"][0]
    mat.update({k: tableaux[k].astype(object) if k in TEXTES else tableaux[k] for k in TABLEAUX})
    mat["classes"] = tuple(meta["classes"])
    mat["coupe_s"], mat["futur"], mat["ecart_grille"] = meta["scalaires"]
    mat["cal_cov"] = recentrer_par_blocs(mat["cal_brut"], mat["cal_u"], mat["cal_refs"], cfg)
    mat["ev_cov"] = recentrer_par_blocs(mat["ev_brut"], mat["ev_u"], mat["ev_refs"], cfg)
    mat["secondes_matrices"] = 0.0
    return mat


def matrices_differentes(a, b):
    """Noms des tableaux qui diffèrent. Les tableaux RANGÉS doivent être identiques au bit près ; les matrices recentrées sont
    REFAITES à la lecture : on tolère 1e-12, au cas où la machine arrondirait autrement le dernier chiffre."""
    diff = [k for k in MATRICES + TABLEAUX if not np.array_equal(np.asarray(a[k]), np.asarray(b[k]))]
    diff += [k for k in ("cal_cov", "ev_cov") if a[k].shape != b[k].shape or not np.abs(a[k] - b[k]).max() <= 1e-12]
    return diff + [k for k in ("classes", "coupe_s", "futur", "ecart_grille") if a[k] != b[k]]


def ranger(dossier_cache, lettre, mat, dossier, cfg):
    """Écrit le cache, le relit aussitôt et compare. Un échec ici n'arrête JAMAIS le banc : le verdict vient des matrices en mémoire."""
    try:
        f = ecrire_cache(dossier_cache, lettre, mat, dossier)
        relu = lire_cache(dossier_cache, lettre, dossier, cfg)
        diff = matrices_differentes(mat, relu)
        if diff:
            f.unlink()
            return f"  sujet {lettre} : CACHE NON FIABLE, supprimé (différent à la relecture : {diff}). Sans effet sur le verdict."
        ecart = max(float(np.abs(mat[k] - relu[k]).max()) for k in ("cal_cov", "ev_cov"))
        return f"  sujet {lettre} : {f} relu et comparé ({f.stat().st_size / 1e6:.0f} Mo ; écart sur les matrices refaites {ecart:.1e})"
    except (OSError, MemoryError, ValueError, b13.ErreurLecture) as e:
        with contextlib.suppress(OSError):
            (Path(dossier_cache) / f"cache_sujet{lettre}.tmp.npz").unlink()
        return f"  sujet {lettre} : CACHE NON ÉCRIT ({type(e).__name__} : {e}). Sans effet sur le verdict."


# ================================================================ 3. LA SEULE CHOSE QUI CHANGE : les fenêtres de pause
def choisir_pauses(u, run, zone, t_s, n_avant, coupe_s, cfg):
    """Décisions des pauses de calibration dont la fenêtre devient un exemple « rien ». Règles fixées par le protocole :
    zone `pause` (définition figée du banc 13 : `zone_calibration`) ; aucun recouvrement avec une fenêtre « avant la flèche » ; à 2 s au moins de la coupure des 2 runs ; fenêtres
    sans recouvrement entre elles ; MÊME part (par rapport aux exemples « avant ») dans les 2 runs, au plus 100 % ; si un run en a
    trop, prélèvement à intervalles réguliers (aucun tirage)."""
    d = cfg.duree_s
    eligibles = []
    for r in (0, 1):
        cand = np.flatnonzero((run == r) & (zone == "pause"))
        neuf = np.array([bool(np.all(np.abs(t_s - x) >= d - 1e-6)) for x in u[cand]], bool)
        loin = (u[cand] <= coupe_s - GARDE_S + 1e-6) | (u[cand] - d >= coupe_s + GARDE_S - 1e-6)
        retenus, dernier = [], -np.inf
        for i in cand[neuf & loin]:
            if u[i] >= dernier + d - 1e-6:
                retenus.append(i)
                dernier = u[i]
        eligibles.append(np.array(retenus, int))
    part = min(1.0, min(len(e) / n for e, n in zip(eligibles, n_avant)))
    choisis = []
    for e, n in zip(eligibles, n_avant):
        k = int(np.floor(part * n + 1e-9))
        choisis.append(e if k >= len(e) else e[np.round(np.linspace(0, len(e) - 1, k)).astype(int)])
    return {"idx": np.concatenate(choisis), "run": np.concatenate([np.full(len(c), r) for r, c in enumerate(choisis)]),
            "eligibles": [len(e) for e in eligibles], "gardees": [len(c) for c in choisis], "n_avant": list(n_avant)}


def fuites(u_ex, run_ex, u, run, duree):
    """Contrôle paire par paire, indépendant du choix : le modèle qui note le run k apprend sur les exemples d'étiquette de run != k ;
    aucun d'eux ne doit être à moins de GARDE_S d'une décision du run k. Retourne (nombre d'exemples en faute, plus petit écart)."""
    fautes, plus_petit = 0, np.inf
    for k in (0, 1):
        fin_a, fin_d = u_ex[run_ex != k], u[run == k]
        if not len(fin_a) or not len(fin_d):
            continue
        ecart = np.maximum((fin_a - duree)[:, None] - fin_d[None, :], (fin_d - duree)[None, :] - fin_a[:, None])   # < 0 : recouvrement
        mini = ecart.min(axis=1)
        fautes += int((mini < GARDE_S - 1e-6).sum())
        plus_petit = min(plus_petit, float(mini.min()))
    return fautes, plus_petit


# ================================================================ 4. détecteur, seuils, scores (lignes T et P)
def detecter(mat, cfg, variante):
    """La suite de `decoder_sujet` du banc 13, à partir des matrices. Retourne (dec, description des exemples, pauses)."""
    t0 = time.time()
    classes = mat["classes"]
    ses = {"run": mat["essai_run"], "classe": mat["classe"], "t_s": mat["t_s"]}
    prep = {"y": mat["y"], "ref_tout": mat["ref_tout"], "t": {cfg.t_avant: mat["avant_brut"], cfg.t_ref: mat["actif_brut"]}}
    f_cal = {"u": mat["cal_u"], "run": mat["cal_run"], "brut": mat["cal_brut"], "cov": mat["cal_cov"]}
    zone_brut, zone_hp, periode_cal = mat["zone_brut"], mat["zone_hp"], mat["periode_cal"]
    donnees, actif = bu.donnees_detecteurs(prep, ses, f_cal, zone_brut, cfg)
    X, y, runs = donnees["base"]
    pauses, n_base = None, len(y)
    if variante == "P":
        n_avant = [int(((runs == r) & (y == 0)).sum()) for r in (0, 1)]               # les exemples « avant » de chaque run
        pauses = choisir_pauses(mat["cal_u"], mat["cal_run"], zone_hp, mat["t_s"], n_avant, mat["coupe_s"], cfg)
        ajout = apply_euclidean_alignment(f_cal["brut"][pauses["idx"]], prep["ref_tout"])     # même référence que « avant » et « action »
        X = np.concatenate([X, ajout])
        y = np.concatenate([y, np.zeros(len(ajout), y.dtype)])
        runs = np.concatenate([runs, pauses["run"]])
    if pauses is not None:                      # ce qui est RÉELLEMENT donné à l'apprentissage : la section 0 contrôle ces tableaux-là
        pauses.update({"appris_x": X[n_base:], "appris_y": y[n_base:], "appris_run": runs[n_base:]})
    d0 = bu.detecteur(X, y)
    m_cote = bu.modele(actif, prep["y"])
    p_app = bu.scores_hors_pli((X, y, runs), f_cal)
    score_cal = bu.lisser(p_app, f_cal["run"], 1)
    seuil_r1 = bu.choisir_seuil(score_cal, f_cal, zone_brut, periode_cal, cfg)
    seuil_hp = bu.choisir_seuil(score_cal, f_cal, zone_hp, periode_cal, cfg)
    tirs, comptable = bu.declencher(score_cal, seuil_r1, f_cal["run"], f_cal["u"], zone_brut, cfg)
    tirs_hp, comptable_hp = bu.declencher(score_cal, seuil_hp, f_cal["run"], f_cal["u"], zone_hp, cfg)
    sel = periode_cal & np.isin(zone_brut, ("mains", "repos"))
    mn = lambda masque: float(masque.sum() * cfg.pas_s / 60)
    repos_brut, repos_hp = (zone_brut == "repos") & periode_cal, (zone_hp == "repos") & periode_cal
    dec = {"classes": classes, "seuil_r1": float(seuil_r1), "seuil_r1hp": float(seuil_hp),
           "fa_cal": float(bu.fausses_par_minute(tirs, comptable, zone_brut, periode_cal, cfg)),
           "fa_cal_hp": float(bu.fausses_par_minute(tirs_hp, comptable_hp, zone_hp, periode_cal, cfg)),
           "auc_cal": float(roc_auc_score(zone_brut[sel] == "mains", p_app[sel])),
           "repos_cal_min": mn(repos_brut), "repos_cal_hp_min": mn(repos_hp),
           "repos_cal_compte_min": mn(comptable & repos_brut),
           "repos_cal_compte_pauses_min": mn(comptable & repos_brut & (zone_hp == "pause")),
           "repos_cal_compte_hp_min": mn(comptable_hp & repos_hp),
           "n_essais_cal": len(mat["t_s"]), "score_cal": score_cal,
           "u": mat["ev_u"], "run": mat["ev_run"], "p_det": d0.predict_proba(mat["ev_cov"])[:, 1],
           "p1": b13.proba_classe(m_cote, mat["ev_cov"], classes[1]), "futur": mat["futur"], "ecart_grille": mat["ecart_grille"]}
    dec["secondes"] = mat["secondes_matrices"] + time.time() - t0
    exemples = {"n_rien": int((y == 0).sum()), "n_action": int((y == 1).sum()), "n_pauses": 0 if pauses is None else len(pauses["idx"])}
    return dec, exemples, pauses


def traiter(mat, evp, cfg):
    """Les deux lignes d'un sujet : {variante: {dec, lignes, extra, ctx, pauses}}."""
    out = {}
    for v in VARIANTES:
        dec, exemples, pauses = detecter(mat, cfg, v)
        lignes, extra, ctx = b13.noter_sujet(dec, evp["lab"], evp["sf"], cfg)
        extra.update({k: dec[k] for k in CLES_DECODAGE})
        extra.update(exemples)
        out[v] = {"dec": dec, "lignes": lignes, "extra": extra, "ctx": ctx, "pauses": pauses}
    return out


# ================================================================ 5. référence (CSV du banc 13) et section 0
def lire_reference(chemin):
    df = pd.read_csv(chemin)
    return {(str(r.sujet), str(r.ligne), str(r.mesure)): float(r.valeur) for r in df.itertuples()}


def valeurs(lignes, extra):
    v = {(ligne, k): float(x) for ligne, mesures in lignes.items() for k, x in mesures.items()}
    v.update({("info", k): float(x) for k, x in extra.items() if isinstance(x, (int, float, np.floating, np.integer, bool))})
    return v


def comparer_valeurs(attendu, obtenu, ignorer=("secondes",), tol=1e-9):
    n, ecarts = 0, []
    for cle, x in attendu.items():
        if cle[1] in ignorer:
            continue
        n += 1
        y = obtenu.get(cle)
        if y is None or not (abs(x - y) <= tol or (np.isnan(x) and np.isnan(y))):
            ecarts.append((cle, x, y))
    return n, ecarts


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
        lu = "C2 justes au banc 13 : " + ", ".join(f"{s} {v:.2f}" for s, v in zip(b13.SUJETS, c2)) + f" (moyenne {np.mean(c2):.2f})"
    except (KeyError, AttributeError, ValueError) as e:
        ok, lu = False, f"illisible ({type(e).__name__} : {e})"
    c.append(("référence banc 13 = CSV de l'audit", OK if ok else NON_VERIFIE, lu))
    return c


def controles_sujet(s, mat, out, ref, cfg):
    """Étape B d'un sujet, calculée pendant que ses matrices sont en mémoire."""
    c = []
    add = lambda nom, ok, det: c.append((f"sujet {s} : {nom}", OK if ok else ECHEC, det))
    T, P = out["T"], out["P"]
    e, cible = T["extra"], bu.REGLAGES.cible_fa + b13.TOLERANCE_FA_CAL
    add("causalité du flux d'évaluation", e["futur"] < 1e-8, f"écart {e['futur']:.1e} (< 1e-8)")
    add("grille des décisions = grille nominale", e["ecart_grille"] == 0, f"écart {e['ecart_grille']:.1e}")
    add(f"repos de calibration >= {b13.REPOS_CAL_MIN} min", e["repos_cal_min"] >= b13.REPOS_CAL_MIN, f"{e['repos_cal_min']:.1f} min")
    for v in VARIANTES:
        x, lignes = out[v]["extra"], out[v]["lignes"]
        add(f"{v} : fausses/min du seuil sur le repos de calibration", x["fa_cal"] <= cible, f"{x['fa_cal']:.2f} (<= {cible:.2f})")
        add(f"{v} : chaque décision dans exactement une zone, hasard à décalage 0 = mesure directe",
            x["zones_ok"] and abs(lignes["R1"]["controle_hasard_zero"]) < 1e-9, f"écart hasard {lignes['R1']['controle_hasard_zero']:.1e}")
        add(f"{v} : C2 respecte son budget de 2,0 fausses/min", lignes["C2"]["fausses_min"] <= 2.0 + 1e-9, f"{lignes['C2']['fausses_min']:.3f}")
    n, ecarts = comparer_valeurs({(l, m): v for (suj, l, m), v in ref.items() if suj == s}, valeurs(T["lignes"], T["extra"]))
    add("CONTRÔLE : la ligne T redonne le banc 13", n > 0 and not ecarts,
        f"{n} valeurs égales à 1e-9 près" if not ecarts else f"{len(ecarts)} écart(s) sur {n} : {ecarts[:3]}")
    n, ecarts = comparer_valeurs({("info", k): ref.get((s, "info", k), np.inf) for k in INVARIANTS}, valeurs(P["lignes"], P["extra"]))
    add("P : zones, imageries, repos et côté bien lu identiques au banc 13", not ecarts,
        f"{n} grandeurs indépendantes du détecteur" if not ecarts else f"{len(ecarts)} écart(s) : {ecarts[:3]}")
    add("P : modèle de côté inchangé", np.array_equal(T["dec"]["p1"], P["dec"]["p1"]), "probabilités de côté identiques à celles de T")
    et, ep = T["extra"], P["extra"]
    add("exemples d'apprentissage : T = « avant » + « action » ; P = les mêmes + les pauses",
        et["n_pauses"] == 0 and et["n_rien"] == et["n_action"] == ep["n_action"] and ep["n_rien"] == et["n_rien"] + ep["n_pauses"],
        f"T : {et['n_rien']} « rien » / {et['n_action']} « action » ; P : {ep['n_rien']} / {ep['n_action']} (dont {ep['n_pauses']} de pause)")

    p, d = P["pauses"], cfg.duree_s
    u = mat["cal_u"][p["idx"]]
    k0, k1, a0, a1 = *p["gardees"], *p["n_avant"]
    add("pauses : présentes dans les 2 runs, au plus autant que « avant », même part dans les 2 runs",
        0 < k0 <= a0 and 0 < k1 <= a1 and abs(k0 / a0 - k1 / a1) < 1 / min(a0, a1),
        f"éligibles {p['eligibles'][0]} / {p['eligibles'][1]}, gardées {k0} / {k1} pour {a0} / {a1} « avant »")
    touche = [(x, t) for x in u for t in mat["t_s"]
              if (x - d < t - 1e-6 and x > t - d + 1e-6) or (x - d < t + cfg.imagerie_s - 1e-6 and x > t + 1e-6)]
    add("pauses : aucune fenêtre ne touche une fenêtre « avant » ni une imagerie", not touche, f"{len(touche)} recouvrement(s)")
    proche = int((~((u <= mat["coupe_s"] - GARDE_S + 1e-6) | (u - d >= mat["coupe_s"] + GARDE_S - 1e-6))).sum())
    add(f"pauses : à {GARDE_S:g} s au moins de la coupure des 2 runs", proche == 0, f"{proche} fenêtre(s) trop proche(s)")
    hors = int((mat["zone_hp"][p["idx"]] != "pause").sum())
    add("pauses : toutes les fenêtres sont dans une pause (définition du banc 13)", hors == 0, f"{len(u)} fenêtres, {hors} hors pause")
    vals, vecs = np.linalg.eigh(mat["ref_tout"])
    w = (vecs / np.sqrt(vals)) @ vecs.T                                          # recalcul à part de la référence de calibration
    attendu = w @ mat["cal_brut"][p["idx"]] @ w
    ok = p["appris_x"].shape == attendu.shape and bool((p["appris_y"] == 0).all())
    ecart = float(np.abs(p["appris_x"] - attendu).max() / np.abs(attendu).max()) if ok else np.inf
    add("pauses : les exemples appris sont bien ces fenêtres, étiquetées « rien », sur la référence de calibration", ecart < 1e-6,
        f"{len(p['appris_x'])} exemples, écart relatif {ecart:.1e}")
    add("pauses : le run donné à l'apprentissage hors pli est celui de chaque fenêtre",
        np.array_equal(p["appris_run"], mat["cal_run"][p["idx"]]), f"{len(p['appris_run'])} fenêtres")
    dp = float(np.abs(T["dec"]["p_det"] - P["dec"]["p_det"]).max())
    dc = float(np.nanmax(np.abs(T["dec"]["score_cal"] - P["dec"]["score_cal"])))
    add("P : le détecteur final ET les scores hors pli tiennent compte des pauses", dp > 1e-6 and dc > 1e-6,
        f"écart maximal avec T : évaluation {dp:.2f}, calibration {dc:.2f}")
    fautes, mini = fuites(u, p["appris_run"], mat["cal_u"], mat["cal_run"], d)
    add("FUITE : aucune fenêtre apprise à moins de 2 s d'une décision notée par le même modèle (paire par paire)",
        fautes == 0, f"{fautes} fenêtre(s) en faute ; plus petit écart {mini:.2f} s")
    return c


def controle_signe_global(extra, lettres):
    n = sum(extra["T"][s]["signe_pct"] >= 50 for s in lettres)
    return ("signe des classes : côté bien lu >= 50 % pour >= 3 sujets sur 4", OK if n >= 3 else ECHEC,
            ", ".join(f"{s} {extra['T'][s]['signe_pct']:.1f} %" for s in lettres))


# ================================================================ 6. critère et affichage
def verdict_15(c2_p, c2_13):
    """(réussi, moyenne de P, nombre de sujets en hausse STRICTE). Critère figé."""
    c2_p, c2_13 = np.asarray(c2_p, float), np.asarray(c2_13, float)
    moyenne, hausses = float(c2_p.mean()), int((c2_p > c2_13 + 1e-9).sum())
    return bool(moyenne >= CIBLE_C2 - 1e-9 and hausses >= MIN_HAUSSES), moyenne, hausses


def comparaison(res, extra, ref, lettres):
    """[(grandeur, valeurs T = banc 13, valeurs P, décimales)] sujet par sujet. Le banc 13 est relu dans son CSV."""
    old = lambda l, m: [ref[(s, l, m)] for s in lettres]
    new = lambda l, m: [extra["P"][s][m] if l == "info" else res["P"][s][l][m] for s in lettres]
    div = lambda a, b, f=1.0: [f * x / y if y else np.nan for x, y in zip(a, b)]
    return [("C2 justes % (JUGÉ)", old("C2", "justes"), new("C2", "justes"), 1),
            ("C2 hasard %", old("C2", "hasard"), new("C2", "hasard"), 1),
            ("C2 détection %", old("C2", "detection"), new("C2", "detection"), 1),
            ("C2 côté juste si détecté", div(old("C2", "justes"), old("C2", "detection"), 100), div(new("C2", "justes"), new("C2", "detection"), 100), 0),
            ("AUC détecteur calib.", old("info", "auc_cal"), new("info", "auc_cal"), 3),
            ("AUC détecteur éval.", old("info", "auc_eval"), new("info", "auc_eval"), 3),
            ("R1 justes %", old("R1", "justes"), new("R1", "justes"), 1),
            ("R1 fausses/min", old("R1", "fausses_min"), new("R1", "fausses_min"), 2),
            ("fausses éval. / calib.", div(old("R1", "fausses_min"), old("info", "fa_cal")), div(new("R1", "fausses_min"), new("info", "fa_cal")), 2),
            ("seuil R1", old("R1", "seuil"), new("R1", "seuil"), 3)]


def afficher_comparaison(t, lettres):
    print("\n--- Écarts appariés : T (= banc 13) -> P (avec les pauses) ; dernière colonne : écart moyen (P - T) ---")
    print(f"{'grandeur':<26}" + "".join(f"{s:>15}" for s in lettres) + f"{'moyenne':>17}{'écart':>9}")
    for nom, a, b, n in t:
        cases = [f"{x:.{n}f}->{y:.{n}f}" for x, y in zip(a, b)]
        moy = f"{np.mean(a):.{n}f}->{np.mean(b):.{n}f}"
        print(f"{nom:<26}" + "".join(f"{c:>15}" for c in cases) + f"{moy:>17}{np.mean(b) - np.mean(a):>+9.{n}f}")


def afficher_courbes(res, lettres):
    print("\n--- Courbe après coup, moyenne des sujets : fausses/min obtenues | justes % ---")
    for v in VARIANTES:
        points = [(b, np.mean([res[v][s][f"C{b:g}"]["fausses_min"] for s in lettres]), np.mean([res[v][s][f"C{b:g}"]["justes"] for s in lettres]))
                  for b in b13.BUDGETS_APRES_COUP]
        print(f"  {v} : " + "   ".join(f"<= {b:g} : {fa:.2f} | {j:.1f}" for b, fa, j in points))


def afficher_pauses(extra, pauses, lettres):
    print("\n--- Fenêtres de pause ajoutées à « rien » (run 1 / run 2) ---")
    for s in lettres:
        p, e = pauses[s], extra["P"][s]
        parts = [100 * k / (k + a) for k, a in zip(p["gardees"], p["n_avant"])]
        print(f"  {s} : éligibles {p['eligibles'][0]} / {p['eligibles'][1]}, gardées {p['gardees'][0]} / {p['gardees'][1]} ; part des pauses dans « rien » : "
              f"modèles hors pli {parts[0]:.1f} % / {parts[1]:.1f} %, modèle final {100 * e['n_pauses'] / e['n_rien']:.1f} %")


def afficher_details(res, extra, lettres):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        b13.afficher_details(res, extra, lettres)
    print(tampon.getvalue().replace(ENTETE_FAUX, ENTETE_JUSTE), end="")


def afficher_verdict(res, extra, t, lettres):
    par_nom = {nom: (a, b) for nom, a, b, _ in t}
    c2_13, c2_p = par_nom["C2 justes % (JUGÉ)"]
    reussi, moyenne, hausses = verdict_15(c2_p, c2_13)
    print(f"\n=== VERDICT 15 (critère figé) : {'RÉUSSI' if reussi else 'NON RÉUSSI'} ===")
    print(f"  C2 justes moyen : {moyenne:.2f} % (exigé >= {CIBLE_C2:.0f} ; banc 13 : {np.mean(c2_13):.2f}) -> {'oui' if moyenne >= CIBLE_C2 - 1e-9 else 'non'}")
    print(f"  sujets en hausse sur C2 : {hausses}/{len(lettres)} (exigé >= {MIN_HAUSSES}) -> {'oui' if hausses >= MIN_HAUSSES else 'non'}")
    fa, ju = [res["P"][s]["R1"]["fausses_min"] for s in lettres], [res["P"][s]["R1"]["justes"] for s in lettres]
    reserve = b13.reserves(extra["P"], lettres)
    print(f"R1 de P à côté (échelle figée du banc 13 ; ne change pas le verdict 15) : {b13.verdict(fa, ju)}{' — AVEC RÉSERVE ' + str(reserve) if reserve else ''}")
    print(f"  fausses/min : moyenne {np.mean(fa):.4f} ({', '.join(f'{s} {v:.4f}' for s, v in zip(lettres, fa))}) ; "
          f"sujets <= {b13.CIBLE_TIENT} : {sum(v <= b13.CIBLE_TIENT + 1e-9 for v in fa)}/{len(fa)} ; justes moyens {np.mean(ju):.2f} %")
    print("L'AUC de calibration de P ne juge rien (les pauses sont apprises). Exploratoire : le jeu 1 a déjà été vu deux fois ; "
          "aucune adoption sans une validation sur un jeu jamais vu.")


def ecrire_csv(res, extra, lettres, sortie):
    rows = [(s, v, ligne, k, x) for s in lettres for v in VARIANTES for (ligne, k), x in valeurs(res[v][s], extra[v][s]).items()]
    fichier = Path(sortie) / NOM_CSV
    pd.DataFrame(rows, columns=["sujet", "variante", "ligne", "mesure", "valeur"]).to_csv(fichier, index=False)
    return fichier


# ================================================================ 7. mode --sujets / --rejouer
def sujets(dossier, sortie, lettres, reference=REFERENCE, cache=CACHE, depuis_cache=False, n_canaux=b13.N_CANAUX,
           empreinte_ref=EMPREINTE_REFERENCE):
    t0 = time.time()
    if Path(sortie).resolve() == Path(reference).resolve().parent:
        print("La sortie du banc 15 ne doit pas être le dossier de la référence (banc 13). Rien n'a été fait.")
        return 1
    print(f"=== 0. CONTRÔLES (étape A : code, référence, fichiers{', cache' if depuis_cache else ''}) ===")
    controles, charges = controles_code(reference, empreinte_ref), {}
    for s in lettres:
        try:
            charges[s] = b13.charger_sujet(s, dossier)
            cal, evp = charges[s]
            controles += b13.controles_donnees(s, cal, evp, b13.cfg_sujet(cal["classes"]), n_canaux)
            if depuis_cache:
                meta = lire_meta(cache, s, dossier)
                autres = {k: (v, versions()[k]) for k, v in meta["versions"].items() if versions()[k] != v}
                controles.append((f"sujet {s} : cache conforme aux fichiers bruts et au code", OK,
                                  "empreintes identiques" + (f" ; versions différentes (information) : {autres}" if autres else "")))
        except b13.ErreurLecture as e:
            controles.append((f"sujet {s} : fichiers", ECHEC, str(e)))
    controles.append(("couverture : 4 sujets sur 4 lus", OK if len(charges) == len(b13.SUJETS) == len(lettres) else ECHEC,
                      f"{len(charges)} lus sur {len(b13.SUJETS)} attendus"))
    b13.afficher_controles(controles)
    if any(st != OK for _, st, _ in controles):
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape A). Rien n'a été décodé. Envoyer cet affichage.")
        return 1

    print(f"\n=== 1. {'RELECTURE DU CACHE' if depuis_cache else 'DÉCODAGE'} ET NOTATION (aucune étiquette d'évaluation n'est lue avant d'avoir calculé les matrices) ===")
    ref = lire_reference(reference)
    Path(sortie).mkdir(parents=True, exist_ok=True)
    res, extra = {v: {} for v in VARIANTES}, {v: {} for v in VARIANTES}
    pauses, ctl, etat_cache = {}, [], []
    for s in lettres:
        cal, evp = charges.pop(s)
        cfg = b13.cfg_sujet(cal["classes"])
        if depuis_cache:
            try:
                mat = lire_cache(cache, s, dossier, cfg)
            except b13.ErreurLecture as e:
                print(f"\nAUCUN VERDICT : {e}")
                return 1
        else:
            mat = construire_matrices(cal, evp, cfg)
            etat_cache.append(ranger(cache, s, mat, dossier, cfg))
        out = traiter(mat, evp, cfg)
        for v in VARIANTES:
            res[v][s], extra[v][s] = out[v]["lignes"], out[v]["extra"]
        pauses[s] = out["P"]["pauses"]
        ctl += controles_sujet(s, mat, out, ref, cfg)
        ctx = out["T"]["ctx"]
        np.savez_compressed(Path(sortie) / f"flux15_sujet{s}.npz", u=mat["ev_u"], p_det_T=out["T"]["dec"]["p_det"],
                            p_det_P=out["P"]["dec"]["p_det"], p1=out["P"]["dec"]["p1"], zone=ctx["zone"].astype(str), essai=ctx["essai"],
                            periode=ctx["periode"], est_note=ctx["est_note"], tirs_r1_T=out["T"]["ctx"]["tirs_r1"],
                            tirs_r1_P=out["P"]["ctx"]["tirs_r1"], cal_u=mat["cal_u"], cal_run=mat["cal_run"],
                            cal_zone=np.asarray(mat["zone_brut"]).astype(str), cal_score_T=out["T"]["dec"]["score_cal"],
                            cal_score_P=out["P"]["dec"]["score_cal"], pause_u=mat["cal_u"][pauses[s]["idx"]], pause_run=pauses[s]["run"])
        print(f"  sujet {s} : {extra['P'][s]['n_imageries']} imageries d'évaluation, {extra['P'][s]['n_pauses']} fenêtres de pause ; seuil R1 T "
              f"{out['T']['dec']['seuil_r1']:.3f} -> P {out['P']['dec']['seuil_r1']:.3f} ; {(out['T']['dec']['secondes'] + out['P']['dec']['secondes'] - mat['secondes_matrices']) / 60:.1f} min",
              flush=True)
        del mat, out, ctx, cal, evp

    print("\n=== 0. CONTRÔLES (étape B : calculés) ===")
    ctl.append(controle_signe_global(extra, lettres))
    b13.afficher_controles(ctl)
    verdict_ok = all(st == OK for _, st, _ in ctl)
    if not verdict_ok:
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape B). Résultats écrits pour audit seulement.")

    fichier = ecrire_csv(res, extra, lettres, sortie)
    afficher_pauses(extra, pauses, lettres)
    print("\n========== Ligne P (avec les pauses) ==========")
    b13.tableau(res["P"], extra["P"], lettres)
    afficher_details(res["P"], extra["P"], lettres)
    t = comparaison(res, extra, ref, lettres)
    afficher_comparaison(t, lettres)
    afficher_courbes(res, lettres)
    if etat_cache:
        print("\n--- Cache pour les bancs suivants ---")
        print("\n".join(etat_cache))
    print(f"\nCSV : {fichier}  ({(time.time() - t0) / 60:.1f} min au total)")
    if not verdict_ok:
        return 2
    afficher_verdict(res, extra, t, lettres)
    return 0


# ================================================================ 8. mode --autotest (simulation)
def muet(f, *args, **kw):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        retour = f(*args, **kw)
    return retour, tampon.getvalue()


def scene_a_la_main(cfg):
    """Calibration miniature dont on connaît la réponse : une pause de 30 s par run, coupure à 76 s, une décision toutes les 0,5 s."""
    t_s = np.array([10, 18, 26, 56, 64, 86, 94, 124], float)
    essai_run = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    coupe = 76.0
    u = np.r_[np.arange(2.0, coupe + 0.01, 0.5), np.arange(coupe + 2.0, 140.01, 0.5)]
    run = (u > coupe).astype(int)
    ses = {"run": essai_run, "t_s": t_s, "classe": np.array(["left"] * 8),
           "runs": [{"sf": 100, "debut_s": 0.0, "n": int(coupe * 100)}, {"sf": 100, "debut_s": coupe, "n": int((140 - coupe) * 100)}]}
    zone, _ = bu.situer({"u": u, "run": run}, ses, cfg)
    return u, run, b13.zone_calibration({"u": u, "run": run}, ses, zone, cfg), t_s, coupe


def test_pauses(T):
    print("\n--- 1. choix des fenêtres de pause (scène à la main, réponse connue) ---")
    cfg = b13.cfg_sujet(("left", "foot"))
    u, run, zone, t_s, coupe = scene_a_la_main(cfg)
    attendu0 = [2, 4, 6, 8] + list(np.arange(32.5, 52.6, 2))                         # 70,5 et 72,5 : repos, mais pas une pause
    attendu1 = [80, 82, 84] + list(np.arange(100.5, 120.6, 2)) + list(np.arange(130.5, 138.6, 2))
    p = choisir_pauses(u, run, zone, t_s, [100, 100], coupe, cfg)
    g0, g1 = u[p["idx"][p["run"] == 0]], u[p["idx"][p["run"] == 1]]
    T.verifier("fenêtres éligibles exactes (pauses seulement, hors « avant », hors coupure, sans recouvrement)",
               p["eligibles"] == [15, 19] and g0.tolist() == attendu0,
               f"éligibles {p['eligibles']}")
    T.verifier("même part dans les 2 runs : le run le plus riche est ramené au même nombre, à intervalles réguliers, sans tirage",
               p["gardees"] == [15, 15] and set(g1) <= set(attendu1) and g1[0] == attendu1[0] and g1[-1] == attendu1[-1], f"gardées {p['gardees']}")
    p = choisir_pauses(u, run, zone, t_s, [5, 3], coupe, cfg)
    T.verifier("plafond : jamais plus de fenêtres que d'exemples « avant » (100 % dans chaque run)", p["gardees"] == [5, 3], f"gardées {p['gardees']}")
    p = choisir_pauses(u, run, zone, t_s, [100, 100], coupe, cfg)
    x = u[p["idx"]]
    T.verifier("bonne sélection -> contrôle de fuite propre, écart >= 2 s", fuites(x, p["run"], u, run, 2.0)[0] == 0,
               f"plus petit écart {fuites(x, p['run'], u, run, 2.0)[1]:.2f} s")
    faux = p["run"].copy()
    faux[0] = 1
    T.verifier("fuite glissée exprès (une fenêtre du run 1 étiquetée run 2) -> détectée", fuites(x, faux, u, run, 2.0)[0] == 1)
    T.verifier("fuite glissée exprès (fenêtre collée à la coupure) -> détectée", fuites(np.r_[x, coupe - 0.5], np.r_[p["run"], 0], u, run, 2.0)[0] == 1)


def test_cache_matrices(T):
    print("\n--- 2. rangement des matrices sans perte (59 canaux) ---")
    rng = np.random.default_rng(5)
    a = rng.standard_normal((40, 59, 80))
    sym = np.stack([x @ x.T / 80 for x in a])
    sym = (sym + np.swapaxes(sym, 1, 2)) / 2
    non = sym.copy()
    non[:, 3, 7] += 1e-15
    r = emballer(sym)
    refs = non[:4] + np.eye(59)
    u = np.arange(2.0, 22.0, 0.5)
    cfg = bu.REGLAGES
    direct = recentrer_par_blocs(sym, u, refs, cfg)
    depuis = recentrer_par_blocs(deballer(r, 59), u, np.stack([x.copy() for x in refs]), cfg)
    T.verifier("59 canaux : matrices recentrées refaites depuis le rangement = mêmes nombres", len(np.unique(blocs_reference(u, cfg))) == 2
               and np.array_equal(direct, depuis), f"écart maximal {np.abs(direct - depuis).max():.1e}")
    T.verifier("exactement symétriques : triangle supérieur (1770 valeurs au lieu de 3481), relu au bit près",
               r.shape == (40, 1770) and np.array_equal(deballer(r, 59), sym), f"{r.nbytes / sym.nbytes:.0%} de la taille")
    T.verifier("pas tout à fait symétriques (1e-15) : gardées entières, relues au bit près",
               emballer(non).shape == non.shape and np.array_equal(deballer(emballer(non), 59), non))


def test_verdict(T):
    print("\n--- 3. critère figé : les bords ---")
    ref = [22.35, 39.13, 31.74, 23.48]
    for c, attendu, nom in (([40] * 4, True, "moyenne 40,00 et 4 hausses"), ([39.99] * 4, False, "moyenne 39,99"),
                            ([60, 60, 31.74, 23.48], False, "moyenne haute mais 2 hausses (égalité = pas une hausse)"),
                            ([60, 60, 60, 10], True, "3 hausses, 1 baisse"), ([30, 45, 35, 30], False, "4 hausses, moyenne 35")):
        T.verifier(f"{nom} -> {'RÉUSSI' if attendu else 'NON RÉUSSI'}", verdict_15(c, ref)[0] == attendu)


def test_bout_en_bout(T, tmp):
    print("\n--- 4. bout en bout : 4 sujets simulés à l'échelle réelle (8 canaux) ---")
    paires = {"a": ("left", "foot"), "b": ("left", "right"), "f": ("left", "foot"), "g": ("left", "right")}
    d, cache = tmp / "donnees", tmp / "cache"
    sim = {s: b13.fabriquer_sujet(10 + i, c, effet=2.0) for i, (s, c) in enumerate(paires.items())}
    for s in sim:
        b13.ecrire_fichiers(d, s, sim[s])
    print("  référence : banc 13 sur ces fichiers...", flush=True)
    code, _ = muet(b13.sujets, d, tmp / "ref", b13.SUJETS, n_canaux=8)
    ref_csv = tmp / "ref" / "resultats_banc_essai_test13.csv"
    T.verifier("référence simulée produite par le banc 13", code == 0 and ref_csv.exists())
    h = b13.empreinte(ref_csv)
    args = dict(reference=ref_csv, cache=cache, n_canaux=8, empreinte_ref=h)
    print("  banc 15 depuis les fichiers bruts...", flush=True)
    code, sortie = muet(sujets, d, tmp / "res", b13.SUJETS, **args)
    csv = tmp / "res" / NOM_CSV
    T.verifier("--sujets : code 0, section 0 entièrement OK, CSV et 4 fichiers de flux", code == 0 and "[ÉCHEC]" not in sortie and csv.exists()
               and len(list((tmp / "res").glob("flux15_sujet*.npz"))) == 4, f"code {code}")
    if code != 0:
        print(sortie)
        return
    df, ref = pd.read_csv(csv), lire_reference(ref_csv)
    g = lambda s, v, l, m: float(df[(df.sujet == s) & (df.variante == v) & (df.ligne == l) & (df.mesure == m)].valeur.iloc[0])
    bilan = [comparer_valeurs({(l, m): x for (su, l, m), x in ref.items() if su == s},
                              {(r.ligne, r.mesure): r.valeur for r in df[(df.sujet == s) & (df.variante == "T")].itertuples()}) for s in b13.SUJETS]
    T.verifier("PARITÉ de T : toutes les valeurs du banc 13 sont retrouvées (recalcul à part, depuis les deux CSV)",
               all(n > 200 and not e for n, e in bilan), ", ".join(f"{s} {n} valeurs, {len(e)} écart(s)" for s, (n, e) in zip(b13.SUJETS, bilan)))
    T.verifier("P : des fenêtres de pause sont apprises, et le détecteur en est changé",
               all(g(s, "P", "info", "n_pauses") > 50 and g(s, "P", "info", "n_rien") == g(s, "T", "info", "n_rien") + g(s, "P", "info", "n_pauses")
                   and g(s, "P", "R1", "seuil") != g(s, "T", "R1", "seuil") for s in b13.SUJETS),
               ", ".join(f"{s} +{g(s, 'P', 'info', 'n_pauses'):.0f}" for s in b13.SUJETS))
    c_p, c_13 = [g(s, "P", "C2", "justes") for s in b13.SUJETS], [ref[(s, "C2", "justes")] for s in b13.SUJETS]
    mot = "RÉUSSI" if np.mean(c_p) >= 40 and sum(x > y for x, y in zip(c_p, c_13)) >= 3 else "NON RÉUSSI"
    T.verifier("verdict affiché = critère recalculé à part depuis les CSV", f"VERDICT 15 (critère figé) : {mot} ===" in sortie
               and f"C2 justes moyen : {np.mean(c_p):.2f} %" in sortie,
               f"C2 {np.mean(c_13):.1f} -> {np.mean(c_p):.1f} : {mot}")
    T.verifier("affichage : pauses, ligne P, en-tête corrigé, écarts appariés, courbes, cache",
               all(m in sortie for m in ("Fenêtres de pause", "Ligne P", ENTETE_JUSTE, "Écarts appariés", "Courbe après coup", "relu et comparé",
                                         "R1 de P à côté")) and ENTETE_FAUX not in sortie)
    T.verifier("cache : 4 fichiers et un .gitignore qui exclut tout le dossier",
               len(list(cache.glob("cache_sujet?.npz"))) == 4 and (cache / ".gitignore").read_text(encoding="utf-8") == "*\n"
               and not list(cache.glob("*.tmp.npz")))

    print("  --rejouer (depuis le cache)...", flush=True)
    t0 = time.time()
    code, sortie = muet(sujets, d, tmp / "res" / "rejeu", b13.SUJETS, depuis_cache=True, **args)
    duree = time.time() - t0
    a, b = df[df.mesure != "secondes"].reset_index(drop=True), pd.read_csv(tmp / "res" / "rejeu" / NOM_CSV)
    b = b[b.mesure != "secondes"].reset_index(drop=True)
    T.verifier("--rejouer : code 0 et exactement les mêmes valeurs que depuis les fichiers bruts",
               code == 0 and len(a) == len(b) and (a[["sujet", "variante", "ligne", "mesure"]] == b[["sujet", "variante", "ligne", "mesure"]]).all().all()
               and float(np.nanmax(np.abs(a.valeur - b.valeur))) == 0.0, f"{len(b)} valeurs, écart maximal 0 ; {duree:.0f} s")
    cal, evp = b13.charger_sujet("b", d)
    cfg = b13.cfg_sujet(cal["classes"])
    neuf = construire_matrices(cal, evp, cfg)
    relu = lire_cache(cache, "b", d, cfg)
    diff = matrices_differentes(neuf, relu)
    exact = all(np.array_equal(neuf[k], relu[k]) for k in ("cal_cov", "ev_cov"))
    T.verifier("cache : matrices brutes et références relues au bit près, matrices recentrées refaites à l'identique", not diff and exact, str(diff))
    bouchon = tmp / "pas_un_dossier"
    bouchon.write_text("x", encoding="utf-8")
    msg = ranger(bouchon, "b", neuf, d, cfg)
    T.verifier("cache impossible à écrire -> signalé, le banc continue", "CACHE NON ÉCRIT" in msg, msg[:80])

    print("  contrôles négatifs...", flush=True)
    vrai = choisir_pauses

    def fuyant(*a, **kw):
        p = vrai(*a, **kw)
        p["run"] = 1 - p["run"]                      # chaque modèle « hors pli » apprend alors les pauses du run qu'il note
        return p

    globals()["choisir_pauses"] = fuyant
    try:
        code, sortie = muet(sujets, d, tmp / "res_fuite", b13.SUJETS, depuis_cache=True, **args)
    finally:
        globals()["choisir_pauses"] = vrai
    T.verifier("FUITE glissée exprès dans le banc entier -> contrôle en ÉCHEC, AUCUN verdict, code 2",
               code == 2 and "[ÉCHEC] sujet a : FUITE" in sortie and "VERDICT 15" not in sortie, f"code {code}")
    faux_csv = tmp / "ref_fausse.csv"
    x = pd.read_csv(ref_csv)
    x.loc[(x.sujet == "f") & (x.ligne == "C2") & (x.mesure == "justes"), "valeur"] += 0.5
    x.to_csv(faux_csv, index=False)
    code, sortie = muet(sujets, d, tmp / "res_ref", b13.SUJETS, depuis_cache=True, **dict(args, reference=faux_csv, empreinte_ref=b13.empreinte(faux_csv)))
    T.verifier("une valeur de la référence modifiée de 0,5 -> la ligne de contrôle échoue, AUCUN verdict", code == 2
               and "[ÉCHEC] sujet f : CONTRÔLE" in sortie and "[ÉCHEC] sujet a : CONTRÔLE" not in sortie, f"code {code}")
    code, sortie = muet(sujets, d, tmp / "res_h", b13.SUJETS, **dict(args, empreinte_ref="0" * 64))
    T.verifier("référence non conforme -> AUCUN verdict, code 1, rien n'est écrit", code == 1 and not (tmp / "res_h").exists())
    code, _ = muet(sujets, d, tmp / "ref", b13.SUJETS, **args)
    T.verifier("sortie = dossier de la référence -> refusé", code == 1 and b13.empreinte(ref_csv) == h)

    f = fichier_cache(cache, "b")
    bon = f.read_bytes()

    def refus(nom):
        try:
            lire_cache(cache, "b", d, cfg)
            T.verifier(nom, False)
        except b13.ErreurLecture as e:
            T.verifier(nom, True, str(e)[:90])

    abime = bytearray(bon)
    abime[len(abime) // 2] ^= 1
    f.write_bytes(bytes(abime))
    refus("cache abîmé d'un seul bit -> refusé")
    f.write_bytes(bon[:len(bon) // 2])
    refus("cache tronqué -> refusé")
    f.write_bytes(bon)
    b13.ecrire_fichiers(d, "b", b13.fabriquer_sujet(99, paires["b"], effet=2.0))
    refus("fichier brut changé depuis l'écriture du cache -> refusé")
    code, _ = muet(sujets, d, tmp / "res_vieux", b13.SUJETS, depuis_cache=True, **args)
    T.verifier("--rejouer avec un cache périmé -> AUCUN verdict, code 1", code == 1 and not (tmp / "res_vieux").exists())


def autotest():
    T = b13.Test()
    t0 = time.time()
    print("=== AUTOTEST banc 15 (simulation : aucun fichier réel lu) ===")
    T.verifier("bench_utils.py et riemann_utils.py = version validée", b13.controle_parite()[0] == OK)
    T.verifier("banc_essai_13.py = archive du verdict", b13.empreinte(b13.__file__) == EMPREINTE_BANC13)
    test_pauses(T)
    test_cache_matrices(T)
    test_verdict(T)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:      # Windows garde parfois un fichier ouvert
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
    mode.add_argument("--sujets", nargs="*", metavar="LETTRE", help="le banc depuis les fichiers bruts (défaut : a b f g) ; écrit le cache")
    mode.add_argument("--rejouer", action="store_true", help="le même banc depuis le cache")
    ap.add_argument("--dossier", default=str(b13.DOSSIER))
    ap.add_argument("--sortie", default=str(SORTIE))
    ap.add_argument("--reference", default=str(REFERENCE))
    ap.add_argument("--cache", default=str(CACHE))
    a = ap.parse_args()
    if a.autotest:
        return autotest()
    sortie = Path(a.sortie) / "rejeu" if a.rejouer else Path(a.sortie)
    lettres = tuple(a.sujets) if a.sujets else b13.SUJETS
    return sujets(a.dossier, sortie, lettres, reference=a.reference, cache=a.cache, depuis_cache=a.rejouer)


if __name__ == "__main__":
    sys.exit(main())
