"""
Banc d'essai 13 : jeu 1 de BCI IV (4 vrais sujets a, b, f, g). PROTOCOLE : claude/banc_13_protocole.md (FIGÉ le 2026-12-20,
amendé le 2026-12-22 AVANT tout décodage réel : A1 = NaN des étiquettes vraies, A2 = retrait de P2).

QUESTION (une seule) : sur un jeu INCONNU en flux continu, un seuil appris sur le repos de la calibration tient-il
(<= 2,0 fausses commandes par minute sur les périodes sans commande), et combien de commandes JUSTES reste-t-il au même seuil ?

Méthode GELÉE (aucun réglage nouveau) : tout vient de `src/bench_utils.py` (parité exacte avec les bancs 7 à 12, validée le
2026-12-20). Seuls changent la fiche de réglages (`gauche_droite` = les 2 classes du sujet, `pieds_langue = ()`) et la lecture des
données (fichiers .mat de BCI IV, 59 canaux, 100 Hz). Aucune brique n'est modifiée ici.

TROIS MODES (à lancer depuis la racine du dépôt, dans cet ordre) :
    python -m experiments.banc_essai_13 --autotest      # simulation, sans données : le script se teste lui-même
    python -m experiments.banc_essai_13 --inventaire    # lit les fichiers réels, affiche leur structure, ne décode rien
    python -m experiments.banc_essai_13 --sujets        # le banc complet : section 0, puis les lignes, puis le verdict
Aucun verdict n'est affiché tant qu'un contrôle de la section 0 n'est pas OK.

Termes. Flux continu : le décodeur tourne sans savoir quand l'imagerie commence. Période sans commande : consigne de ne rien
commander (le « repos » du concours). Étiquettes vraies : fichier qui dit, à chaque échantillon, ce que le sujet devait faire
(-1 / 0 / +1) ; elles ne servent qu'à NOTER, jamais à décoder. Inventaire : mode qui lit les fichiers sans rien décoder.
NaN (« not a number ») : case vide du fichier d'étiquettes. Plage de NaN : suite de cases vides. Les organisateurs en ont posé une
d'environ 1 seconde à chaque changement de consigne, et de longues (36 à 39 s) entre les runs : le script les range par TYPE
(consigne, stop, pause, début, fin) et refuse tout NaN d'un autre type (voir `analyser_etiquettes`).
"""
import argparse
import hashlib
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
from sklearn.metrics import roc_auc_score

from src import bench_utils as bu
from src.riemann_utils import compute_reference_matrix

# ---------------------------------------------------------------- constantes FIGÉES (protocole banc 13)
DOSSIER = Path("data/bci_iv_1")
SORTIE = Path("results/banc_13")
SUJETS = ("a", "b", "f", "g")                 # les 4 vrais sujets (c, d, e = artificiels, exclus : D2)
N_CANAUX, FS = 59, 100                        # version 100 Hz (D1), tous les canaux (D3)
LIMITE_EVALUATION = {"a": 175_914}            # échantillons à 100 Hz : règle des organisateurs (1 759 140 à 1000 Hz), amendement P5
ECHELLE_VOLT = 1e-7                           # cnt est en 0,1 µV ; MOABB (2a) fournit des volts : mêmes ordres de grandeur
NEUTRE_S = 1.0                                # 1re seconde d'une imagerie : non notée (D7) = la plage de NaN de consigne (A1)
TOLERANCE_NAN_S = 0.05                        # une plage de NaN de consigne ou de stop dure 1,00 s à 0,05 s près (A1)
NAN_LONG_S = 2.0                              # plage de NaN plus longue (après une imagerie, avant un 0) : pause (A1)
PAUSE_S = 8.5                                 # suite de zéros plus longue (NaN exclus) : pause (D6) = 8 s annoncées + 0,5 s
CIBLE_TIENT = 2.0                             # fausses commandes/min : le seuil « tient » (critère figé)
MIN_SUJETS_TIENT = 3                          # au moins 3 sujets sur 4 sous la cible (D5)
JUSTES_INSUFFISANT, JUSTES_PROTOTYPE = 40.0, 60.0
SEUIL_R0 = 0.5                                # ligne R0 (information)
BUDGETS_APRES_COUP = (0.5, 1.0, 2.0, 3.0, 5.0)  # lignes C<b> (diagnostic)
N_DECALAGES, DECALAGE_MIN_S = 2000, 16.0      # hasard : mêmes commandes décalées circulairement
N_IMAGERIES, TOLERANCE_IMAGERIES = 240, 12    # contrôle de bon sens (240 ± 12 sur un enregistrement complet)
REPOS_CAL_MIN, TOLERANCE_FA_CAL = 4.0, 0.05   # repos de calibration (min) ; fausses/min du seuil sur ce repos : <= cible + 0,05
RESERVE_REPOS_COMPTE_MIN = 1.0                # sous cette durée de repos de calibration COMPTÉ, le seuil ne peut pas être réglé sur la cible (réserve, pas un arrêt)
ZONES = ("neutre", "mains", "traine", "repos", "pause")
EMPREINTES = {                                # fichiers dont la parité a été validée le 2026-12-20 (fins de ligne normalisées)
    "bench_utils.py": "105e5305d7a92f36d44917d6b46dd9383e6839a1fa42e0bea36cadb73f05fdc2",
    "riemann_utils.py": "6ae71fc2e34f61b4b72871e3f99476c464edf0202879adea82dc02624b313fbc",
}
OK, ECHEC, NON_VERIFIE = "OK", "ÉCHEC", "NON VÉRIFIÉ"


class ErreurLecture(Exception):
    pass


def fmt(x, n=1):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


# ================================================================ lecture des fichiers .mat
def liste_textes(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return [str(e).strip() for e in np.atleast_1d(np.asarray(v)).ravel()]


def champs(o):
    return list(getattr(o, "_fieldnames", []))


def charger_mat(chemin):
    if not Path(chemin).exists():
        raise ErreurLecture(f"fichier absent : {chemin}")
    return loadmat(str(chemin), struct_as_record=False, squeeze_me=True)


def variables(d):
    return [k for k in d if not k.startswith("__")]


def orienter(cnt, n_canaux):
    """cnt [temps x canaux] (convention de la description du jeu) -> (canaux, échantillons) en volts."""
    cnt = np.asarray(cnt)
    if cnt.ndim != 2:
        raise ErreurLecture(f"cnt : forme {cnt.shape}, 2 dimensions attendues")
    if cnt.shape[1] == n_canaux:
        x = cnt.T
    elif cnt.shape[0] == n_canaux:
        x = cnt
    else:
        raise ErreurLecture(f"cnt : forme {cnt.shape} incompatible avec {n_canaux} noms de canaux")
    return x.astype(np.float64) * ECHELLE_VOLT


def lire_signal(chemin, avec_mrk):
    d = charger_mat(chemin)
    manque = [k for k in ("cnt", "nfo") + (("mrk",) if avec_mrk else ()) if k not in d]
    if manque:
        raise ErreurLecture(f"{Path(chemin).name} : variable(s) {manque} absente(s) (présentes : {variables(d)})")
    nfo = d["nfo"]
    clab = liste_textes(getattr(nfo, "clab", None))
    out = {"fichier": Path(chemin).name, "variables": variables(d), "dtype": str(np.asarray(d["cnt"]).dtype),
           "forme_brute": tuple(np.asarray(d["cnt"]).shape), "champs_nfo": champs(nfo), "clab": clab,
           "classes": liste_textes(getattr(nfo, "classes", None)), "sf": float(getattr(nfo, "fs", np.nan)),
           "x": orienter(d["cnt"], len(clab)), "a_mrk": "mrk" in d}
    if avec_mrk:
        mrk = d["mrk"]
        out.update({"champs_mrk": champs(mrk), "pos": np.atleast_1d(mrk.pos).astype(np.int64),
                    "y": np.atleast_1d(mrk.y).astype(float), "classes_mrk": liste_textes(getattr(mrk, "className", None))})
    return out


def lire_calibration(chemin):
    return lire_signal(chemin, True)


def lire_evaluation(chemin):
    return lire_signal(chemin, False)


def lire_etiquettes(chemin):
    """Étiquettes vraies : la variable `true_y` si elle existe, sinon l'unique variable du fichier (sinon : erreur qui les liste)."""
    d = charger_mat(chemin)
    cles = variables(d)
    cle = "true_y" if "true_y" in d else (cles[0] if len(cles) == 1 else None)
    if cle is None:
        raise ErreurLecture(f"{Path(chemin).name} : variable `true_y` absente (présentes : {cles})")
    brut = np.asarray(d[cle])
    return {"fichier": Path(chemin).name, "variables": cles, "variable": cle, "dtype": str(brut.dtype),
            "forme_brute": tuple(brut.shape), "brut": brut.astype(float).ravel()}


def chemins(dossier, lettre):
    dossier = Path(dossier)
    return (dossier / f"BCICIV_calib_ds1{lettre}.mat", dossier / f"BCICIV_eval_ds1{lettre}.mat",
            dossier / f"BCICIV_eval_ds1{lettre}_1000Hz_true_y.mat")


def aligner_etiquettes(brut, n_signal):
    """Étiquettes à la fréquence du signal : (tableau, ratio). Ratio 1 ou 10 (alors 1 échantillon sur 10), sinon (None, ratio)."""
    n = len(brut)
    if n == n_signal:
        return brut, 1
    if n == 10 * n_signal:
        return brut[::10], 10      # le 100 Hz est la MOYENNE de blocs de 10 échantillons à 1000 Hz : écart <= 5 ms
    return None, n / max(n_signal, 1)


def preparer_evaluation(lettre, ev, etq):
    """Évaluation d'un sujet : signal et étiquettes alignés à FS, tronqués à la limite des organisateurs (P5) pour le sujet a."""
    n_full = ev["x"].shape[1]
    lab_full, ratio = (None, np.nan) if etq is None else aligner_etiquettes(etq["brut"], n_full)
    limite = LIMITE_EVALUATION.get(lettre)
    n = n_full if limite is None else min(limite, n_full)
    return {"x": ev["x"][:, :n], "n_full": n_full, "n": n, "limite": limite, "ratio": ratio, "sf": ev["sf"],
            "lab_full": lab_full, "lab": None if lab_full is None else lab_full[:n]}


# ================================================================ segments d'étiquettes et zones
def segmenter(lab):
    """Segments de valeur constante : (valeurs, débuts, fins exclues), en échantillons."""
    lab = np.asarray(lab)
    chg = np.flatnonzero(np.diff(lab) != 0) + 1
    return lab[np.r_[0, chg]], np.r_[0, chg], np.r_[chg, len(lab)]


TYPES_NAN = ("début", "consigne", "stop", "pause", "fin", "anormal")


def analyser_etiquettes(lab, sf, cfg):
    """Typologie des plages de NaN des étiquettes vraies, imageries et zones (protocole §5, amendement A1 du 2026-12-22).

    Les organisateurs ont mis à NaN la 1re seconde qui suit chaque changement de consigne, et les pauses. Une plage de NaN est donc :
      consigne : 1,0 s, juste avant une imagerie (après un 0 ou après une autre imagerie). C'est le DÉBUT RÉEL de l'imagerie : la zone `neutre` (D7).
      stop     : 1,0 s, juste après une imagerie, avant un 0 : 1re seconde de la traîne.
      pause    : plus de 2,0 s, après une imagerie, avant un 0 (pauses entre les runs) : zone `pause`.
      début, fin : plage qui touche le début ou la fin des étiquettes (longueur quelconque ; la fin est aussi celle de la troncature du sujet a) : zone `pause`.
      anormal  : tout le reste (1,0 s au milieu d'un repos, durée intermédiaire...) : signalé dans `anomalies`, le contrôle de la section 0 s'arrête.
    Une imagerie = NaN de consigne + suite de -1 ou de +1. Deux imageries peuvent s'enchaîner sans repos (NaN de consigne entre les deux), même classe ou non.
    Hypothèse H-NaN (inférence des chiffres, non écrite par les organisateurs) : la durée réelle d'une imagerie est celle de sa suite étiquetée + 1,0 s.
    Retourne un dict : imageries, nan, anomalies, intervalles, zeros, et les zones par échantillon (`zs`, `es` : indices de ZONES et numéro d'imagerie).
    """
    lab = np.asarray(lab, float)
    n = len(lab)
    Z = {z: i for i, z in enumerate(ZONES)}
    out = {"n": n, "imageries": [], "nan": [], "anomalies": [], "intervalles": [], "zeros": [],
           "zs": np.full(n, Z["pause"], np.int8), "es": np.full(n, -1, np.int32)}
    if n == 0:
        out["anomalies"].append("étiquettes vides")
        return out
    nan = np.isnan(lab)
    hors = sorted(set(np.unique(lab[~nan]).tolist()) - {-1.0, 0.0, 1.0})
    if hors:
        out["anomalies"].append(f"valeurs hors {{-1, 0, +1}} : {hors[:5]}")
        return out
    code = np.where(nan, 9.0, lab).astype(int)
    val, deb, fin = segmenter(code)
    nr = len(val)
    type_nan = [None] * nr
    for j in np.flatnonzero(val == 9):
        p = int(val[j - 1]) if j > 0 else None
        q = int(val[j + 1]) if j + 1 < nr else None
        d = (fin[j] - deb[j]) / sf
        une_s = abs(d - NEUTRE_S) <= TOLERANCE_NAN_S + 1e-9
        if p is None:
            t = "début"
        elif q is None:
            t = "fin"
        elif une_s and q in (-1, 1):
            t = "consigne"
        elif une_s and p in (-1, 1) and q == 0:
            t = "stop"
        elif d > NAN_LONG_S + 1e-9 and p in (-1, 1) and q == 0:
            t = "pause"
        else:
            t = "anormal"
            out["anomalies"].append(f"NaN anormal ({p:+d}, {q:+d}) de {d:.2f} s à {deb[j] / sf:.1f} s")
        type_nan[j] = t
        out["nan"].append({"debut": int(deb[j]), "fin": int(fin[j]), "avant": p, "apres": q, "type": t, "duree_s": float(d)})

    imageries, essai_run = [], {}
    for j in np.flatnonzero((val == -1) | (val == 1)):
        if j > 0 and type_nan[j - 1] == "consigne":
            debut = int(deb[j - 1])
        else:
            debut = int(deb[j])
            out["anomalies"].append(f"imagerie sans NaN de consigne à {deb[j] / sf:.1f} s")
        if j + 1 >= nr:
            suite = "tronquée"                                       # les étiquettes s'arrêtent pendant l'imagerie (troncature du sujet a)
        elif val[j + 1] == 9:
            suite = type_nan[j + 1]
        else:
            suite = "anormal"
            out["anomalies"].append(f"imagerie suivie directement d'un {int(val[j + 1])}, sans NaN, à {fin[j] / sf:.1f} s")
        essai_run[int(j)] = len(imageries)
        imageries.append({"val": int(val[j]), "debut": debut, "mains": int(deb[j]), "fin": int(fin[j]), "suite": suite})
    out["imageries"] = imageries

    zs, es = out["zs"], out["es"]
    zs[:] = Z["repos"]
    for k, im in enumerate(imageries):
        zs[im["debut"]:im["mains"]] = Z["neutre"]
        zs[im["mains"]:im["fin"]] = Z["mains"]
        es[im["debut"]:im["fin"]] = k
    tr_ech = int(round(cfg.traine_s * sf))
    for j in range(nr):
        d, f = int(deb[j]), int(fin[j])
        if val[j] == 9:
            if type_nan[j] == "stop":
                zs[d:f], es[d:f] = Z["traine"], essai_run[j - 1]
            elif type_nan[j] != "consigne":
                zs[d:f] = Z["pause"]
        elif val[j] == 0:
            debut_repos = d
            if j > 0 and val[j - 1] == 9 and type_nan[j - 1] == "stop":              # la traîne finit 2,0 s après la FIN de l'imagerie
                k = essai_run[j - 2]
                limite = min(f, imageries[k]["fin"] + tr_ech)
                zs[d:limite], es[d:limite] = Z["traine"], k
                debut_repos = max(d, limite)
            zs[debut_repos:f] = Z["repos"] if (f - d) / sf <= PAUSE_S + 1e-6 else Z["pause"]
            if 0 < j < nr - 1:
                out["zeros"].append((f - d) / sf)
    for a, b in zip(imageries[:-1], imageries[1:]):
        if a["suite"] in ("stop", "consigne"):                      # intervalle entre la fin d'une imagerie et le début réel de la suivante
            out["intervalles"].append((b["debut"] - a["fin"]) / sf)
    return out


def zones_depuis(ana, u, sf):
    """Zone et numéro d'imagerie de chaque décision (instant de fin u) : zone de son DERNIER échantillon."""
    idx = np.clip(np.rint(np.asarray(u) * sf).astype(int) - 1, 0, ana["n"] - 1)
    return np.array(ZONES, dtype=object)[ana["zs"][idx]], ana["es"][idx].astype(int)


def zones_evaluation(lab, sf, u, cfg):
    """Zone de chaque décision selon les étiquettes vraies (protocole §5). Retourne (zone, numéro d'imagerie)."""
    return zones_depuis(analyser_etiquettes(lab, sf, cfg), u, sf)


def n_echantillons(run):
    return run["n"] if "n" in run else run["causal"].shape[1]


def zone_calibration(flux, ses, zone_brut, cfg):
    """Variante R1hp (INFORMATION, ancien P2 retiré par l'amendement A2). `situer` (inchangée) range en « repos » TOUT ce qui suit 6 s d'un
    indice, pauses de calibration (écart entre repères > 8,5 s : 13 pauses de 30 s en vrai) comprises. Ici, par symétrie avec D6 : un repos
    dont l'intervalle (indice suivant - fin d'imagerie) dépasse 8,5 s, ou qui précède le 1er indice du run, devient « pause »."""
    zone = zone_brut.copy()
    for r in np.unique(flux["run"]):
        indices = np.sort(ses["t_s"][ses["run"] == r])
        run = ses["runs"][r]
        fin_run = run["debut_s"] + n_echantillons(run) / run["sf"]
        ici = np.flatnonzero((flux["run"] == r) & (zone_brut == "repos"))
        k = np.searchsorted(indices, flux["u"][ici] - 1e-6, side="left") - 1
        suivant = np.where(k + 1 < len(indices), indices[np.minimum(k + 1, len(indices) - 1)], fin_run)
        longueur = suivant - (indices[np.maximum(k, 0)] + cfg.imagerie_s)
        zone[ici[(k < 0) | (longueur > PAUSE_S + 1e-6)]] = "pause"
    return zone


# ================================================================ sessions (contrat de bench_utils)
def session_calibration(cal, cfg, signal=True):
    """Calibration = 2 runs, coupés par l'ORDRE des repères (essais 1 à 100 / 101 à 200), au milieu du repos entre les deux."""
    sf, pos0, x = cal["sf"], cal["pos"] - 1, cal["x"]          # mrk.pos : positions MATLAB (1 = 1er échantillon)
    m, n_tot = len(pos0) // 2, x.shape[1]
    fin_imag = pos0[m - 1] + int(round(cfg.imagerie_s * sf))
    coupe = min((fin_imag + pos0[m]) // 2, pos0[m] - int(round(cfg.duree_s * sf)))
    if coupe < fin_imag:
        raise ValueError(f"Coupure des 2 runs impossible : repos trop court entre les essais {m} et {m + 1}")
    runs = []
    for a, b in ((0, coupe), (coupe, n_tot)):
        run = {"sf": sf, "debut_s": a / sf}
        if signal:
            run["causal"] = bu.filtrer(x[:, a:b], sf, True, cfg)
        else:
            run["n"] = b - a
        runs.append(run)
    seconde = pos0 >= coupe
    return {"runs": runs, "run": seconde.astype(int), "ech": pos0 - np.where(seconde, coupe, 0), "t_s": pos0 / sf,
            "classe": np.where(cal["y"] < 0, cal["classes"][0], cal["classes"][1])}


def session_signal_evaluation(x, sf, cfg, signal=True):
    """Évaluation = UN SEUL run continu (aucun repère de run fourni)."""
    run = {"sf": sf, "debut_s": 0.0}
    if signal:
        run["causal"] = bu.filtrer(x, sf, True, cfg)
    else:
        run["n"] = x.shape[1]
    return {"runs": [run]}


def session_etiquettes(ana, sf, classes):
    """Pseudo-session (imageries lues dans les étiquettes vraies) : sert à `periode_notee` et à la notation, jamais au décodage.
    Début d'une imagerie = début de sa plage de NaN de consigne ; durée = durée réelle (suite étiquetée + 1,0 s), amendement A1."""
    im = ana["imageries"]
    val = np.array([i["val"] for i in im], int)
    debut = np.array([i["debut"] for i in im], int)
    fin = np.array([i["fin"] for i in im], int)
    return {"run": np.zeros(len(im), int), "ech": debut, "t_s": debut / sf, "val": val,
            "classe": np.where(val < 0, classes[0], classes[1]), "duree_s": (fin - debut) / sf}


def grille_decisions(runs, cfg):
    """Instants et runs de TOUTES les décisions que produirait `flux_decisions`, sans calculer de covariance (runs : (sf, début, n))."""
    fins_flux, instants, numeros = [], [], []
    for r, (sf, debut, n_tot) in enumerate(runs):
        n, pas_f, pas = (int(round(cfg.duree_s * sf)), int(round(cfg.pas_flux_s * sf)), int(round(cfg.pas_s * sf)))
        fins_flux.append(debut + (np.arange(0, n_tot - n + 1, pas_f) + n) / sf)
        fins = np.arange(n, n_tot + 1, pas)
        instants.append(debut + fins / sf)
        numeros.append(np.full(len(fins), r))
    fins_flux, u, run = np.concatenate(fins_flux), np.concatenate(instants), np.concatenate(numeros)
    bloc_ref = np.floor((u - cfg.duree_s + 1e-6) / cfg.maj_ref_s) * cfg.maj_ref_s
    valide = np.zeros(len(u), bool)
    for t in np.unique(bloc_ref):
        if ((fins_flux <= t + 1e-6) & (fins_flux > t - cfg.memoire_s)).sum() >= cfg.min_flux:
            valide[bloc_ref == t] = True
    return {"run": run[valide], "u": u[valide]}


def longueurs(ses):
    return [(r["sf"], r["debut_s"], n_echantillons(r)) for r in ses["runs"]]


# ================================================================ décodage d'un sujet (aucune étiquette d'évaluation)
def preparer_leger(ses, covs_f, cfg):
    """Ce que `donnees_detecteurs` lit dans `preparer_session`, sans les références du flux par essai (inutiles ici, lentes à 59 canaux)."""
    gd = np.flatnonzero(np.isin(ses["classe"], cfg.gauche_droite))
    return {"y": ses["classe"][gd], "t": {t: bu.cov_essais(ses, gd, t, cfg=cfg) for t in (cfg.t_avant, cfg.t_ref)},
            "ref_tout": compute_reference_matrix(covs_f)}


def proba_classe(m, covs, nom):
    """Probabilité de la classe `nom`. L'ordre des colonnes de predict_proba est l'ordre ALPHABÉTIQUE des noms de classes
    (« foot » < « left ») : on lit la colonne par son nom, jamais par sa position."""
    return m.predict_proba(covs)[:, list(m.classes_).index(nom)]


def cfg_sujet(classes):
    return replace(bu.REGLAGES, gauche_droite=tuple(classes), pieds_langue=())


def decoder_sujet(cal, evp, cfg):
    """Tout le décodage : modèles appris sur la calibration seule, seuil R1 appris sur son repos, scores sur le flux d'évaluation."""
    classes = tuple(cal["classes"])
    t0 = time.time()
    ses = session_calibration(cal, cfg)
    covs_c, fins_c = bu.cov_flux(ses, cfg)
    f_cal = bu.flux_decisions(ses, covs_c, fins_c, cfg)
    zone_brut, _ = bu.situer(f_cal, ses, cfg)                  # R1 (amendement A2) : `situer` TELLE QUELLE, comme les bancs 9 à 12, pauses de calibration comprises
    zone_hp = zone_calibration(f_cal, ses, zone_brut, cfg)     # R1hp (information) : sans les pauses de calibration (ancien P2)
    prep = preparer_leger(ses, covs_c, cfg)
    donnees, actif = bu.donnees_detecteurs(prep, ses, f_cal, zone_brut, cfg)
    d0 = bu.detecteur(*donnees["base"][:2])
    m_cote = bu.modele(actif, prep["y"])
    p_app = bu.scores_hors_pli(donnees["base"], f_cal)
    periode_cal = bu.periode_notee(f_cal, ses, cfg)[0]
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
           "repos_cal_compte_pauses_min": mn(comptable & repos_brut & (zone_hp == "pause")),     # part du repos compté qui vient des pauses de calibration
           "repos_cal_compte_hp_min": mn(comptable_hp & repos_hp),
           "n_essais_cal": len(ses["t_s"]),
           "cal": {"score": score_cal, "u": f_cal["u"], "run": f_cal["run"], "zone_brut": zone_brut, "zone_hp": zone_hp, "periode": periode_cal}}
    del ses, covs_c, f_cal, donnees, prep

    ses_ev = session_signal_evaluation(evp["x"], evp["sf"], cfg)
    covs_e, fins_e = bu.cov_flux(ses_ev, cfg)
    f_ev = bu.flux_decisions(ses_ev, covs_e, fins_e, cfg)
    grille = grille_decisions(longueurs(ses_ev), cfg)
    dec.update({"u": f_ev["u"], "run": f_ev["run"],
                "p_det": d0.predict_proba(f_ev["cov"])[:, 1],
                "p1": proba_classe(m_cote, f_ev["cov"], classes[1]),
                "futur": bu.controle_futur(ses_ev, f_ev, cfg),
                "ecart_grille": float(max(np.abs(f_ev["u"] - grille["u"]).max() if len(grille["u"]) == len(f_ev["u"]) else np.inf,
                                          np.abs(f_ev["run"] - grille["run"]).max() if len(grille["run"]) == len(f_ev["run"]) else np.inf)),
                "secondes": time.time() - t0})
    return dec


# ================================================================ notation (étiquettes vraies, section 5 du protocole)
def blocages(u, tirs, zone, cfg):
    """Décisions bloquées par le délai entre commandes, et zone de la commande qui les bloque (même règle que `declencher`)."""
    n = len(u)
    dernier = np.maximum.accumulate(np.where(tirs, np.arange(n), -1))
    avant = np.r_[-1, dernier[:-1]]                                  # dernière commande STRICTEMENT avant la décision
    bloque = (avant >= 0) & (u < u[np.maximum(avant, 0)] + cfg.refractaire_s - 1e-6)
    return bloque, np.where(bloque, zone[np.maximum(avant, 0)], "")


def noter(ctx, tirs, comptable, seuil, cfg):
    """Mesures d'une ligne (un seuil) : justes, mauvais côté, fausses/min, traîne, neutre, pause, imageries perdues par blocage..."""
    zone, essai, periode, est_note = ctx["zone"], ctx["essai"], ctx["periode"], ctx["est_note"]
    cote = (ctx["p1"] > 0.5).astype(int)
    n_notes = int(est_note.sum())
    m = np.flatnonzero(tirs & (zone == "mains") & (essai >= 0))
    m = m[est_note[essai[m]]]
    k_premiers, premiers = np.unique(essai[m], return_index=True)
    dec_premiers = m[premiers]
    bons = cote[dec_premiers] == ctx["vrai"][k_premiers]
    juste, mauvais, doublons = int(bons.sum()), int((~bons).sum()), len(m) - len(k_premiers)
    tr = lambda z: int((tirs & (zone == z) & periode).sum())
    bloque, bloqueur = blocages(ctx["u"], tirs, zone, cfg)
    veut = ctx["p_det"] > seuil
    perdues, par = 0, dict.fromkeys(ZONES, 0)
    detectees = set(k_premiers.tolist())
    for k in np.flatnonzero(est_note):
        if k in detectees:
            continue
        cand = np.flatnonzero((zone == "mains") & (essai == k) & bloque & veut)
        if len(cand):
            perdues += 1
            par[bloqueur[cand[0]]] += 1
    duree = ctx["duree_s"]
    court, long = est_note & (duree <= 3.0), est_note & (duree > 3.0)
    bon_par_essai = np.zeros(len(est_note), bool)
    bon_par_essai[k_premiers[bons]] = True
    periode_jugee = periode & np.isin(zone, ("mains", "traine", "repos"))
    pas_pause = np.where(zone == "pause", "repos", "x").astype(object)
    lat = (ctx["u"][dec_premiers] - ctx["onsets"][k_premiers])[bons]
    return {
        "justes": 100 * juste / n_notes, "mauvais_cote": 100 * mauvais / n_notes, "detection": 100 * (juste + mauvais) / n_notes,
        "sans_reponse": 100 * (n_notes - juste - mauvais) / n_notes, "imageries_notees": n_notes,
        "fausses_min": bu.fausses_par_minute(tirs, comptable, zone, periode, cfg), "fausses_n": tr("repos"),
        "traine_n": tr("traine"), "doublons_n": doublons,
        "non_voulues_min": (tr("repos") + tr("traine") + doublons) / max(periode_jugee.sum() * cfg.pas_s / 60, 1e-9),
        "neutre_n": tr("neutre"), "pause_n": tr("pause"),
        "fa_pause_min": bu.fausses_par_minute(tirs, comptable, pas_pause, periode, cfg),
        "perdues_blocage": perdues, "perdues_par_neutre": par["neutre"], "perdues_par_traine": par["traine"],
        "perdues_par_repos": par["repos"], "perdues_par_pause": par["pause"], "perdues_par_mains": par["mains"],
        "justes_court": 100 * bon_par_essai[court].mean() if court.any() else np.nan,
        "justes_long": 100 * bon_par_essai[long].mean() if long.any() else np.nan,
        "n_court": int(court.sum()), "n_long": int(long.sum()),
        "latence_s": float(np.median(lat)) if len(lat) else np.nan,
        "minutes_repos_comptees": float((comptable & (zone == "repos") & periode).sum() * cfg.pas_s / 60),
        "seuil": float(seuil), "commandes": int(tirs.sum()),
    }


def justes_pour_decalages(ctx, tirs, decalages):
    """% de justes (sur les imageries notées) quand les MÊMES commandes (instant, côté lu) sont décalées circulairement."""
    zone, essai, n = ctx["zone"], ctx["essai"], len(ctx["u"])
    cote = (ctx["p1"] > 0.5).astype(int)
    m = np.flatnonzero((zone == "mains") & (essai >= 0))
    m = m[ctx["est_note"][essai[m]]]
    es = essai[m]
    debuts = np.flatnonzero(np.r_[True, es[1:] != es[:-1]])
    fins = np.r_[debuts[1:], len(m)]
    src = (m[None, :] - np.asarray(decalages)[:, None]) % n          # la commande qui tombe en m est celle de m - décalage
    T, C = tirs[src], cote[src]
    lignes = np.arange(len(decalages))
    bons = np.zeros(len(decalages), int)
    for a, b in zip(debuts, fins):
        sous = T[:, a:b]
        bons += sous.any(axis=1) & (C[lignes, a + sous.argmax(axis=1)] == ctx["vrai"][es[a]])
    return 100 * bons / ctx["est_note"].sum()


def controle_signe(ctx):
    """Côté lu sur les imageries notées (zone `mains`, toutes les décisions de l'imagerie) : % d'imageries bien classées."""
    zone, essai, p1 = ctx["zone"], ctx["essai"], ctx["p1"]
    bons = []
    for k in np.flatnonzero(ctx["est_note"]):
        d = (zone == "mains") & (essai == k)
        if d.any():
            bons.append(int(p1[d].mean() > 0.5) == ctx["vrai"][k])
    return 100 * np.mean(bons) if bons else np.nan


def contexte(dec, lab, sf, cfg):
    """Tout ce que la notation lit : zones, période notée, imageries notées, vrai côté, durées."""
    ana = analyser_etiquettes(lab, sf, cfg)
    if ana["anomalies"]:
        raise RuntimeError(f"étiquettes non conformes à la typologie des NaN : {ana['anomalies'][:3]}")
    ses_l = session_etiquettes(ana, sf, dec["classes"])
    zone, essai = zones_depuis(ana, dec["u"], sf)
    periode, gd, _ = bu.periode_notee({"u": dec["u"], "run": dec["run"]}, ses_l, cfg)
    est_note = np.zeros(len(ses_l["t_s"]), bool)
    est_note[gd] = True
    return {"u": dec["u"], "run": dec["run"], "zone": zone, "essai": essai, "periode": periode, "est_note": est_note,
            "vrai": (ses_l["val"] > 0).astype(int), "onsets": ses_l["t_s"], "duree_s": ses_l["duree_s"],
            "p_det": dec["p_det"], "p1": dec["p1"], "n_imageries": len(ses_l["t_s"])}


def noter_sujet(dec, lab, sf, cfg):
    """Lignes R1 (jugée), R0, R1hp (information) et C<b> (diagnostic) d'un sujet. `lab` : étiquettes vraies AVEC leurs NaN."""
    ctx = contexte(dec, lab, sf, cfg)
    flux = {"u": ctx["u"], "run": ctx["run"]}
    seuils = {"R1": dec["seuil_r1"], "R0": SEUIL_R0, "R1hp": dec["seuil_r1hp"]}
    for b in BUDGETS_APRES_COUP:
        seuils[f"C{b:g}"] = bu.choisir_seuil(ctx["p_det"], flux, ctx["zone"], ctx["periode"], replace(cfg, cible_fa=b))
    n, dm = len(ctx["u"]), int(np.ceil(DECALAGE_MIN_S / cfg.pas_s))
    decalages = np.random.default_rng(0).integers(dm, n - dm + 1, N_DECALAGES)
    lignes = {}
    for nom, seuil in seuils.items():
        tirs, comptable = bu.declencher(ctx["p_det"], seuil, ctx["run"], ctx["u"], ctx["zone"], cfg)
        res = noter(ctx, tirs, comptable, seuil, cfg)
        h = justes_pour_decalages(ctx, tirs, decalages)
        res.update({"hasard": float(h.mean()), "hasard_p95": float(np.percentile(h, 95)),
                    "controle_hasard_zero": float(justes_pour_decalages(ctx, tirs, [0])[0] - res["justes"])})
        lignes[nom] = res
        if nom == "R1":
            ctx["tirs_r1"] = tirs
    sel = ctx["periode"] & np.isin(ctx["zone"], ("mains", "repos"))
    extra = {"auc_eval": float(roc_auc_score(ctx["zone"][sel] == "mains", ctx["p_det"][sel])) if len(np.unique(ctx["zone"][sel])) == 2 else np.nan,
             "signe_pct": controle_signe(ctx),
             "minutes_repos_eval": float((ctx["periode"] & (ctx["zone"] == "repos")).sum() * cfg.pas_s / 60),
             "n_imageries": ctx["n_imageries"], "zones_ok": bool(all(z in ZONES for z in ctx["zone"])),
             "sans_decision_mains": int(sum(not ((ctx["zone"] == "mains") & (ctx["essai"] == k)).any() for k in np.flatnonzero(ctx["est_note"])))}
    for z in ZONES:
        extra[f"min_{z}"] = float((ctx["periode"] & (ctx["zone"] == z)).sum() * cfg.pas_s / 60)
    return lignes, extra, ctx


def reserves(extra, lettres):
    """Sujets dont le seuil repose sur moins de 1,0 min de repos de calibration COMPTÉ (règle de comptage de L0 : le repos qui suit une
    commande tirée en pleine tâche n'est pas compté). Information : ne change ni le verdict ni la section 0, mais se lit avec le verdict."""
    return [s for s in lettres if extra[s]["repos_cal_compte_min"] < RESERVE_REPOS_COMPTE_MIN]


# ================================================================ verdict (critères figés, section 7)
def verdict(fa, justes):
    fa, justes = np.asarray(fa, float), np.asarray(justes, float)
    tient = fa.mean() <= CIBLE_TIENT + 1e-9 and (fa <= CIBLE_TIENT + 1e-9).sum() >= MIN_SUJETS_TIENT
    if not tient:
        return "LE SEUIL NE TIENT PAS"
    j = justes.mean()
    if j < JUSTES_INSUFFISANT:
        return "LE SEUIL TIENT, INSUFFISANT"
    return "LE SEUIL TIENT, PARTIEL" if j < JUSTES_PROTOTYPE else "LE SEUIL TIENT, PROTOTYPE DE FLUX"


# ================================================================ section 0, étape A : contrôles sur les fichiers (rapides)
def empreinte(chemin):
    return hashlib.sha256(Path(chemin).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def controle_parite():
    """Les deux fichiers dont la parité 2a a été validée le 2026-12-20 sont-ils inchangés ?"""
    dossier = Path(bu.__file__).parent
    diffs = []
    for nom, attendu in EMPREINTES.items():
        if not (dossier / nom).exists() or empreinte(dossier / nom) != attendu:
            diffs.append(nom)
    return (OK, "bench_utils.py et riemann_utils.py identiques à la version dont la parité a été validée (2026-12-20)") if not diffs else \
        (NON_VERIFIE, f"{diffs} modifié(s) depuis la parité validée : relancer verifier_bench_utils --autotest puis --sujets 1, puis mettre à jour EMPREINTES")


def controles_donnees(lettre, cal, evp, cfg, n_canaux=N_CANAUX):
    """Contrôles de la section 0 qui ne demandent aucun calcul. Liste de (nom, statut, détail)."""
    c = []
    add = lambda nom, ok, det: c.append((f"sujet {lettre} : {nom}", OK if ok else ECHEC, det))
    ev_sf, sf = evp["sf"], cal["sf"]
    add("canaux et fréquence", cal["x"].shape[0] == n_canaux == evp["x"].shape[0] and sf == FS and ev_sf == FS and cal["clab"] == evp.get("clab_ev"),
        f"{n_canaux} canaux attendus ; calibration {cal['x'].shape[0]} canaux {sf:g} Hz ; évaluation {evp['x'].shape[0]} canaux {ev_sf:g} Hz ; noms de canaux "
        f"{'identiques' if cal['clab'] == evp.get('clab_ev') else 'DIFFÉRENTS ou absents'}")
    add("valeurs finies", bool(np.isfinite(cal["x"]).all() and np.isfinite(evp["x"]).all()), "aucune valeur manquante ou infinie")
    pos, y = cal["pos"], cal["y"]
    m = len(pos) // 2
    comptes = {v: int((y == v).sum()) for v in (-1.0, 1.0)}
    moitie = [int((y[a:b] == -1).sum()) for a, b in ((0, m), (m, len(y)))]
    add("repères de calibration", len(pos) == 200 and comptes == {-1.0: 100, 1.0: 100} and moitie == [50, 50]
        and bool(np.all(np.diff(pos) > 0)) and pos.min() >= 1 and pos.max() <= cal["x"].shape[1],
        f"{len(pos)} repères, classes {comptes}, classe -1 par moitié {moitie}, positions {pos.min()}..{pos.max()} / {cal['x'].shape[1]}")
    ecarts = np.diff(pos) / sf
    ordinaire = ecarts[ecarts <= PAUSE_S]
    add("écart entre repères hors pauses >= 6,0 s", len(ordinaire) > 0 and ordinaire.min() >= 6.0 - 1e-9,
        f"min {fmt(ordinaire.min() if len(ordinaire) else np.nan, 2)} s, médiane {fmt(np.median(ecarts), 2)} s, {int((ecarts > PAUSE_S).sum())} pauses > {PAUSE_S} s")
    fen, imag = int(round(cfg.duree_s * sf)), int(round(cfg.imagerie_s * sf))
    add("fenêtres de calibration dans le signal", pos[0] - 1 >= fen and pos[-1] - 1 + imag + int(4.0 * sf) <= cal["x"].shape[1]
        and (pos[m] - 1 - fen) >= (pos[m - 1] - 1 + imag),
        f"1er indice à {fmt((pos[0] - 1) / sf, 1)} s, dernier + 4 s <= fin ({fmt(cal['x'].shape[1] / sf, 1)} s), coupure des 2 runs possible")
    add("classes de l'évaluation = classes de la calibration (noms et ordre)", len(cal["classes"]) == 2 and evp.get("classes_ev") == cal["classes"],
        f"calibration {cal['classes']} ; évaluation {evp.get('classes_ev')}")
    lab = evp["lab"]
    if lab is None:
        add("étiquettes vraies : longueur", False, f"longueur incompatible (rapport {fmt(evp['ratio'], 3)} au signal ; 1 ou 10 attendus) ou fichier absent")
        return c
    nan_hors = int(np.isnan(evp["lab_full"]).sum()) - int(np.isnan(lab).sum())
    add("étiquettes vraies : longueur", True, f"rapport {evp['ratio']} au signal ({evp['n_full']} échantillons à {FS} Hz)"
        + (f" ; évaluation tronquée à {evp['n']} (règle des organisateurs, amendement P5)" if evp["limite"] else ""))
    valeurs = sorted(set(np.unique(lab[~np.isnan(lab)]).tolist()))
    add("étiquettes vraies : valeurs", set(valeurs) <= {-1.0, 0.0, 1.0},
        f"valeurs {valeurs} (+ NaN : {int(np.isnan(lab).sum())} échantillons)" + (f" ; {nan_hors} NaN hors partie jugée" if nan_hors else ""))
    if not set(valeurs) <= {-1.0, 0.0, 1.0}:
        return c
    ana = analyser_etiquettes(lab, sf, cfg)
    par_type = {t: [x["duree_s"] for x in ana["nan"] if x["type"] == t] for t in TYPES_NAN}
    resume = " ; ".join(f"{t} {len(v)} ({min(v):.2f}..{max(v):.2f} s)" for t, v in par_type.items() if v) or "aucune plage de NaN"
    add("étiquettes vraies : plages de NaN conformes à la typologie des organisateurs (amendement A1)", not ana["anomalies"],
        resume if not ana["anomalies"] else f"{len(ana['anomalies'])} anomalie(s) : {ana['anomalies'][:3]} : AMENDEMENT REQUIS avant tout verdict")
    if ana["anomalies"]:
        return c
    entiers = [i for i in ana["imageries"] if i["suite"] != "tronquée"]
    imag_d = np.array([(i["fin"] - i["debut"]) / sf for i in entiers])
    iv = np.array(ana["intervalles"])
    directs, normaux = int((iv <= TOLERANCE_NAN_S).sum()), iv[iv > TOLERANCE_NAN_S]
    ok_d = (len(imag_d) > 0 and imag_d.min() >= 1.4 - 1e-9 and imag_d.max() <= 8.6 + 1e-9
            and (len(normaux) == 0 or (normaux.min() >= 1.4 - 1e-9 and normaux.max() <= 8.6 + 1e-9)))
    add("durées des imageries et des périodes sans commande (hors pauses, hors bords)", ok_d,
        f"imageries {fmt(imag_d.min() if len(imag_d) else np.nan, 2)}..{fmt(imag_d.max() if len(imag_d) else np.nan, 2)} s (durée réelle = suite étiquetée + 1,0 s) ; "
        f"périodes sans commande {fmt(normaux.min() if len(normaux) else np.nan, 2)}..{fmt(normaux.max() if len(normaux) else np.nan, 2)} s ; "
        f"{directs} imageries enchaînées sans repos ; {len(par_type['pause'])} pauses longues")
    attendu = N_IMAGERIES * evp["n"] / evp["n_full"]
    n_im = len(ana["imageries"])
    add(f"nombre d'imageries d'évaluation = {attendu:.0f} ± {TOLERANCE_IMAGERIES}", abs(n_im - attendu) <= TOLERANCE_IMAGERIES,
        f"{n_im} imageries (classes -1 / +1 : {sum(i['val'] == -1 for i in ana['imageries'])} / {sum(i['val'] == 1 for i in ana['imageries'])}) sur {evp['n'] / sf / 60:.1f} min")
    return c


# ================================================================ affichage
def afficher_controles(lignes):
    for nom, statut, det in lignes:
        print(f"  [{statut}] {nom} : {det}")


def tableau(res, extra, lettres):
    print(f"\n{'sujet':<6}{'justes %':>9}{'mauvais %':>10}{'sans rép.%':>11}{'fausses/min':>12}{'hasard %':>9}{'seuil':>7}{'fa cal.':>8}{'AUC cal.':>9}{'AUC éval.':>10}{'repos min':>10}")
    for s in lettres:
        r, e = res[s]["R1"], extra[s]
        print(f"{s:<6}{r['justes']:>9.1f}{r['mauvais_cote']:>10.1f}{r['sans_reponse']:>11.1f}{r['fausses_min']:>12.2f}{r['hasard']:>9.1f}{r['seuil']:>7.3f}"
              f"{e['fa_cal']:>8.2f}{e['auc_cal']:>9.3f}{e['auc_eval']:>10.3f}{e['minutes_repos_eval']:>10.1f}")
    m = {k: np.mean([res[s]["R1"][k] for s in lettres]) for k in ("justes", "mauvais_cote", "sans_reponse", "fausses_min", "hasard")}
    print(f"{'moy.':<6}{m['justes']:>9.1f}{m['mauvais_cote']:>10.1f}{m['sans_reponse']:>11.1f}{m['fausses_min']:>12.2f}{m['hasard']:>9.1f}")


def afficher_details(res, extra, lettres):
    print("\n--- R1 : décomposition par sujet (commandes, hors des taux jugés : neutre, pause) ---")
    print(f"{'sujet':<6}{'fausses':>8}{'traîne':>7}{'doublons':>9}{'neutre':>7}{'pause':>6}{'non voulues/min':>16}{'perdues bloc.':>14}{'(neutre/traîne/repos/pause/mains)':>36}{'fa pause/min':>13}")
    for s in lettres:
        r = res[s]["R1"]
        print(f"{s:<6}{r['fausses_n']:>8}{r['traine_n']:>7}{r['doublons_n']:>9}{r['neutre_n']:>7}{r['pause_n']:>6}{r['non_voulues_min']:>16.2f}{r['perdues_blocage']:>14}"
              f"{'(' + '/'.join(str(r['perdues_par_' + z]) for z in ZONES) + ')':>36}{r['fa_pause_min']:>13.2f}")
    print("\n--- R1 : justes selon la durée de l'imagerie, latence, minutes de repos comptées ---")
    for s in lettres:
        r = res[s]["R1"]
        print(f"  {s} : justes <= 3 s {fmt(r['justes_court'])} % (n={r['n_court']}) ; > 3 s {fmt(r['justes_long'])} % (n={r['n_long']}) ; latence médiane {fmt(r['latence_s'], 2)} s ; "
              f"repos d'évaluation comptés {fmt(r['minutes_repos_comptees'], 1)} min sur {fmt(extra[s]['minutes_repos_eval'], 1)}")
    print("\n--- Repos de calibration qui règle le seuil R1 (minutes ; « compté » = règle de comptage de L0) ---")
    for s in lettres:
        e = extra[s]
        print(f"  {s} : `situer` telle quelle {fmt(e['repos_cal_min'], 1)} min, comptées {fmt(e['repos_cal_compte_min'], 2)} dont {fmt(e['repos_cal_compte_pauses_min'], 2)} dans les pauses de calibration ou avant le 1er indice ; "
              f"R1hp (hors pauses, information) : {fmt(e['repos_cal_hp_min'], 1)} min, comptées {fmt(e['repos_cal_compte_hp_min'], 2)} ; fausses/min sur le repos de calibration : R1 {fmt(e['fa_cal'], 2)}, R1hp {fmt(e['fa_cal_hp'], 2)}")
    print("\n--- Autres lignes (information et diagnostic) : fausses/min | justes % (hasard %) ---")
    noms = list(res[lettres[0]].keys())
    print(f"{'ligne':<6}" + "".join(f"{s:>20}" for s in lettres) + f"{'moyenne':>20}")
    for nom in noms:
        cases = [f"{res[s][nom]['fausses_min']:.2f} | {res[s][nom]['justes']:.1f} ({res[s][nom]['hasard']:.0f})" for s in lettres]
        moy = f"{np.mean([res[s][nom]['fausses_min'] for s in lettres]):.2f} | {np.mean([res[s][nom]['justes'] for s in lettres]):.1f}"
        print(f"{nom:<6}" + "".join(f"{c:>20}" for c in cases) + f"{moy:>20}")
    print("  R0 = seuil 0,5 ; R1hp = seuil appris HORS pauses de calibration (information, ancien P2) ; C<b> = seuil choisi APRÈS COUP sur le repos de l'évaluation (diagnostic, jamais jugé).")
    print("\n--- Minutes par zone (période notée) ---")
    for s in lettres:
        e = extra[s]
        print(f"  {s} : " + ", ".join(f"{z} {e['min_' + z]:.1f}" for z in ZONES) + f" ; {e['n_imageries']} imageries ; côté bien lu {e['signe_pct']:.1f} % ; temps de décodage {e['secondes']:.0f} s")


def ecrire_csv(res, extra, sortie):
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    rows = []
    for s, lignes in res.items():
        for ligne, mesures in lignes.items():
            rows += [(s, ligne, k, float(v)) for k, v in mesures.items()]
        rows += [(s, "info", k, float(v)) for k, v in extra[s].items() if isinstance(v, (int, float, np.floating, np.integer, bool))]
    fichier = sortie / "resultats_banc_essai_test13.csv"
    pd.DataFrame(rows, columns=["sujet", "ligne", "mesure", "valeur"]).to_csv(fichier, index=False)
    return fichier


# ================================================================ mode --sujets
def charger_sujet(lettre, dossier):
    f_cal, f_ev, f_etq = chemins(dossier, lettre)
    cal, ev = lire_calibration(f_cal), lire_evaluation(f_ev)
    etq = lire_etiquettes(f_etq) if f_etq.exists() else None
    evp = preparer_evaluation(lettre, ev, etq)
    evp["classes_ev"] = ev["classes"] or None
    evp["clab_ev"] = ev["clab"]
    return cal, evp


def sujets(dossier, sortie, lettres, n_canaux=N_CANAUX):
    t0 = time.time()
    print("=== 0. CONTRÔLES (étape A : fichiers) ===")
    statut, det = controle_parite()
    controles, charges = [(f"parité bench_utils v2", statut, det)], {}
    for s in lettres:
        try:
            charges[s] = charger_sujet(s, dossier)
            controles += controles_donnees(s, charges[s][0], charges[s][1], cfg_sujet(charges[s][0]["classes"]), n_canaux)
        except ErreurLecture as e:
            controles.append((f"sujet {s} : fichiers", ECHEC, str(e)))
    controles.append(("couverture : 4 sujets sur 4 lus", OK if len(charges) == len(SUJETS) == len(lettres) else ECHEC,
                      f"{len(charges)} lus sur {len(SUJETS)} attendus"))
    afficher_controles(controles)
    if any(st != OK for _, st, _ in controles):
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape A). Rien n'a été décodé. Envoyer cet affichage ; un amendement sera posé avant de continuer.")
        return 1

    print("\n=== 1. DÉCODAGE ET NOTATION (aucune étiquette d'évaluation n'est lue avant d'avoir décodé) ===")
    res, extra, flux_sauve = {}, {}, {}
    for s in lettres:
        cal, evp = charges[s]
        cfg = cfg_sujet(cal["classes"])
        dec = decoder_sujet(cal, evp, cfg)
        lignes, ex, ctx = noter_sujet(dec, evp["lab"], evp["sf"], cfg)
        ex.update({k: dec[k] for k in ("fa_cal", "fa_cal_hp", "auc_cal", "repos_cal_min", "repos_cal_hp_min", "repos_cal_compte_min", "repos_cal_compte_pauses_min",
                                       "repos_cal_compte_hp_min", "futur", "ecart_grille", "secondes", "seuil_r1", "seuil_r1hp")})
        res[s], extra[s] = lignes, ex
        flux_sauve[s] = {"u": dec["u"], "p_det": dec["p_det"], "p1": dec["p1"], "zone": ctx["zone"].astype(str), "essai": ctx["essai"],
                         "periode": ctx["periode"], "tirs_r1": ctx.pop("tirs_r1"), "est_note": ctx["est_note"]}
        print(f"  sujet {s} : classes {dec['classes']}, {dec['n_essais_cal']} essais de calibration, {ex['n_imageries']} imageries d'évaluation, "
              f"seuil R1 {dec['seuil_r1']:.3f}, décodé en {dec['secondes'] / 60:.1f} min")
        del dec, ctx, lignes

    print("\n=== 0. CONTRÔLES (étape B : calculés) ===")
    ctl = []
    for s in lettres:
        e = extra[s]
        ctl += [(f"sujet {s} : causalité du flux d'évaluation", OK if e["futur"] < 1e-8 else ECHEC, f"écart {e['futur']:.1e} (< 1e-8)"),
                (f"sujet {s} : grille des décisions = grille nominale", OK if e["ecart_grille"] == 0 else ECHEC, f"écart {e['ecart_grille']:.1e}"),
                (f"sujet {s} : repos de calibration >= {REPOS_CAL_MIN} min", OK if e["repos_cal_min"] >= REPOS_CAL_MIN else ECHEC,
                 f"{e['repos_cal_min']:.1f} min (`situer` telle quelle ; hors pauses de calibration : {e['repos_cal_hp_min']:.1f})"),
                (f"sujet {s} : fausses/min du seuil sur ce repos", OK if e["fa_cal"] <= bu.REGLAGES.cible_fa + TOLERANCE_FA_CAL else ECHEC, f"{e['fa_cal']:.2f} (<= {bu.REGLAGES.cible_fa + TOLERANCE_FA_CAL:.2f})"),
                (f"sujet {s} : chaque décision dans exactement une zone", OK if e["zones_ok"] else ECHEC, f"{sum(e['min_' + z] for z in ZONES):.1f} min notées"),
                (f"sujet {s} : hasard décalage 0 = mesure directe", OK if abs(res[s]["R1"]["controle_hasard_zero"]) < 1e-9 else ECHEC, f"écart {res[s]['R1']['controle_hasard_zero']:.1e}")]
    n_signe = sum(extra[s]["signe_pct"] >= 50 for s in lettres)
    ctl.append(("signe des classes : côté bien lu >= 50 % pour >= 3 sujets sur 4", OK if n_signe >= 3 else ECHEC,
                ", ".join(f"{s} {extra[s]['signe_pct']:.1f} %" for s in lettres)))
    afficher_controles(ctl)
    if any(st != OK for _, st, _ in ctl):
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape B). Résultats écrits pour audit seulement.")
        verdict_ok = False
    else:
        verdict_ok = True

    fichier = ecrire_csv(res, extra, sortie)
    for s, d in flux_sauve.items():
        np.savez_compressed(Path(sortie) / f"flux13_sujet{s}.npz", **d)
    tableau(res, extra, lettres)
    afficher_details(res, extra, lettres)
    print(f"\nCSV : {fichier}  ({(time.time() - t0) / 60:.1f} min au total)")
    if verdict_ok:
        fa = [res[s]["R1"]["fausses_min"] for s in lettres]
        ju = [res[s]["R1"]["justes"] for s in lettres]
        print(f"\n=== VERDICT (critères figés) : {verdict(fa, ju)}{' — AVEC RÉSERVE (voir ci-dessous)' if reserves(extra, lettres) else ''} ===")
        print(f"fausses/min : moyenne {np.mean(fa):.2f} ({', '.join(f'{s} {v:.2f}' for s, v in zip(lettres, fa))}) ; sujets <= {CIBLE_TIENT} : {sum(v <= CIBLE_TIENT + 1e-9 for v in fa)}/{len(fa)} ; "
              f"justes moyens {np.mean(ju):.1f} % (hasard moyen {np.mean([res[s]['R1']['hasard'] for s in lettres]):.1f} %)")
        for s in reserves(extra, lettres):
            print(f"RÉSERVE : sujet {s} : seul {extra[s]['repos_cal_compte_min']:.2f} min de repos de calibration est COMPTÉ (< {RESERVE_REPOS_COMPTE_MIN} min) : "
                  f"le seuil de ce sujet n'a pas pu être réglé sur la cible de {bu.REGLAGES.cible_fa} fausse/min ; lire le verdict avec cette réserve.")
        return 0
    return 2


# ================================================================ mode --inventaire
def resume_valeurs(v):
    u, n = np.unique(v[~np.isnan(v)], return_counts=True)
    s = {f"{x:g}": int(c) for x, c in zip(u, n)}
    if np.isnan(v).any():
        s["NaN"] = int(np.isnan(v).sum())
    return s


def stat(a, n=2):
    a = np.asarray(a, float)
    return "—" if not len(a) else f"min {a.min():.{n}f} / méd. {np.median(a):.{n}f} / max {a.max():.{n}f}"


def segments_nan(brut):
    """(début, durée en échantillons) de chaque plage de NaN, et valeurs voisines (avant, après)."""
    nan = np.isnan(brut)
    chg = np.flatnonzero(np.diff(nan.astype(int)) != 0) + 1
    deb, fin = np.r_[0, chg], np.r_[chg, len(nan)]
    sel = nan[deb]
    out = []
    for a, b in zip(deb[sel], fin[sel]):
        out.append((a, b - a, brut[a - 1] if a > 0 else None, brut[b] if b < len(brut) else None))
    return out


def inventaire_sujet(lettre, dossier):
    cfg0 = bu.REGLAGES
    f_cal, f_ev, f_etq = chemins(dossier, lettre)
    print(f"\n==================== SUJET {lettre} ====================")
    try:
        cal = lire_calibration(f_cal)
    except ErreurLecture as e:
        print(f"CALIBRATION : {e}")
        cal = None
    if cal is not None:
        cfg = cfg_sujet(cal["classes"]) if len(cal["classes"]) == 2 else cfg0
        sf = cal["sf"]
        print(f"CALIBRATION {cal['fichier']} : variables {cal['variables']}, cnt {cal['forme_brute']} {cal['dtype']}, signal (canaux, échantillons) {cal['x'].shape}, "
              f"{cal['x'].shape[1] / sf / 60:.2f} min à {sf:g} Hz, non finis : {int((~np.isfinite(cal['x'])).sum())}")
        print(f"  nfo champs {cal['champs_nfo']} ; classes {cal['classes']} ; {len(cal['clab'])} canaux, premiers {cal['clab'][:4]}, derniers {cal['clab'][-2:]}")
        print(f"  mrk champs {cal['champs_mrk']} ; className {cal['classes_mrk'] or 'absent'} ; pos : {len(cal['pos'])} repères, de {cal['pos'].min()} à {cal['pos'].max()} "
              f"(premiers {cal['pos'][:3].tolist()}) ; y : {resume_valeurs(cal['y'])}")
        if len(cal["classes"]) == 2:
            print(f"  CORRESPONDANCE (convention de la description : -1 = classe un, +1 = classe deux) : y=-1 -> nfo.classes[0] = '{cal['classes'][0]}' ; y=+1 -> nfo.classes[1] = '{cal['classes'][1]}'")
        m = len(cal["pos"]) // 2
        print(f"  classe -1 par moitié (essais 1-{m} / {m + 1}-{len(cal['pos'])}) : {[int((cal['y'][a:b] == -1).sum()) for a, b in ((0, m), (m, len(cal['y'])))]} sur {m} + {len(cal['pos']) - m}")
        ecarts = np.diff(cal["pos"]) / sf
        ordin = ecarts[ecarts <= PAUSE_S]
        print(f"  écarts entre repères (s) : tous {stat(ecarts)} ; <= {PAUSE_S} s : {stat(ordin)} (n={len(ordin)}) ; > {PAUSE_S} s (pauses) : {np.round(ecarts[ecarts > PAUSE_S], 1).tolist()}")
        print(f"  1er indice à {(cal['pos'][0] - 1) / sf:.1f} s ; dernier indice à {(cal['pos'][-1] - 1) / sf:.1f} s, fin du signal à {cal['x'].shape[1] / sf:.1f} s")
        try:
            ses = session_calibration(cal, cfg, signal=False)
            flux = grille_decisions(longueurs(ses), cfg)
            zb, _ = bu.situer(flux, ses, cfg)
            zc = zone_calibration(flux, ses, zb, cfg)
            periode = bu.periode_notee(flux, ses, cfg)[0]
            mn = lambda masque: masque.sum() * cfg.pas_s / 60
            print(f"  runs coupés : {[float(round(r['n'] / sf / 60, 2)) for r in ses['runs']]} min, essais par run {np.bincount(ses['run']).tolist()}")
            print(f"  ZONE « repos » de calibration produite par `situer()` (ligne R1 : telle quelle, grille de {len(flux['u'])} décisions) : "
                  f"{mn(zb == 'repos'):.2f} min en tout, {mn((zb == 'repos') & periode):.2f} min dans la période notée")
            print(f"    dont pauses de calibration (écart entre repères > {PAUSE_S} s) et temps avant le 1er indice : {mn((zb == 'repos') & (zc == 'pause') & periode):.2f} min notées ; "
                  f"hors pauses (ligne R1hp, information) : {mn((zc == 'repos') & periode):.2f} min notées")
            print(f"    zones (période notée, min) : mains {mn((zb == 'mains') & periode):.2f}, traîne {mn((zb == 'traine') & periode):.2f}, repos {mn((zb == 'repos') & periode):.2f}")
        except (ValueError, KeyError) as e:
            print(f"  zones de calibration : impossible ({e})")
    try:
        ev = lire_evaluation(f_ev)
    except ErreurLecture as e:
        print(f"ÉVALUATION : {e}")
        return
    sf = ev["sf"]
    print(f"ÉVALUATION {ev['fichier']} : variables {ev['variables']} (mrk présent : {ev['a_mrk']}), cnt {ev['forme_brute']} {ev['dtype']}, signal {ev['x'].shape}, "
          f"{ev['x'].shape[1] / sf / 60:.2f} min à {sf:g} Hz, non finis : {int((~np.isfinite(ev['x'])).sum())}")
    print(f"  classes {ev['classes']} ({'identiques à la calibration' if cal is not None and ev['classes'] == cal['classes'] else 'DIFFÉRENTES de la calibration ou absentes'}) ; "
          f"canaux {'identiques' if cal is not None and ev['clab'] == cal['clab'] else 'DIFFÉRENTS ou non comparables'}")
    try:
        etq = lire_etiquettes(f_etq)
    except ErreurLecture as e:
        print(f"ÉTIQUETTES : {e}")
        return
    n_full = ev["x"].shape[1]
    print(f"ÉTIQUETTES {etq['fichier']} : variables {etq['variables']}, lue : `{etq['variable']}`, forme brute {etq['forme_brute']} {etq['dtype']}, longueur {len(etq['brut'])} "
          f"(signal {n_full} -> rapport {len(etq['brut']) / n_full:.4f})")
    print(f"  RÉPARTITION EXACTE des valeurs : {resume_valeurs(etq['brut'])}")
    nans = segments_nan(etq["brut"])
    if nans:
        print(f"  NaN : {len(nans)} plage(s), {sum(d for _, d, _, _ in nans)} échantillons à 1000 Hz ({sum(d for _, d, _, _ in nans) / 1000:.1f} s) ; "
              f"premières plages (début s, durée s, valeur avant, valeur après) : "
              f"{[(round(float(a) / 1000, 1), round(float(d) / 1000, 1), v0, v1) for a, d, v0, v1 in nans[:6]]}")
    evp = preparer_evaluation(lettre, ev, etq)
    lab = evp["lab_full"]
    if lab is None:
        print(f"  longueur ni égale au signal ni 10 fois plus grande : alignement impossible (amendement requis). Fin de l'inventaire pour ce sujet.")
        return
    print(f"  alignement : rapport {evp['ratio']} (1 échantillon sur 10 si 10) ; limite des organisateurs pour ce sujet : "
          f"{str(evp['limite']) + ' échantillons' if evp['limite'] else 'aucune'} -> partie jugée {evp['n']} ({evp['n'] / sf / 60:.2f} min)")
    nan_jug, nan_hors = int(np.isnan(evp["lab"]).sum()), int(np.isnan(lab).sum()) - int(np.isnan(evp["lab"]).sum())
    print(f"  valeurs dans la partie jugée : {resume_valeurs(evp['lab'])} ; NaN hors partie jugée : {nan_hors}")
    if not set(np.unique(lab[~np.isnan(lab)]).tolist()) <= {-1.0, 0.0, 1.0}:
        print("  valeurs hors {-1, 0, +1} : fin de l'inventaire pour ce sujet.")
        return
    classes_inv = cal["classes"] if cal is not None and len(cal["classes"]) == 2 else ["-1", "+1"]
    cfg = cfg_sujet(classes_inv)

    def typologie(l, titre):
        ana = analyser_etiquettes(l, sf, cfg)
        print(f"  TYPOLOGIE DES NaN, {titre} : {len(ana['nan'])} plages ; " + " ; ".join(
            f"{t} {sum(x['type'] == t for x in ana['nan'])}" + (f" ({stat([x['duree_s'] for x in ana['nan'] if x['type'] == t], 2)})" if t in ("consigne", "stop", "pause", "début", "fin") and any(x['type'] == t for x in ana['nan']) else "")
            for t in TYPES_NAN if any(x["type"] == t for x in ana["nan"])))
        if ana["anomalies"]:
            print(f"    !!! {len(ana['anomalies'])} NaN ou imagerie ANORMAUX (le mode --sujets s'arrêtera : amendement requis) : {ana['anomalies'][:5]}")
        im = ana["imageries"]
        suites = {t: sum(i["suite"] == t for i in im) for t in ("stop", "pause", "consigne", "fin", "tronquée", "anormal")}
        print(f"    imageries {len(im)} (classe -1 : {sum(i['val'] == -1 for i in im)}, classe +1 : {sum(i['val'] == 1 for i in im)}) ; ce qui suit chaque imagerie : "
              + ", ".join(f"{t} {v}" for t, v in suites.items() if v) + " (consigne = enchaînée à l'imagerie suivante sans repos)")
        complet = [i for i in im if i["suite"] != "tronquée"]
        d = np.array([(i["fin"] - i["debut"]) / sf for i in complet])
        print(f"    durée RÉELLE d'imagerie (suite étiquetée + 1,0 s) : {stat(d)} ; histogramme [<1,5 ; 1,5-3 ; 3-5 ; 5-8 ; >8] : {np.histogram(d, [0, 1.5, 3, 5, 8, 1e9])[0].tolist()}")
        iv = np.array(ana["intervalles"])
        print(f"    périodes sans commande (fin d'imagerie -> début de la suivante, hors pauses longues) : {stat(iv[iv > TOLERANCE_NAN_S])} (n={int((iv > TOLERANCE_NAN_S).sum())}) + {int((iv <= TOLERANCE_NAN_S).sum())} enchaînements directs ; "
              f"suites de zéros (NaN exclus) : {stat(ana['zeros'])}, > {PAUSE_S} s : {int((np.array(ana['zeros']) > PAUSE_S + 1e-6).sum())}")
        return ana

    ana_full = typologie(lab, "fichier complet")
    if evp["limite"]:
        ana = typologie(evp["lab"], "partie jugée")
    else:
        ana = ana_full
    attendu = {"début": 1, "consigne": 240, "stop": 232, "pause": 3, "fin": 1}
    obtenu = {t: sum(x["type"] == t for x in ana_full["nan"]) for t in attendu}
    ecarts = {t: (obtenu[t], attendu[t]) for t in attendu if obtenu[t] != attendu[t]}
    cl = (sum(i["val"] == -1 for i in ana_full["imageries"]), sum(i["val"] == 1 for i in ana_full["imageries"]))
    print("  RECOUPEMENT avec l'analyse du 2026-12-22 (fichier complet : début 1, consigne 240, stop 232, pause 3, fin 1 ; 240 imageries 120/120) : "
          + ("CONFORME" if not ecarts and not ana_full["anomalies"] and cl == (120, 120) else f"ÉCART {ecarts} classes {cl} anomalies {len(ana_full['anomalies'])}"))
    ses_ev = session_signal_evaluation(evp["x"], sf, cfg, signal=False)
    g = grille_decisions(longueurs(ses_ev), cfg)
    zone, essai = zones_depuis(ana, g["u"], sf)
    ses_l = session_etiquettes(ana, sf, classes_inv)
    periode = bu.periode_notee(g, ses_l, cfg)[0] if len(ses_l["t_s"]) > cfg.n_calib else np.ones(len(g["u"]), bool)
    print(f"  ZONES d'évaluation (grille nominale de {len(g['u'])} décisions, période notée, min) : "
          + ", ".join(f"{z} {((zone == z) & periode).sum() * cfg.pas_s / 60:.2f}" for z in ZONES) + f" ; {int(periode.sum())} décisions dans la période notée")
    notees = np.arange(cfg.n_calib, len(ses_l["t_s"]))
    n_mains = np.array([int(((zone == "mains") & (essai == k)).sum()) for k in notees])
    print(f"  décisions `mains` par imagerie notée : 0 -> {int((n_mains == 0).sum())}, 1 -> {int((n_mains == 1).sum())}, 2 -> {int((n_mains == 2).sum())}, >= 3 -> {int((n_mains >= 3).sum())} "
          f"(sur {len(notees)}) ; décisions `neutre` : {((zone == 'neutre') & periode).sum()} ({((zone == 'neutre') & periode).sum() * cfg.pas_s / 60:.2f} min). "
          f"Rappel : une commande en `neutre` déclenche aussi le délai de {cfg.refractaire_s:g} s ; le mode --sujets les compte et compte les imageries perdues par blocage.")


def inventaire(dossier):
    print(f"=== INVENTAIRE de {dossier} (aucun modèle n'est appris, rien n'est décodé) ===")
    existants = sorted(p.name for p in Path(dossier).glob("*")) if Path(dossier).exists() else []
    print(f"fichiers présents ({len(existants)}) : {existants}")
    lu = Path(dossier) / "read_me.txt"
    if lu.exists():
        print("read_me.txt :", lu.read_text(errors="replace").strip().replace("\n", " | ")[:600])
    for s in SUJETS:
        try:
            inventaire_sujet(s, dossier)
        except Exception as e:                      # l'inventaire ne doit JAMAIS s'arrêter sur un sujet : on affiche et on continue
            print(f"\n!!! sujet {s} : l'inventaire a rencontré {type(e).__name__} : {e}")
    return 0


# ================================================================ mode --autotest (simulation)
def etiquettes_simulees(rng, sf, n_imag=240):
    """Étiquettes vraies simulées avec la structure RÉELLE du jeu (inventaire du 2026-12-22) : NaN de 31,9 s au début puis 4,6 s de repos ;
    chaque imagerie (durée réelle 1,5 à 8,0 s) commence par 1,0 s de NaN (consigne) ; elle est suivie de 1,0 s de NaN (stop) puis de zéros
    (période sans commande de 1,5 à 8,0 s), SAUF 4 enchaînements directs (consigne de l'imagerie suivante tout de suite, classe quelconque)
    et 3 pauses de 36 à 39 s de NaN (suivies de 0,4 à 8,4 s de zéros) ; NaN de 4,6 s à la fin. Retourne (étiquettes avec NaN, tâche sans NaN
    pour planter le signal : la tâche commence avec la plage de consigne, comme l'imagerie réelle)."""
    ordre = rng.permutation([-1] * (n_imag // 2) + [1] * (n_imag // 2))
    directes = set(rng.choice(np.arange(5, n_imag - 5), 4, replace=False).tolist())
    pauses = set(rng.choice([k for k in range(20, n_imag - 20) if k not in directes], 3, replace=False).tolist())
    morceaux = [("nan", 31.9, 0), (0, 4.6, 0)]                      # (valeur de l'étiquette, durée en s, valeur de la tâche)
    for k in range(n_imag):
        v, duree = int(ordre[k]), round(rng.uniform(1.5, 8.0), 2)
        morceaux += [("nan", 1.0, v), (v, round(duree - 1.0, 2), v)]
        if k == n_imag - 1:
            morceaux.append(("nan", 4.6, 0))
        elif k in directes:
            continue
        elif k in pauses:
            morceaux += [("nan", round(rng.uniform(36.0, 39.0), 2), 0), (0, round(rng.uniform(0.4, 8.4), 2), 0)]
        else:
            morceaux += [("nan", 1.0, 0), (0, round(rng.uniform(1.5, 8.0) - 1.0, 2), 0)]
    lab = np.concatenate([np.full(int(round(d * sf)), np.nan if v == "nan" else float(v)) for v, d, _ in morceaux])
    tache = np.concatenate([np.full(int(round(d * sf)), t) for _, d, t in morceaux])
    return lab, tache


def fabriquer_sujet(graine, classes, n_canaux=8, effet=2.0, sf=FS):
    """Sujet simulé à l'échelle réelle (200 essais de calibration dont 13 pauses de 30 s, ~41 min d'évaluation à la structure réelle des
    étiquettes), signal planté : un canal devient plus fort pendant l'imagerie de chaque classe (canal 0 pour la classe -1, canal 1 pour la
    classe +1). Les formats imitent la description du jeu."""
    rng = np.random.default_rng(graine)
    pos, t = [], 20.9
    for k in range(200):
        pos.append(int(round(t * sf)) + 1)                    # positions MATLAB (1 = 1er échantillon)
        t += 8.0 + (22.0 if (k + 1) % 15 == 0 else 0.0)
    y = np.concatenate([rng.permutation([-1] * 50 + [1] * 50) for _ in range(2)]).astype(float)
    n_cal = int(round((t + 2.0) * sf))
    lab_cal = np.zeros(n_cal, int)
    for p0, yy in zip(pos, y):
        lab_cal[p0 - 1:p0 - 1 + int(4 * sf)] = int(yy)
    lab_ev, tache_ev = etiquettes_simulees(rng, sf)

    A = rng.standard_normal((n_canaux, n_canaux)) * 0.4 + 1.5 * np.eye(n_canaux)       # même mélange en calibration et en évaluation

    def signal(tache):
        n = len(tache)
        src = rng.standard_normal((n_canaux, n))
        src[0] *= np.where(tache == -1, effet, 1.0)
        src[1] *= np.where(tache == 1, effet, 1.0)
        return np.clip(np.rint(A @ src * 300), -30000, 30000).astype(np.int16).T

    return {"cnt_cal": signal(lab_cal), "pos": np.asarray(pos, float), "y": y, "cnt_ev": signal(tache_ev), "lab_ev": lab_ev,
            "classes": list(classes), "clab": [f"C{i}" for i in range(n_canaux)], "sf": float(sf)}


def ecrire_fichiers(dossier, lettre, s, ratio=10, nom_variable="true_y", nan_depuis=None, fond_etq=0.0, ecrire_etq=True):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    nfo = {"name": f"sim{lettre}", "fs": s["sf"], "clab": np.array(s["clab"], dtype=object), "classes": np.array(s["classes"], dtype=object),
           "xpos": np.zeros(len(s["clab"])), "ypos": np.zeros(len(s["clab"]))}
    f_cal, f_ev, f_etq = chemins(dossier, lettre)
    savemat(str(f_cal), {"cnt": s["cnt_cal"], "mrk": {"pos": s["pos"], "y": s["y"]}, "nfo": nfo})
    savemat(str(f_ev), {"cnt": s["cnt_ev"], "nfo": nfo})
    if ecrire_etq:
        lab = s["lab_ev"].astype(float) + fond_etq
        if nan_depuis is not None:
            lab[nan_depuis:] = np.nan
        savemat(str(f_etq), {nom_variable: np.repeat(lab, ratio)[None, :]})


class Test:
    def __init__(self):
        self.lignes, self.echecs = [], 0

    def verifier(self, nom, ok, detail=""):
        self.echecs += 0 if ok else 1
        self.lignes.append((nom, ok))
        print(f"  [{'OK' if ok else 'ÉCHEC'}] {nom}" + (f" : {detail}" if detail else ""))


def lab_depuis(sf, morceaux):
    """Étiquettes faites à la main : liste de (valeur ou 'nan', durée en s)."""
    return np.concatenate([np.full(int(round(d * sf)), np.nan if v == "nan" else float(v)) for v, d in morceaux])


def test_zones(T):
    print("\n--- 1. zones d'évaluation avec les NaN des organisateurs (étiquettes faites à la main, 10 Hz) ---")
    cfg = bu.REGLAGES
    sf, N = 10.0, "nan"
    morceaux = [(N, 3.0), (0, 4.0), (N, 1.0), (1, 3.0), (N, 1.0), (0, 5.0), (N, 1.0), (-1, 0.5), (N, 1.0), (0, 1.5),
                (N, 1.0), (1, 2.0), (N, 1.0), (-1, 2.0), (N, 1.0), (-1, 2.0), (N, 12.0), (0, 3.0), (N, 1.0), (1, 2.0), (N, 1.0), (0, 9.0), (N, 1.0), (1, 1.0)]
    lab = lab_depuis(sf, morceaux)
    ana = analyser_etiquettes(lab, sf, cfg)
    T.verifier("60 s d'étiquettes avec toutes les transitions réelles : aucune anomalie", not ana["anomalies"] and len(lab) == 600, str(ana["anomalies"][:2]))
    types = {t: sum(x["type"] == t for x in ana["nan"]) for t in TYPES_NAN}
    T.verifier("plages de NaN rangées : début 1, consigne 7 (dont 2 enchaînées), stop 3, pause 1, fin 0", types == {"début": 1, "consigne": 7, "stop": 3, "pause": 1, "fin": 0, "anormal": 0}, str(types))
    im = [(i["val"], i["debut"] / sf, i["mains"] / sf, i["fin"] / sf, i["suite"]) for i in ana["imageries"]]
    attendu_im = [(1, 7.0, 8.0, 11.0, "stop"), (-1, 17.0, 18.0, 18.5, "stop"), (1, 21.0, 22.0, 24.0, "consigne"), (-1, 24.0, 25.0, 27.0, "consigne"),
                  (-1, 27.0, 28.0, 30.0, "pause"), (1, 45.0, 46.0, 48.0, "stop"), (1, 58.0, 59.0, 60.0, "tronquée")]
    T.verifier("7 imageries : début réel = début du NaN de consigne, durée réelle = suite étiquetée + 1,0 s, 2 enchaînées (opposée puis même classe), 1 tronquée",
               im == attendu_im, "" if im == attendu_im else f"\n    obtenu  {im}\n    attendu {attendu_im}")
    T.verifier("périodes sans commande (fin d'imagerie -> début de la suivante) 6,0 / 2,5 / 0 / 0 / 10,0 s (la pause longue est exclue) ; suites de zéros 4,0 / 5,0 / 1,5 / 3,0 / 9,0 s",
               np.allclose(ana["intervalles"], [6.0, 2.5, 0.0, 0.0, 10.0]) and np.allclose(ana["zeros"], [4.0, 5.0, 1.5, 3.0, 9.0]), f"{ana['intervalles']} {ana['zeros']}")
    sl = session_etiquettes(ana, sf, ("left", "foot"))
    T.verifier("pseudo-session des imageries : instants de début (début du NaN de consigne) 7, 17, 21, 24, 27, 45, 58 s ; durées réelles 4,0 / 1,5 / 3,0 / 3,0 / 3,0 / 3,0 / 2,0 s ; côté par nom de classe",
               np.allclose(sl["t_s"], [7, 17, 21, 24, 27, 45, 58]) and np.allclose(sl["duree_s"], [4.0, 1.5, 3.0, 3.0, 3.0, 3.0, 2.0])
               and sl["classe"].tolist() == ["foot", "left", "foot", "left", "left", "foot", "foot"] and sl["val"].tolist() == [1, -1, 1, -1, -1, 1, 1],
               f"{sl['t_s'].tolist()} {sl['duree_s'].tolist()} {sl['classe'].tolist()}")
    u = np.arange(0.5, 60.0 + 1e-9, 0.5)
    zone, essai = zones_evaluation(lab, sf, u, cfg)
    attendu = ("p" * 6 + "r" * 8 + "n" * 2 + "m" * 6 + "t" * 4 + "r" * 8 + "n" * 2 + "m" * 1 + "t" * 4 + "r" * 1 + "n" * 2 + "m" * 4 + "n" * 2 + "m" * 4
               + "n" * 2 + "m" * 4 + "p" * 24 + "r" * 6 + "n" * 2 + "m" * 4 + "t" * 4 + "p" * 16 + "n" * 2 + "m" * 2)
    lettre = {"repos": "r", "neutre": "n", "mains": "m", "traine": "t", "pause": "p"}
    obtenu = "".join(lettre[z] for z in zone)
    T.verifier("120 décisions rangées comme attendu (neutre = NaN de consigne, traîne = NaN de stop + 1,0 s de zéros, pause = NaN longs et zéros > 8,5 s, pas de traîne après une pause)",
               obtenu == attendu, "" if obtenu == attendu else f"\n    obtenu  {obtenu}\n    attendu {attendu}")
    e_att = ([-1] * 6 + [-1] * 8 + [0] * 2 + [0] * 6 + [0] * 4 + [-1] * 8 + [1] * 2 + [1] * 1 + [1] * 4 + [-1] * 1 + [2] * 2 + [2] * 4 + [3] * 2 + [3] * 4
             + [4] * 2 + [4] * 4 + [-1] * 24 + [-1] * 6 + [5] * 2 + [5] * 4 + [5] * 4 + [-1] * 16 + [6] * 2 + [6] * 2)
    T.verifier("numéros d'imagerie (neutre, mains et traîne portent le numéro de leur imagerie ; repos et pause = -1)", essai.tolist() == e_att)
    # plages de NaN : tolérance de 0,05 s autour de 1,0 s (100 Hz)
    for d, ok in ((1.0, True), (1.04, True), (0.96, True), (1.06, False), (0.94, False)):
        a = analyser_etiquettes(lab_depuis(100.0, [(N, 5.0), (0, 3.0), (N, d), (1, 2.0), (N, 1.0), (0, 4.0)]), 100.0, cfg)
        T.verifier(f"NaN de consigne de {d} s : {'accepté' if ok else 'refusé'} (tolérance 0,05 s)", (not a["anomalies"]) == ok, str(a["anomalies"][:1]))
    for d, ok in ((1.0, True), (1.5, False), (2.0, False), (2.1, True)):
        a = analyser_etiquettes(lab_depuis(100.0, [(N, 5.0), (0, 3.0), (N, 1.0), (1, 2.0), (N, d), (0, 4.0)]), 100.0, cfg)
        T.verifier(f"NaN de {d} s après une imagerie : {'accepté (' + ('stop' if d == 1.0 else 'pause') + ')' if ok else 'refusé (durée intermédiaire ou pas > 2,0 s)'}",
                   (not a["anomalies"]) == ok, str(a["anomalies"][:1]))
    refuses = {
        "NaN de 1,0 s au milieu d'un repos (0, 0)": [(N, 5.0), (0, 3.0), (N, 1.0), (1, 2.0), (N, 1.0), (0, 2.0), (N, 1.0), (0, 2.0), (N, 1.0), (-1, 2.0), (N, 1.0), (0, 2.0)],
        "NaN long (12 s) au milieu d'un repos (0, 0)": [(N, 5.0), (0, 3.0), (N, 12.0), (0, 3.0), (N, 1.0), (1, 2.0), (N, 1.0), (0, 2.0)],
        "NaN long (12 s) juste avant une imagerie (0, ±1)": [(N, 5.0), (0, 3.0), (N, 12.0), (1, 2.0), (N, 1.0), (0, 2.0)],
        "imagerie sans NaN de consigne": [(N, 5.0), (0, 3.0), (1, 2.0), (N, 1.0), (0, 3.0)],
        "imagerie suivie directement d'un 0 (sans NaN de fin)": [(N, 5.0), (0, 3.0), (N, 1.0), (1, 2.0), (0, 3.0), (N, 1.0), (-1, 2.0), (N, 1.0), (0, 2.0)],
        "imagerie suivie directement d'une autre (sans NaN)": [(N, 5.0), (0, 3.0), (N, 1.0), (1, 2.0), (-1, 2.0), (N, 1.0), (0, 2.0)],
    }
    for nom, m in refuses.items():
        a = analyser_etiquettes(lab_depuis(10.0, m), 10.0, cfg)
        T.verifier(f"refusé : {nom}", len(a["anomalies"]) >= 1, str(a["anomalies"][:1]))
    a = analyser_etiquettes(np.array([0.0, 1.0, 2.0, np.nan]), 10.0, cfg)
    T.verifier("refusé : valeur hors {-1, 0, +1}", len(a["anomalies"]) == 1 and "valeurs hors" in a["anomalies"][0], str(a["anomalies"]))
    # troncature (sujet a) : TOUTE coupure de ces 60 s doit rester conforme (NaN de fin, imagerie tronquée, coupure dans une pause...)
    mauvais = [c for c in range(1, len(lab) + 1) if analyser_etiquettes(lab[:c], sf, cfg)["anomalies"]]
    T.verifier("troncature : les 600 coupures possibles des étiquettes restent conformes (NaN touchant la fin = `fin`, imagerie tronquée)", not mauvais, str(mauvais[:5]))
    # une imagerie de 1,5 s (NaN de 1,0 s + 0,5 s étiquetée) a toujours 2 décisions `neutre` et 1 décision `mains`, quel que soit l'instant de la grille
    uns = []
    for phase in range(0, 50, 7):
        l3 = lab_depuis(100.0, [(0, 2.0 + phase / 100), (N, 1.0), (1, 0.5), (N, 1.0), (0, 4.0)])
        z3, e3 = zones_evaluation(l3, 100.0, np.arange(0.5, len(l3) / 100 + 1e-9, 0.5), cfg)
        uns.append((int(((z3 == "neutre") & (e3 == 0)).sum()), int(((z3 == "mains") & (e3 == 0)).sum())))
    T.verifier("imagerie la plus courte (1,5 s réelles) : exactement 2 décisions `neutre` et 1 décision `mains`, pour 8 phases de la grille (avant : 0 `mains` pour 26 à 30 imageries)",
               all(x == (2, 1) for x in uns), str(uns))
    for duree, attendu_z in ((8.5, "repos"), (8.6, "pause")):
        lab2 = lab_depuis(sf, [(0, 2.0), (N, 1.0), (1, 1.0), (N, 1.0), (0, duree), (N, 1.0), (-1, 1.0)])
        z2, _ = zones_evaluation(lab2, sf, np.array([5.0 + duree]), cfg)
        T.verifier(f"suite de zéros de {duree} s (NaN exclus) : décision proche de la fin classée `{attendu_z}`",
                   z2[0] == attendu_z and not analyser_etiquettes(lab2, sf, cfg)["anomalies"], z2[0])

    print("\n--- 2. zone de repos de calibration : variante R1hp sans les pauses de calibration (`situer` réelle) ---")
    sf = 10.0
    ses = {"runs": [{"sf": sf, "debut_s": 0.0, "n": 600}], "run": np.zeros(5, int), "t_s": np.array([4.0, 12.0, 20.0, 43.0, 51.0]),
           "classe": np.array(["left_hand", "right_hand"] * 2 + ["left_hand"])}
    flux = {"u": np.arange(0.5, 60.0 + 1e-9, 0.5), "run": np.zeros(120, int)}               # grille complète (sans le démarrage du flux)
    zb, _ = bu.situer(flux, ses, cfg)
    zc = zone_calibration(flux, ses, zb, cfg)
    T.verifier("repos brut de `situer` = 60 décisions (dont 34 dans la longue pause et 8 avant le 1er indice) : c'est le repos de la ligne R1", int((zb == "repos").sum()) == 60, str(int((zb == "repos").sum())))
    T.verifier("repos hors pauses = 18 décisions (4 + 4 + 4 + 6), pauses = 42 : c'est le repos de la ligne R1hp", int((zc == "repos").sum()) == 18 and int((zc == "pause").sum()) == 42,
               f"repos {int((zc == 'repos').sum())}, pause {int((zc == 'pause').sum())}")
    T.verifier("seul le repos change (mains / traîne inchangés)", bool(np.all((zb == zc) | ((zb == "repos") & (zc == "pause")))))


def test_notation(T):
    print("\n--- 3. notation sur une chronologie faite à la main (94 décisions de 0,5 s) ---")
    cfg = bu.REGLAGES
    zone, essai = [], []

    def bloc(z, n, e=-1):
        zone.extend([z] * n)
        essai.extend([e] * n)

    bloc("repos", 6)
    bloc("neutre", 2, 0), bloc("mains", 4, 0), bloc("traine", 4, 0), bloc("repos", 4)
    bloc("neutre", 2, 1), bloc("mains", 6, 1), bloc("traine", 4, 1), bloc("repos", 6)
    bloc("neutre", 2, 2), bloc("mains", 14, 2), bloc("traine", 4, 2), bloc("pause", 8)
    bloc("neutre", 2, 3), bloc("mains", 2, 3), bloc("traine", 4, 3), bloc("repos", 6)
    bloc("neutre", 2, 4), bloc("mains", 4, 4), bloc("traine", 4, 4), bloc("repos", 4)
    zone, essai = np.array(zone, dtype=object), np.array(essai)
    n = len(zone)
    u = 0.5 * (np.arange(n) + 1)
    p_det = np.full(n, 0.1)
    voulues = [1, 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89]
    p_det[voulues] = 0.9
    p_det[[68, 83]] = 0.9                                      # voudraient tirer mais sont bloquées
    p1 = np.full(n, 0.5)
    p1[25], p1[41] = 0.9, 0.8
    ctx = {"u": u, "run": np.zeros(n, int), "zone": zone, "essai": essai, "periode": np.arange(n) >= 16,
           "est_note": np.array([False, True, True, True, True]), "vrai": np.array([0, 1, 0, 1, 0]),
           "onsets": np.array([3.0, 10.0, 19.0, 33.0, 40.0]), "duree_s": np.array([2.5, 4.0, 8.0, 2.0, 3.0]), "p_det": p_det, "p1": p1}
    tirs, comptable = bu.declencher(p_det, 0.5, ctx["run"], u, zone, cfg)
    T.verifier("`declencher` tire exactement aux 12 décisions prévues (tous les 4 s)", np.flatnonzero(tirs).tolist() == voulues, str(np.flatnonzero(tirs).tolist()))
    r = noter(ctx, tirs, comptable, 0.5, cfg)
    attendus = {"justes": 25.0, "mauvais_cote": 25.0, "detection": 50.0, "sans_reponse": 50.0, "fausses_n": 2, "traine_n": 3, "doublons_n": 1, "neutre_n": 1, "pause_n": 1,
                "perdues_blocage": 2, "perdues_par_pause": 1, "perdues_par_neutre": 1, "perdues_par_traine": 0, "perdues_par_repos": 0, "perdues_par_mains": 0,
                "justes_long": 50.0, "justes_court": 0.0, "n_court": 2, "n_long": 2, "latence_s": 3.0, "imageries_notees": 4, "commandes": 12}
    for k, v in attendus.items():
        T.verifier(f"{k} = {v}", abs(r[k] - v) < 1e-9, f"obtenu {r[k]}")
    T.verifier("fausses/min = 2 fausses / 8 décisions comptables (= 4 s) = 30,0", abs(r["fausses_min"] - 30.0) < 1e-9 and abs(r["minutes_repos_comptees"] - 4 / 60) < 1e-12,
               f"{r['fausses_min']}, {r['minutes_repos_comptees']}")
    T.verifier("hasard : décalage 0 = mesure directe (deux codes indépendants)", abs(justes_pour_decalages(ctx, tirs, [0])[0] - r["justes"]) < 1e-9)
    d8_16 = justes_pour_decalages(ctx, tirs, [8, 16])
    T.verifier("hasard : décalages de 8 puis 16 décisions (commande ET côté décalés ensemble) -> 25,0 % puis 0,0 % (calculés à la main)",
               abs(d8_16[0] - 25.0) < 1e-9 and abs(d8_16[1] - 0.0) < 1e-9, str(d8_16))
    h = justes_pour_decalages(ctx, tirs, np.arange(32, n - 32))
    T.verifier("hasard : tout décalage donne un pourcentage valide ; le décalage 0 n'est pas le seul résultat", bool(np.all((h >= 0) & (h <= 100))) and len(np.unique(h)) > 1, f"{h.min():.0f}..{h.max():.0f}")
    bloque, qui = blocages(u, tirs, zone, cfg)
    T.verifier("blocages : une commande ne se bloque jamais elle-même ; 7 décisions bloquées après chacune (11 x 7 + 4 en fin de chronologie)",
               not bloque[voulues].any() and int(bloque.sum()) == 11 * 7 + 4 and qui[66] == "pause" and qui[82] == "neutre", f"{int(bloque.sum())} bloquées")
    # côté : colonne lue par son NOM (« foot » < « left » alphabétiquement)
    print("\n--- 4. côté lu par le nom de la classe (ordre alphabétique piégeux) ---")
    rng = np.random.default_rng(1)
    X = rng.standard_normal((60, 3, 3))
    X = np.array([a @ a.T + 3 * np.eye(3) for a in X])
    cl = np.array(["left"] * 30 + ["foot"] * 30)
    X[:30] *= 4.0
    m = bu.modele(X, cl)
    T.verifier("predict_proba : les colonnes sont dans l'ordre alphabétique (foot, left)", list(m.classes_) == ["foot", "left"])
    p_left, p_foot = proba_classe(m, X[:30], "left"), proba_classe(m, X[:30], "foot")
    T.verifier("proba_classe lit la bonne colonne par son nom", float(p_left.mean()) > 0.5 > float(p_foot.mean()), f"P(left) {p_left.mean():.2f}, P(foot) {p_foot.mean():.2f}")


def test_verdict(T):
    print("\n--- 5. verdict : les 4 issues et leurs bords ---")
    cas = [([1.0, 1.0, 1.0, 1.0], [70] * 4, "PROTOTYPE"), ([1.0] * 4, [60.0] * 4, "PROTOTYPE"), ([1.0] * 4, [59.99] * 4, "PARTIEL"),
           ([1.0] * 4, [40.0] * 4, "PARTIEL"), ([1.0] * 4, [39.99] * 4, "INSUFFISANT"), ([2.0] * 4, [50] * 4, "PARTIEL"),
           ([0.5, 0.5, 2.6, 4.0], [70] * 4, "NE TIENT PAS"), ([1.0, 1.0, 1.0, 5.4], [70] * 4, "NE TIENT PAS"),
           ([0.2, 0.2, 2.0, 2.2], [70] * 4, "TIENT"), ([0.2, 0.2, 0.2, 5.0], [70] * 4, "TIENT")]
    for fa, ju, mot in cas:
        v = verdict(fa, ju)
        T.verifier(f"fa {fa} justes {ju[0]} -> {mot}", mot in v, v)
    r = reserves({"a": {"repos_cal_compte_min": 0.99}, "b": {"repos_cal_compte_min": 1.0}, "f": {"repos_cal_compte_min": 0.0}, "g": {"repos_cal_compte_min": 5.0}}, ("a", "b", "f", "g"))
    T.verifier("réserve P7 : repos de calibration COMPTÉ < 1,0 min signalé (0,99 et 0,0), >= 1,0 min non (1,0 et 5,0)", r == ["a", "f"], str(r))


def test_lecture(T, tmp):
    print("\n--- 6. lecture des fichiers .mat (format de la description du jeu) ---")
    s = fabriquer_sujet(0, ("left", "foot"))
    # calibration/évaluation réduites pour ces tests de lecture (le signal complet sert au test bout en bout)
    petit = dict(s, cnt_cal=s["cnt_cal"][:20000], cnt_ev=s["cnt_ev"][:12000], lab_ev=s["lab_ev"][:12000])
    for nom, ratio, variable in (("ratio10", 10, "true_y"), ("ratio1", 1, "true_y"), ("autre_nom", 10, "etiquettes")):
        d = Path(tmp) / nom
        ecrire_fichiers(d, "a", petit, ratio=ratio, nom_variable=variable)
        f_cal, f_ev, f_etq = chemins(d, "a")
        cal, ev, etq = lire_calibration(f_cal), lire_evaluation(f_ev), lire_etiquettes(f_etq)
        lab, r = aligner_etiquettes(etq["brut"], ev["x"].shape[1])
        T.verifier(f"{nom} : cnt [temps x canaux] -> (canaux, échantillons), volts, classes, étiquettes alignées",
                   cal["x"].shape == (8, 20000) and ev["x"].shape == (8, 12000) and cal["classes"] == ["left", "foot"] and r == ratio
                   and np.array_equal(lab, petit["lab_ev"], equal_nan=True) and np.allclose(cal["x"], petit["cnt_cal"].T * 1e-7) and cal["pos"].dtype.kind == "i" and etq["variable"] == variable,
                   f"x {cal['x'].shape}, classes {cal['classes']}, ratio {r}, variable {etq['variable']}")
    a_la_main = np.r_[np.zeros(3000), np.full(1000, np.nan), np.ones(2000), np.full(1000, np.nan), np.zeros(5000)]     # 2 plages de NaN de 1000 échantillons
    ecrire_fichiers(Path(tmp) / "nan", "a", dict(petit, lab_ev=a_la_main))
    _, _, f_etq = chemins(Path(tmp) / "nan", "a")
    etq = lire_etiquettes(f_etq)
    T.verifier("NaN : lecture sans erreur, répartition exacte (2 plages de 1000 échantillons à 100 Hz = 2 x 10000 à 1000 Hz) et plages de NaN rapportées",
               resume_valeurs(etq["brut"]).get("NaN") == 2 * 1000 * 10 and len(segments_nan(etq["brut"])) == 2 and resume_valeurs(etq["brut"]).get("1") == 2000 * 10,
               str(resume_valeurs(etq["brut"])))
    try:
        lire_etiquettes(Path(tmp) / "absent.mat")
        T.verifier("fichier absent -> ErreurLecture explicite", False)
    except ErreurLecture as e:
        T.verifier("fichier absent -> ErreurLecture explicite (pas de plantage)", "absent" in str(e), str(e)[:60])
    # parité de la préparation allégée avec `preparer_session` (zéro écart) : 24 essais sur 200 s de signal simulé
    cal = lire_calibration(chemins(Path(tmp) / "ratio10", "a")[0])
    cfg = cfg_sujet(cal["classes"])
    cal_c = dict(cal, x=cal["x"][:, :20000], pos=np.round(np.linspace(300, 19000, 24)).astype(int), y=np.tile([-1.0, 1.0], 12))
    ses = session_calibration(cal_c, cfg)
    covs, fins = bu.cov_flux(ses, cfg)
    legere, complete = preparer_leger(ses, covs, cfg), bu.preparer_session(ses, cfg)
    ecart = max(float(np.abs(legere["ref_tout"] - complete["ref_tout"]).max()), *(float(np.abs(legere["t"][t] - complete["t"][t]).max()) for t in legere["t"]))
    T.verifier("préparation allégée = `preparer_session` (y, t[0,0], t[2,5], ref_tout)", ecart == 0 and np.array_equal(legere["y"], complete["y"]), f"écart {ecart:.1e}")


def test_grille(T):
    print("\n--- 7. grille nominale des décisions = `flux_decisions` réelle ---")
    cfg = bu.REGLAGES
    rng = np.random.default_rng(0)
    for nom, tailles in (("1 run de 300 s", [30000]), ("2 runs de 200 s et 160 s", [20000, 16000]), ("3 runs courts", [3000, 2100, 6000])):
        runs, debut = [], 0.0
        for n in tailles:
            runs.append({"sf": 100.0, "debut_s": debut, "causal": rng.standard_normal((4, n)) * 1e-5})
            debut += n / 100.0
        ses = {"runs": runs}
        f = bu.flux_decisions(ses, *bu.cov_flux(ses, cfg), cfg=cfg)
        g = grille_decisions(longueurs(ses), cfg)
        T.verifier(f"{nom} : instants et runs identiques ({len(f['u'])} décisions)", np.array_equal(f["u"], g["u"]) and np.array_equal(f["run"], g["run"]),
                   f"{len(f['u'])} contre {len(g['u'])}")


def test_forme_reelle(T):
    print("\n--- 8. forme réelle : 59 canaux à 100 Hz (courte durée) et estimation du temps par sujet ---")
    cfg = bu.REGLAGES
    rng = np.random.default_rng(0)
    x = rng.standard_normal((59, 100 * 120)) * 1e-5
    t0 = time.time()
    ses = session_signal_evaluation(x, 100.0, cfg)
    covs, fins = bu.cov_flux(ses, cfg)
    f = bu.flux_decisions(ses, covs, fins, cfg)
    T.verifier("flux à 59 canaux : covariances (n, 59, 59) définies positives", f["cov"].shape[1:] == (59, 59) and bool(np.all(np.linalg.eigvalsh(f["cov"][:20]) > 0)), f"forme {f['cov'].shape}")
    mat = np.array([c @ c.T / 59 + np.eye(59) for c in rng.standard_normal((240, 59, 59))])
    t1 = time.time()
    compute_reference_matrix(mat)
    t_moy = time.time() - t1
    blocs = 6 * 41 + 6 * 31 + 200
    print(f"  moyenne riemannienne de 240 matrices 59 x 59 : {t_moy:.2f} s ici ; ~{blocs} moyennes par sujet -> ~{blocs * t_moy / 60:.1f} min par sujet ici (hors apprentissage) ; "
          f"mesurer sur ta machine avec --sujets")
    T.verifier("temps mesuré (information)", True, f"{time.time() - t0:.1f} s")


def test_bout_en_bout(T, tmp):
    print("\n--- 9. bout en bout : 4 sujets simulés à l'échelle réelle (8 canaux), signal planté ---")
    t0 = time.time()
    paires = {"a": ("left", "foot"), "b": ("left", "right"), "f": ("left", "foot"), "g": ("left", "right")}
    d = Path(tmp) / "bout"
    for i, (lettre, classes) in enumerate(paires.items()):
        s = fabriquer_sujet(10 + i, classes, effet=2.0)
        ecrire_fichiers(d, lettre, s, ratio=1 if lettre == "b" else 10, nom_variable="y_vrai" if lettre == "g" else "true_y")
    print(f"  fichiers simulés écrits en {time.time() - t0:.0f} s")
    sortie = Path(tmp) / "res"
    code = sujets(d, sortie, SUJETS, n_canaux=8)
    T.verifier("--sujets : code de sortie 0 (section 0 entièrement OK) et CSV écrit", code == 0 and (sortie / "resultats_banc_essai_test13.csv").exists(), f"code {code}")
    df = pd.read_csv(sortie / "resultats_banc_essai_test13.csv")
    g = lambda s, l, m: float(df[(df.sujet == s) & (df.ligne == l) & (df.mesure == m)].valeur.iloc[0])
    ju = np.mean([g(s, "R1", "justes") for s in SUJETS])
    ha = np.mean([g(s, "R1", "hasard") for s in SUJETS])
    T.verifier("signal planté : justes R1 nettement au-dessus du hasard", ju > ha + 15, f"justes {ju:.1f} % contre hasard {ha:.1f} %")
    T.verifier("signal planté : AUC du détecteur > 0,8 (calibration et évaluation)", all(g(s, "info", "auc_cal") > 0.8 and g(s, "info", "auc_eval") > 0.8 for s in SUJETS),
               ", ".join(f"{s} {g(s, 'info', 'auc_cal'):.2f}/{g(s, 'info', 'auc_eval'):.2f}" for s in SUJETS))
    T.verifier("sujet a tronqué à 175 914 échantillons : moins d'imageries que b", g("a", "info", "n_imageries") < g("b", "info", "n_imageries") - 30,
               f"a {g('a', 'info', 'n_imageries'):.0f}, b {g('b', 'info', 'n_imageries'):.0f}")
    T.verifier("A2 : la ligne R1 est notée au seuil R1 (repos complet), la ligne R1hp au seuil R1hp (hors pauses), et les deux seuils diffèrent pour au moins un sujet",
               all(abs(g(s, "R1", "seuil") - g(s, "info", "seuil_r1")) < 1e-12 and abs(g(s, "R1hp", "seuil") - g(s, "info", "seuil_r1hp")) < 1e-12 for s in SUJETS)
               and any(abs(g(s, "R1", "seuil") - g(s, "R1hp", "seuil")) > 1e-6 for s in SUJETS),
               ", ".join(f"{s} R1 {g(s, 'R1', 'seuil'):.3f} / R1hp {g(s, 'R1hp', 'seuil'):.3f}" for s in SUJETS))
    T.verifier("information (A2) : repos de calibration qui règle R1 = `situer` telle quelle (plus long que R1hp) ; minutes comptées dont celles des pauses de calibration",
               all(g(s, "info", "repos_cal_min") > g(s, "info", "repos_cal_hp_min") + 1.0 for s in SUJETS),
               ", ".join(f"{s} {g(s, 'info', 'repos_cal_min'):.1f} min (hors pauses {g(s, 'info', 'repos_cal_hp_min'):.1f}), comptées {g(s, 'info', 'repos_cal_compte_min'):.2f} dont {g(s, 'info', 'repos_cal_compte_pauses_min'):.2f} en pause"
                         for s in SUJETS))
    T.verifier("zones d'évaluation (A1) : chaque imagerie notée a au moins une décision `mains` (avant : 11 à 16 % n'en avaient aucune)",
               all(g(s, "info", "sans_decision_mains") == 0 for s in SUJETS), ", ".join(f"{s} {g(s, 'info', 'sans_decision_mains'):.0f}" for s in SUJETS))
    T.verifier("la ligne C<b> respecte son budget sur le repos de l'évaluation (choisie après coup)", all(g(s, f"C{b:g}", "fausses_min") <= b + 1e-9 for s in SUJETS for b in BUDGETS_APRES_COUP))
    return d, sortie


def decaler_a_une_pause(lab, sf, cfg):
    """Étiquettes décalées circulairement d'environ la moitié de l'enregistrement, en coupant au DÉBUT D'UNE PAUSE LONGUE : le résultat reste
    conforme à la typologie (les 2 NaN de bord se rejoignent en une pause, l'imagerie qui précède la coupure est tronquée)."""
    ana = analyser_etiquettes(lab, sf, cfg)
    debuts = [x["debut"] for x in ana["nan"] if x["type"] == "pause"]
    coupe = max(debuts, key=lambda c: min(c, len(lab) - c))
    return np.concatenate([lab[coupe:], lab[:coupe]])


def test_controles_negatifs(T, tmp, dossier):
    print("\n--- 10. contrôles négatifs (le script doit détecter ce qui est cassé) ---")
    # décodage une fois, notation avec des étiquettes abîmées : AUCUN nouveau décodage
    cal, evp = charger_sujet("b", dossier)
    cfg = cfg_sujet(cal["classes"])
    dec = decoder_sujet(cal, evp, cfg)
    lab = evp["lab"]
    l0, e0, _ = noter_sujet(dec, lab, evp["sf"], cfg)
    decale = decaler_a_une_pause(lab, evp["sf"], cfg)
    l1, e1, _ = noter_sujet(dec, decale, evp["sf"], cfg)
    l2, e2, _ = noter_sujet(dec, -lab, evp["sf"], cfg)
    j0, j1, j2 = l0["R1"]["justes"], l1["R1"]["justes"], l2["R1"]["justes"]
    c = dec["cal"]
    fl = {"u": c["u"], "run": c["run"]}
    T.verifier("A2 : le seuil R1 vient du repos COMPLET de `situer`, le seuil R1hp du repos sans pauses (recalcul indépendant des deux seuils)",
               dec["seuil_r1"] == bu.choisir_seuil(c["score"], fl, c["zone_brut"], c["periode"], cfg)
               and dec["seuil_r1hp"] == bu.choisir_seuil(c["score"], fl, c["zone_hp"], c["periode"], cfg) and dec["repos_cal_min"] > dec["repos_cal_hp_min"],
               f"R1 {dec['seuil_r1']:.3f} (repos {dec['repos_cal_min']:.1f} min), R1hp {dec['seuil_r1hp']:.3f} (repos {dec['repos_cal_hp_min']:.1f} min)")
    t1, c1 = bu.declencher(c["score"], dec["seuil_r1"], c["run"], c["u"], c["zone_brut"], cfg)
    fa1 = float(bu.fausses_par_minute(t1, c1, c["zone_brut"], c["periode"], cfg))
    compte1 = float((c1 & (c["zone_brut"] == "repos") & c["periode"]).sum() * cfg.pas_s / 60)
    T.verifier("A2 : fausses/min et minutes de repos comptées de la calibration (R1) recalculées sur le repos de `situer` telle quelle",
               abs(dec["fa_cal"] - fa1) < 1e-12 and abs(dec["repos_cal_compte_min"] - compte1) < 1e-12, f"{dec['fa_cal']:.3f} / {dec['repos_cal_compte_min']:.3f} min")
    ses_c = session_calibration(cal, cfg, signal=False)
    g_c = grille_decisions(longueurs(ses_c), cfg)
    zb, _ = bu.situer(g_c, ses_c, cfg)
    minutes = float(((zb == "repos") & bu.periode_notee(g_c, ses_c, cfg)[0]).sum() * cfg.pas_s / 60)
    T.verifier("repos de calibration de R1 = repos de `situer` sur la grille nominale (recalcul indépendant, sans décoder)", abs(dec["repos_cal_min"] - minutes) < 1e-9,
               f"{dec['repos_cal_min']:.3f} contre {minutes:.3f} min")
    T.verifier("étiquettes décalées (coupure à une pause longue, typologie conservée) : les justes s'effondrent vers le hasard", j1 < j0 - 20 and abs(j1 - l1["R1"]["hasard"]) < 15,
               f"réel {j0:.1f} % -> décalé {j1:.1f} % (hasard {l1['R1']['hasard']:.1f} %)")
    T.verifier("signes des étiquettes inversés : contrôle du signe < 50 % et justes effondrés", e2["signe_pct"] < 50 and e0["signe_pct"] > 70 and j2 < j0 - 20,
               f"signe {e0['signe_pct']:.0f} % -> {e2['signe_pct']:.0f} %, justes {j0:.1f} % -> {j2:.1f} %")
    # section 0 : fichiers abîmés
    sale = Path(tmp) / "sale"
    s = fabriquer_sujet(99, ("left", "right"))
    for lettre in SUJETS:
        ecrire_fichiers(sale, lettre, s)
    lab_nan = s["lab_ev"].copy()                                              # NaN de 1,0 s au milieu d'un repos (0, 0) dans la partie jugée
    val_, deb_, fin_ = segmenter(np.where(np.isnan(lab_nan), 9.0, lab_nan).astype(int))
    j = next(j for j in range(1, len(val_) - 1) if val_[j] == 0 and fin_[j] - deb_[j] >= 300)
    lab_nan[deb_[j] + 100:deb_[j] + 200] = np.nan
    ecrire_fichiers(sale, "a", dict(s, lab_ev=lab_nan))
    ecrire_fichiers(sale, "b", dict(s, pos=s["pos"][:-1], y=s["y"][:-1]))     # 199 repères
    ecrire_fichiers(sale, "f", dict(s, cnt_cal=s["cnt_cal"][:, :5]))        # 5 canaux dans la calibration seulement
    chemins(sale, "g")[2].unlink()                                           # fichier d'étiquettes absent
    chargees = {}
    controles = []
    for lettre in SUJETS:
        try:
            chargees[lettre] = charger_sujet(lettre, sale)
            controles += controles_donnees(lettre, *chargees[lettre], cfg_sujet(chargees[lettre][0]["classes"]), 8)
        except ErreurLecture as e:
            controles.append((f"sujet {lettre} : fichiers", ECHEC, str(e)))
    mal = {lettre: [nom for nom, st, _ in controles if nom.startswith(f"sujet {lettre}") and st != OK] for lettre in SUJETS}
    T.verifier("NaN anormal (0, 0) dans la partie jugée -> contrôle en ÉCHEC avec la mention « AMENDEMENT REQUIS » (les NaN conformes, eux, passent)",
               any("typologie" in n for n in mal["a"]) and any("AMENDEMENT REQUIS" in d for nom, st, d in controles if nom.startswith("sujet a") and st != OK)
               and not any("typologie" in n for l in "bfg" for n in mal[l]), str(mal["a"]))
    T.verifier("199 repères -> ÉCHEC", any("repères" in n for n in mal["b"]), str(mal["b"]))
    T.verifier("5 canaux en calibration -> ÉCHEC (ou lecture refusée)", len(mal["f"]) > 0, str(mal["f"]))
    T.verifier("étiquettes absentes -> ÉCHEC", len(mal["g"]) > 0, str(mal["g"]))
    code = sujets(sale, Path(tmp) / "res_sale", SUJETS, n_canaux=8)
    T.verifier("--sujets sur fichiers abîmés : AUCUN verdict, code de sortie 1, aucun CSV", code == 1 and not (Path(tmp) / "res_sale" / "resultats_banc_essai_test13.csv").exists(), f"code {code}")
    # NaN uniquement APRÈS la limite du sujet a : ne doit pas arrêter (partie non jugée)
    lab_apres = s["lab_ev"].copy()
    lab_apres[180000:] = np.nan                                              # tout est NaN après la limite : non jugé
    lab_apres[177000:177050] = 1.0                                           # et une imagerie sans consigne APRÈS la limite : non jugée non plus
    ecrire_fichiers(sale, "a", dict(s, lab_ev=lab_apres))
    c = controles_donnees("a", *charger_sujet("a", sale), cfg_sujet(("left", "right")), 8)
    T.verifier("anomalies seulement après la limite de 175 914 échantillons (sujet a) : non jugées, pas d'arrêt", all(st == OK for _, st, _ in c), str([n for n, st, _ in c if st != OK]))
    c59 = controles_donnees("a", *charger_sujet("a", sale), cfg_sujet(("left", "right")))
    T.verifier("59 canaux exigés par défaut : un jeu simulé à 8 canaux est refusé", any(st == ECHEC and "canaux et fréquence" in n for n, st, _ in c59), "")
    st, det = controle_parite()
    T.verifier("empreintes des fichiers de parité (bench_utils.py, riemann_utils.py)", st == OK, det[:90])


def autotest():
    T = Test()
    t0 = time.time()
    print("=== AUTOTEST banc 13 (simulation : aucun fichier réel lu) ===")
    test_zones(T)
    test_notation(T)
    test_verdict(T)
    with tempfile.TemporaryDirectory() as tmp:
        test_lecture(T, tmp)
        test_grille(T)
        test_forme_reelle(T)
        dossier, _ = test_bout_en_bout(T, tmp)
        test_controles_negatifs(T, tmp, dossier)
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
    mode.add_argument("--inventaire", action="store_true", help="lit les fichiers réels, affiche leur structure, ne décode rien")
    mode.add_argument("--sujets", nargs="*", metavar="LETTRE", help="le banc complet (défaut : a b f g)")
    ap.add_argument("--dossier", default=str(DOSSIER))
    ap.add_argument("--sortie", default=str(SORTIE))
    a = ap.parse_args()
    if a.autotest:
        return autotest()
    if a.inventaire:
        return inventaire(a.dossier)
    return sujets(a.dossier, a.sortie, tuple(a.sujets) if a.sujets else SUJETS)


if __name__ == "__main__":
    sys.exit(main())
