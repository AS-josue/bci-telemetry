"""
Banc d'essai 17 : une représentation courte sépare-t-elle mieux le repos de l'imagerie que la représentation actuelle ?
PROTOCOLE : claude/banc_17_protocole.md (FIGÉ le 2026-12-27, avant tout décodage sur PhysioNet).

QUESTION (une seule) : AUC repos contre imagerie de N (13 électrodes, Laplacien, mu et bêta) moins celle de R (recette
actuelle), personne par personne, sur les runs 12 et 14 de PhysioNet EEGMMIDB.

MODES (depuis la racine du dépôt) :
    python -m experiments.banc_essai_17 --autotest            # données inventées : le script se teste lui-même
    python -m experiments.banc_essai_17 --fichiers            # aucun décodage : lit les fichiers, coupe leur fin, recompte
    python -m experiments.banc_essai_17 --parite              # BCI IV jeu 1 : R redonne la ligne K du banc 16
    python -m experiments.banc_essai_17 --sujets [--jobs 4]   # le banc ; relancer reprend où il en était
Aucun résultat n'est affiché tant qu'un contrôle de la section 0 n'est pas OK.

Termes. AUC : probabilité qu'une fenêtre d'imagerie reçoive un score plus haut qu'une fenêtre de repos (0,5 = hasard,
1 = parfait). Queue : derniers échantillons d'un fichier où toutes les électrodes restent figées (remplissage). Preuve de
parité : petit fichier qui dit que le contrôle sur BCI IV a réussi avec ce code.
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pyriemann
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments import inventaire_banc_17 as inv
from src import bench_utils as bu

# ---------------------------------------------------------------- constantes FIGÉES (protocole banc 17)
SORTIE = Path("results/banc_17")
BANC16_CSV = Path("results/banc_16/resultats_banc_essai_test16.csv")
NOM_CSV = "resultats_banc_essai_test17.csv"

EXCLUS = (88, 89, 92, 100, 104)
RETENUS = tuple(s for s in inv.SUJETS if s not in EXCLUS)
REPOS_RUN1_MIN_S = 50.0            # secondes de T0 exigées dans le run 1 (et aucune imagerie)
QUEUE_MIN_ECH = 8                  # une fin figée plus courte (0,05 s) est laissée
PALIER_FIN_S = 0.2                 # après coupe, aucune électrode ne doit rester figée jusqu'au bout aussi longtemps
PLANCHER_VAR = 1e-20               # V² (0,1 nV) : borne du logarithme ; la section 0 échoue si elle sert
ECART_MIN, PLANCHER_AUC = 0.05, 0.75
FAUSSES_MIN = 2.0                  # information : détection à au plus 2 fausses commandes par minute
BORNES_MELANGE = (0.45, 0.55)      # AUC moyenne avec étiquettes d'apprentissage mélangées
N_CANAUX, N_TRAITS = 64, 26
METHODES = ("R", "N")

EMPREINTES_CODE = {                # fins de ligne normalisées
    "bench_utils.py": "105e5305d7a92f36d44917d6b46dd9383e6839a1fa42e0bea36cadb73f05fdc2",
    "riemann_utils.py": "6ae71fc2e34f61b4b72871e3f99476c464edf0202879adea82dc02624b313fbc",
    "inventaire_banc_17.py": "5cf8879fb4c3ecb81ff3ff6cce590220c840fdb95c5d0c672f60bbc7135c1baa",
    "banc_essai_13.py": "dadc44b2b4c115cc96153a296e4ae0ac57344edff4505e56a6e5a375cfb7babf",
    "banc_essai_15.py": "e798931ca23a60799de111161d92b23c58f9829f859fd9f720779579c1815021",
    "banc_essai_16.py": "b43d0de541d47122c44ea267b3049ba77134fd25b648832462bfa61985a95bae",
    "compter_banc_16.py": "ae581f2af71d231798b05ef6463b0ba411c229461067e5d809c59b449e55d74f",
}
EMPREINTES_CSV = {
    "inventaire_sujets.csv": "956306e9afe41d47460da09a45cf9eef2508e9dff2c1a218a756258ece2a9f8b",
    "inventaire_runs.csv": "e7fe2f61ff68b0b64a29cc963a737218ea1a5e1aa6e8d367aa3dfe147bf7eed2",
    "resultats_banc_essai_test16.csv": "f95f303193aeeeede194c1cc34d759c0307fbb81a28ef63237e68fd3a0d2149d",
}


# ================================================================ 0. outils
def empreinte(chemin):
    return hashlib.sha256(Path(chemin).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def chemins_code():
    ici, src = Path(inv.__file__).parent, Path(bu.__file__).parent
    return {n: (src if n in ("bench_utils.py", "riemann_utils.py") else ici) / n for n in EMPREINTES_CODE}


def empreinte_execution():
    """Ce banc et tout le code dont il dépend : un résultat gardé sur le disque n'est repris que si rien n'a changé."""
    fichiers = [Path(__file__)] + [p for _, p in sorted(chemins_code().items())]
    return hashlib.sha256("".join(empreinte(p) for p in fichiers if p.exists()).encode()).hexdigest()


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "pyriemann": pyriemann.__version__, "mne": mne.__version__}


def afficher_controles(controles):
    for nom, ok, detail in controles:
        print(f"  [{'OK' if ok else 'ÉCHEC'}] {nom}" + (f" : {detail}" if detail else ""))
    return all(ok for _, ok, _ in controles)


def controles_empreintes(attendues, chemins):
    sortie = []
    for nom, attendue in attendues.items():
        p = Path(chemins[nom])
        ok = p.exists() and empreinte(p) == attendue
        sortie.append((f"{nom} = version du protocole", ok, "" if ok else ("absent : " + str(p) if not p.exists() else "a changé")))
    return sortie


# ================================================================ 1. les fichiers (aucun modèle)
def longueur_utile(x):
    """Nombre d'échantillons à garder : on retire la queue où TOUTES les électrodes répètent leur dernière valeur."""
    differents = np.flatnonzero(~np.all(x == x[:, -1:], axis=0))
    debut_queue = differents[-1] + 1 if len(differents) else 0
    return int(debut_queue) if x.shape[1] - debut_queue >= QUEUE_MIN_ECH else x.shape[1]


def rogner(r):
    n = longueur_utile(r["x"])
    return dict(r, x=r["x"][:, :n], rogne_ech=r["x"].shape[1] - n)


def palier_de_fin(x, sf):
    """Plus long palier qui va jusqu'au bout du fichier, sur une électrode (s)."""
    autre = x != x[:, -1:]
    dernier = np.where(autre.any(axis=1), x.shape[1] - 1 - autre[:, ::-1].argmax(axis=1), -1)
    return float((x.shape[1] - 1 - dernier).max() / sf)


def raisons_17(infos):
    """La règle de l'inventaire, plus : le run 1 doit être un vrai repos."""
    raisons = inv.raisons_exclusion(infos)
    repos = infos[inv.RUN_REPOS]
    if repos["taches_s"]:
        raisons.append(f"run {inv.RUN_REPOS} : {len(repos['taches_s'])} imagerie(s) dans le repos à part")
    if sum(repos["repos_s"]) < REPOS_RUN1_MIN_S:
        raisons.append(f"run {inv.RUN_REPOS} : {sum(repos['repos_s']):.1f} s de T0 seulement")
    return raisons


def lire_sujet(s, dossier):
    chemins = inv.fichiers(s, inv.RUNS, dossier)
    return {run: inv.lire_edf(c) for run, c in zip(inv.RUNS, chemins)}, chemins


def examiner(bruts):
    """Tout ce qu'on vérifie sur les fichiers d'une personne. Retourne (runs à la fin coupée, fiche)."""
    rognes = {run: rogner(r) for run, r in bruts.items()}
    entiers = {run: inv.analyser_run(r) for run, r in bruts.items()}
    coupes = {run: inv.analyser_run(r) for run, r in rognes.items()}
    return rognes, {
        "raisons": raisons_17(entiers),                                  # sur les fichiers entiers, comme à l'inventaire
        "durees_s": {str(run): i["duree_s"] for run, i in entiers.items()},
        "comptes": {k: float(v) for k, v in inv.compter(entiers).items()},
        "comptes_coupes": {k: float(v) for k, v in inv.compter(coupes).items()},
        "rogne_s": {str(run): r["rogne_ech"] / r["sf"] for run, r in rognes.items()},
        "palier_fin_s": max(palier_de_fin(r["x"], r["sf"]) for r in rognes.values()),
        "paliers_s": {str(run): i["plat_s"] for run, i in coupes.items() if i["plat_s"] >= PALIER_FIN_S},
    }


def comparer_inventaire(fiches, csv_sujets, csv_runs):
    """(nombre de comptes comparés, écarts), (nombre de durées comparées, écarts)."""
    s = pd.read_csv(csv_sujets).set_index("sujet")
    r = pd.read_csv(csv_runs).set_index(["sujet", "run"])
    n_c, faux_c, n_d, faux_d = 0, [], 0, []
    for sujet, f in fiches.items():
        for cle, v in f["comptes"].items():
            n_c += 1
            if sujet not in s.index or cle not in s.columns or not abs(s.loc[sujet, cle] - v) <= 1e-6:
                faux_c.append((sujet, cle))
        for run, d in f["durees_s"].items():
            n_d += 1
            if (sujet, int(run)) not in r.index or not abs(r.loc[(sujet, int(run)), "duree_s"] - d) <= 1e-3:
                faux_d.append((sujet, int(run)))
    return (n_c, faux_c), (n_d, faux_d)


def controles_fichiers(fiches, retenus, csv_sujets, csv_runs):
    """Contrôles sur les fichiers des personnes retenues."""
    (n_c, faux_c), (n_d, faux_d) = comparer_inventaire(fiches, csv_sujets, csv_runs)
    refus = {s: f["raisons"] for s, f in fiches.items() if f["raisons"]}
    hausse = [s for s, f in fiches.items() if any(f["comptes_coupes"][k] > v + 1e-9 for k, v in f["comptes"].items())]
    fin = max((f["palier_fin_s"] for f in fiches.values()), default=0.0)
    return [
        (f"les {len(retenus)} personnes retenues sont là et passent la règle", set(fiches) == set(retenus) and not refus,
         f"{len(fiches)} lues" + (f" ; refusées : {dict(list(refus.items())[:3])}" if refus else "")),
        ("fichiers entiers : comptes = inventaire", n_c > 0 and not faux_c, f"{n_c} comptes" + (f" ; écarts {faux_c[:4]}" if faux_c else "")),
        ("fichiers entiers : durées = inventaire", n_d > 0 and not faux_d, f"{n_d} fichiers" + (f" ; écarts {faux_d[:4]}" if faux_d else "")),
        (f"après coupe : aucune électrode figée jusqu'à la fin (>= {PALIER_FIN_S:g} s)", fin < PALIER_FIN_S, f"au plus {fin:.3f} s"),
        ("après coupe : aucun compte n'augmente", not hausse, f"personnes en hausse : {hausse[:5]}" if hausse else ""),
    ]


def informer_coupe(fiches):
    rognes = [(int(run), v) for f in fiches.values() for run, v in f["rogne_s"].items()]
    coupes = [(run, v) for run, v in rognes if v > 0]
    print(f"\n  fins coupées : {len(coupes)} fichiers sur {len(rognes)} (dont run 1 : {sum(r == 1 for r, _ in coupes)}), "
          f"au plus {max((v for _, v in coupes), default=0):.2f} s")
    for cle, titre in (("appris_action_m0.5", "à apprendre, action"), ("appris_rien_m1", "à apprendre, rien"),
                       ("notes_action_m0.5", "à noter, action"), ("notes_rien_m1", "à noter, rien"),
                       ("repos_a_part_utilisable_s", "run 1 utilisable (s)")):
        entier = np.array([f["comptes"][cle] for f in fiches.values()])
        coupe = np.array([f["comptes_coupes"][cle] for f in fiches.values()])
        print(f"  {titre:22s} : {inv.trois(coupe):18s} (min / médiane / max) ; perdu par la coupe, au plus {(entier - coupe).max():g} par personne")
    restants = {(s, run): v for s, f in fiches.items() for run, v in f["paliers_s"].items()}
    print(f"  paliers restants au milieu d'un fichier (>= {PALIER_FIN_S:g} s, tolérés par la règle sous 1 s) : {len(restants)}"
          + ("" if not restants else " -> " + ", ".join(f"S{s:03d} run {r} {v:.2f} s" for (s, r), v in list(restants.items())[:12])))


def fichiers_mode(dossier=inv.DONNEES, sortie=SORTIE, liste=inv.SUJETS, exclus=EXCLUS, csv_sujets=None, csv_runs=None,
                  empreintes_csv=None):
    csv_sujets, csv_runs = csv_sujets or sortie / "inventaire_sujets.csv", csv_runs or sortie / "inventaire_runs.csv"
    empreintes_csv = empreintes_csv or {k: EMPREINTES_CSV[k] for k in ("inventaire_sujets.csv", "inventaire_runs.csv")}
    print("=== Fichiers (aucun décodage) ===")
    if not afficher_controles(controles_empreintes(empreintes_csv, {"inventaire_sujets.csv": csv_sujets, "inventaire_runs.csv": csv_runs})):
        print("\nArrêt : les CSV de l'inventaire ne sont pas ceux du protocole.")
        return 1
    fiches, illisibles, t0 = {}, [], time.time()
    for i, s in enumerate(liste, 1):
        try:
            fiches[s] = examiner(lire_sujet(s, dossier)[0])[1]
        except Exception as e:                                                    # noqa: BLE001
            illisibles.append(f"S{s:03d} : {type(e).__name__} ({str(e)[:80]})")
        if i % 20 == 0 or i == len(liste):
            print(f"  {i}/{len(liste)} lues ({(time.time() - t0) / 60:.1f} min)", flush=True)
    refuses = tuple(sorted(s for s, f in fiches.items() if f["raisons"]))
    retenus = tuple(s for s in liste if s not in exclus)
    controles = [("tous les fichiers lus", not illisibles, "; ".join(illisibles[:3])),
                 ("personnes écartées = liste gelée", refuses == tuple(sorted(exclus)), f"écartées : {list(refuses)}")]
    controles += controles_fichiers({s: f for s, f in fiches.items() if s not in exclus}, retenus, csv_sujets, csv_runs)
    print()
    ok = afficher_controles(controles)
    if fiches:
        informer_coupe({s: f for s, f in fiches.items() if s in retenus})
    print("\nFICHIERS OK" if ok else "\nFICHIERS EN ÉCHEC : ne rien décoder, envoyer cet affichage")
    return 0 if ok else 1


# ================================================================ 2. les deux représentations
def decisions_r(runs, cfg=bu.REGLAGES):
    """R : filtre causal 8-32 Hz par fichier, covariances, recentrage sur le flux passé (fonctions de bench_utils)."""
    ses = inv.session_r(runs, cfg)
    covs_f, fins_f = bu.cov_flux(ses, cfg)
    return bu.flux_decisions(ses, covs_f, fins_f, cfg)


def log_puissance(bandes, sf, fins_s, cfg):
    """Comme dans l'inventaire, avec la variance bornée par le bas. Retourne (traits, nombre de fois où la borne a servi)."""
    n = int(round(cfg.duree_s * sf))
    fins = np.round(np.asarray(fins_s) * sf).astype(int)
    sorties, borne = [], 0
    for s in bandes:
        v = np.var(bu.reechantillonner(np.stack([s[:, f - n:f] for f in fins]), sf, cfg), axis=-1)
        borne += int((v < PLANCHER_VAR).sum())
        sorties.append(np.log(np.maximum(v, PLANCHER_VAR)))
    return np.concatenate(sorties, axis=1), borne


def chaine_n(runs, cfg=bu.REGLAGES):
    """N : traits de toutes les décisions d'une suite de runs, moins leur moyenne sur le flux passé (même règle que R)."""
    electrodes = inv.controle_montage()[1]
    debut, dec, flux, u_c, f_c, borne = 0.0, [], [], [], [], 0
    for r in runs:
        sf, n_ech = r["sf"], r["x"].shape[1]
        n, pas, pas_f = (int(round(s * sf)) for s in (cfg.duree_s, cfg.pas_s, cfg.pas_flux_s))
        u, f = np.arange(n, n_ech + 1, pas) / sf, (np.arange(0, n_ech - n + 1, pas_f) + n) / sf
        bandes = inv.traits_n(r, electrodes, cfg)
        for cible, fins in ((dec, u), (flux, f)):
            traits, b = log_puissance(bandes, sf, fins, cfg)
            cible.append(traits)
            borne += b
        u_c.append(debut + u)
        f_c.append(debut + f)
        debut += n_ech / sf
    dec, flux, u_c, f_c = (np.concatenate(a) for a in (dec, flux, u_c, f_c))
    t = np.floor((u_c - cfg.duree_s + 1e-6) / cfg.maj_ref_s) * cfg.maj_ref_s
    sortie, valide = np.full_like(dec, np.nan), np.zeros(len(u_c), bool)
    for bloc in np.unique(t):
        garde = (f_c <= bloc + 1e-6) & (f_c > bloc - cfg.memoire_s)
        if garde.sum() >= cfg.min_flux:
            sortie[t == bloc] = dec[t == bloc] - flux[garde].mean(axis=0)
            valide[t == bloc] = True
    return {"x": sortie[valide], "u": u_c[valide], "borne": borne}


def debuts(runs):
    """Début de chaque run dans la chaîne (s)."""
    return np.concatenate([[0.0], np.cumsum([r["x"].shape[1] / r["sf"] for r in runs])])[:len(runs)]


def marquer(dec, runs, marge_repos=inv.MARGE_REPOS):
    """Pour chaque décision : action ?, rien ?, numéro de période (unique dans la chaîne), annotation (« T0 », « T1 », « T2 »)."""
    n = len(dec["u"])
    action, rien = np.zeros(n, bool), np.zeros(n, bool)
    periode, nom = np.full(n, -1), np.full(n, "", dtype="<U2")
    for k, (r, debut) in enumerate(zip(runs, debuts(runs))):
        ici = np.flatnonzero(dec["run"] == k)
        a, b, p = inv.masques(dec["u"][ici] - debut, r["evts"], r["x"].shape[1] / r["sf"], inv.MARGE_ACTION, marge_repos)
        action[ici], rien[ici] = a, b
        periode[ici[p >= 0]] = p[p >= 0] + 1000 * k
        nom[ici[p >= 0]] = [r["evts"][j][2] for j in p[p >= 0]]
    return action, rien, periode, nom


def choisir_exemples(dec, action, rien):
    """Fenêtres à apprendre : runs 4 à 10, sans recouvrement. Les MÊMES pour R et N. Étiquette 1 = action."""
    idx, y = [], []
    for k, run in enumerate(inv.RUNS_FLUX):
        if run not in inv.RUNS_APPRIS:
            continue
        ici = np.flatnonzero(dec["run"] == k)
        for classe, masque in ((1, action), (0, rien)):
            garde = ici[inv.sans_recouvrement(dec["u"][ici], masque[ici])]
            idx.append(garde)
            y.append(np.full(len(garde), classe))
    return np.concatenate(idx), np.concatenate(y)


def verifier_exemples(dec, runs, idx, y, cfg=bu.REGLAGES):
    """Contrôle refait à part, échantillon par échantillon, depuis les annotations : la fenêtre entière a la bonne étiquette."""
    codes = []
    for r in runs:
        code = np.zeros(r["x"].shape[1], int)
        for debut, duree, nom in r["evts"]:
            marge = inv.MARGE_ACTION if nom in inv.TACHES else inv.MARGE_REPOS
            a = int(math.ceil((debut + marge) * r["sf"] - 1e-6))
            b = int(math.floor((debut + duree) * r["sf"] + 1e-6))
            code[a:max(a, b)] = 1 if nom in inv.TACHES else 2
        codes.append(code)
    origine = debuts(runs)
    for i, classe in zip(idx, y):
        k = int(dec["run"][i])
        fin = int(round((dec["u"][i] - origine[k]) * runs[k]["sf"]))
        fenetre = codes[k][fin - int(round(cfg.duree_s * runs[k]["sf"])):fin]
        if not len(fenetre) or not np.all(fenetre == (1 if classe == 1 else 2)):
            return False
    return True


def scores_r(cov_appris, y, cov_notes):
    """R : espace tangent + régression logistique, C = 1, classes équilibrées (`bu.detecteur`, inchangé)."""
    return bu.detecteur(cov_appris, y).predict_proba(cov_notes)[:, 1]


def scores_n(x_appris, y, x_notes):
    """N : la même régression logistique sur les 26 nombres."""
    m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(x_appris, y)
    if m.n_iter_.max() >= m.max_iter:
        raise RuntimeError("régression logistique de N non convergée")
    return m.predict_proba(x_notes)[:, 1]


# ================================================================ 3. une personne
def traiter(s, dossier, cfg=bu.REGLAGES):
    """Toute la chaîne d'une personne. Retourne (tableaux à garder, fiche). Aucune mesure n'est calculée ici."""
    t0 = time.time()
    bruts, chemins = lire_sujet(s, dossier)
    runs, fiche = examiner(bruts)
    flux, repos = [runs[r] for r in inv.RUNS_FLUX], [runs[inv.RUN_REPOS]]
    dec, n = decisions_r(flux, cfg), chaine_n(flux, cfg)
    dec1, n1 = decisions_r(repos, cfg), chaine_n(repos, cfg)
    action, rien, periode, nom = marquer(dec, flux)
    rien0 = marquer(dec, flux, marge_repos=0.0)[1]
    idx, y = choisir_exemples(dec, action, rien)
    numero = np.array(inv.RUNS_FLUX)[dec["run"]]
    notes = np.flatnonzero(np.isin(numero, inv.RUNS_NOTES))
    y_melange = np.random.default_rng([0, s]).permutation(y)
    sortie = {"u": dec["u"][notes], "run": numero[notes], "action": action[notes], "rien": rien[notes], "rien_m0": rien0[notes],
              "periode": periode[notes], "nom": nom[notes], "u1": dec1["u"],
              "runs_appris": numero[idx], "u_appris": dec["u"][idx], "y": y}
    for methode, fonction, x, x1 in (("R", scores_r, dec["cov"], dec1["cov"]), ("N", scores_n, n["x"], n1["x"])):
        sortie[f"p_{methode}"] = fonction(x[idx], y, x[notes])
        sortie[f"p1_{methode}"] = fonction(x[idx], y, x1)
        sortie[f"melange_{methode}"] = fonction(x[idx], y_melange, x[notes])
    fiche.update({
        "canaux": int(dec["cov"].shape[1]), "traits": int(n["x"].shape[1]), "borne": int(n["borne"] + n1["borne"]),
        "memes_decisions": bool(np.array_equal(dec["u"], n["u"]) and np.array_equal(dec1["u"], n1["u"])),
        "etiquettes_vraies": bool(verifier_exemples(dec, flux, idx, y)),
        "empreintes_edf": {str(run): hashlib.sha256(Path(c).read_bytes()).hexdigest() for run, c in zip(inv.RUNS, chemins)},
        "secondes": time.time() - t0})
    return sortie, fiche


def fichier_sujet(sortie, s):
    return Path(sortie) / "sujets" / f"S{s:03d}.npz"


def ecrire_sujet(sortie, s, tableaux, fiche):
    f = fichier_sujet(sortie, s)
    f.parent.mkdir(parents=True, exist_ok=True)
    (f.parent / ".gitignore").write_text("*\n", encoding="utf-8")               # ces fichiers ne partent pas dans Git
    meta = {"code": empreinte_execution(), "versions": versions(), "fiche": fiche}
    tmp = f.with_name(f"S{s:03d}.tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **tableaux)
    os.replace(tmp, f)                                                           # jamais de fichier à moitié écrit


def lire_fait(sortie, s):
    """(tableaux, fiche) si la personne est déjà calculée avec CE code et CES bibliothèques, sinon None."""
    f = fichier_sujet(sortie, s)
    if not f.exists():
        return None
    try:
        with np.load(f, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta["code"] != empreinte_execution() or meta["versions"] != versions():
                return None
            return {k: z[k] for k in z.files if k != "meta"}, meta["fiche"]
    except Exception:                                                            # noqa: BLE001  (fichier abîmé : on recalcule)
        return None


def limiter(fils):
    """Dans un processus de calcul : nombre de fils des bibliothèques de calcul."""
    global _LIMITE
    mne.set_log_level("ERROR")
    _LIMITE = threadpool_limits(limits=fils)


def travail(args):
    s, dossier, sortie = args
    t0 = time.time()
    try:
        ecrire_sujet(sortie, s, *traiter(s, dossier))
        return s, None, time.time() - t0
    except Exception as e:                                                       # noqa: BLE001
        return s, f"{type(e).__name__} : {str(e)[:200]}", time.time() - t0


def calculer(liste, dossier, sortie, jobs=1):
    """Calcule les personnes qui manquent. N'affiche AUCUN score. Retourne les erreurs."""
    a_faire = [s for s in liste if lire_fait(sortie, s) is None]
    print(f"  {len(liste) - len(a_faire)} personnes déjà calculées, {len(a_faire)} à calculer" + (f" avec {jobs} processus" if jobs > 1 else ""))
    erreurs, t0 = [], time.time()

    def suivre(i, s, erreur, secondes):
        reste = (time.time() - t0) / i * (len(a_faire) - i)
        etat = "faite" if erreur is None else f"ÉCHEC ({erreur})"
        print(f"  S{s:03d} {etat} en {secondes:.0f} s  [{i}/{len(a_faire)}]  reste environ {int(reste // 3600)} h {int(reste % 3600 // 60):02d}", flush=True)
        if erreur is not None:
            erreurs.append((s, erreur))

    taches = [(s, str(dossier), str(sortie)) for s in a_faire]
    if jobs > 1 and len(taches) > 1:
        fils = max(1, (os.cpu_count() or 1) // jobs)
        with ProcessPoolExecutor(max_workers=jobs, initializer=limiter, initargs=(fils,)) as groupe:
            for i, futur in enumerate(as_completed([groupe.submit(travail, t) for t in taches]), 1):
                suivre(i, *futur.result())
    else:
        for i, t in enumerate(taches, 1):
            suivre(i, *travail(t))
    return erreurs


# ================================================================ 4. les mesures et le critère
def detection_2fa(p, run, u, action, rien, periode, cfg=bu.REGLAGES):
    """(détection %, seuil) du meilleur seuil, choisi après coup, à au plus 2 fausses commandes par minute de repos propre.
    Règle de commande de bench_utils : score au-dessus du seuil, puis 4 s sans commande."""
    zone = np.where(rien, "repos", np.where(action, "mains", "autre")).astype(object)
    tout = np.ones(len(p), bool)
    imageries = len(np.unique(periode[action]))
    meilleur = (0.0, float(np.max(p)))                                           # au maximum : aucune commande
    for seuil in np.concatenate([[np.min(p) - 1e-9], np.unique(p)]):
        tirs, comptable = bu.declencher(p, seuil, run, u, zone, cfg)
        if bu.fausses_par_minute(tirs, comptable, zone, tout, cfg) > FAUSSES_MIN + 1e-9:
            continue
        det = 100 * len(np.unique(periode[tirs & action])) / imageries
        if (det, seuil) > meilleur:
            meilleur = (det, float(seuil))
    return meilleur


def commandes_min(p, u, seuil, cfg=bu.REGLAGES):
    """Commandes par minute sur un repos continu."""
    zone = np.full(len(p), "repos", dtype=object)
    tirs, comptable = bu.declencher(p, seuil, np.zeros(len(p)), u, zone, cfg)
    return float(bu.fausses_par_minute(tirs, comptable, zone, np.ones(len(p), bool), cfg))


def mesurer(z):
    """Toutes les mesures d'une personne, depuis ses scores gardés."""
    action, rien, rien0 = z["action"], z["rien"], z["rien_m0"]
    pieds = action & (z["run"] == 14) & (z["nom"] == "T2")                        # run 14 : T2 = les deux pieds
    auc = lambda p, pos, neg: float(roc_auc_score(pos[pos | neg], p[pos | neg])) if pos.any() and neg.any() else np.nan
    m = {"n_appris_action": int((z["y"] == 1).sum()), "n_appris_rien": int((z["y"] == 0).sum()),
         "n_note_action": int(action.sum()), "n_note_rien": int(rien.sum())}
    for k in METHODES:
        p = z[f"p_{k}"]
        det, seuil = detection_2fa(p, z["run"], z["u"], action, rien, z["periode"])
        m.update({f"auc_{k}": auc(p, action, rien), f"auc_marge0_{k}": auc(p, action, rien0),
                  f"auc_pieds_{k}": auc(p, pieds, rien), f"auc_mains_{k}": auc(p, action & ~pieds, rien),
                  f"auc_melange_{k}": auc(z[f"melange_{k}"], action, rien),
                  f"detection_{k}": det, f"commandes_min_run1_{k}": commandes_min(z[f"p1_{k}"], z["u1"], seuil)})
    m["d"] = m["auc_N"] - m["auc_R"]
    return m


def verdict(auc_r, auc_n):
    """Le critère figé : quatre conditions, toutes exigées."""
    d = np.asarray(auc_n, float) - np.asarray(auc_r, float)
    bas, haut = bu.ic95(d)
    hausse, requis = int((d > 0).sum()), math.ceil(2 * len(d) / 3 - 1e-9)
    moyenne_n = float(np.mean(auc_n))
    criteres = [(f"moyenne de d >= +{ECART_MIN}", bool(d.mean() >= ECART_MIN - 1e-12), f"{d.mean():+.4f}"),
                ("bas de l'IC95 de la moyenne de d > 0", bool(bas > 0), f"[{bas:+.4f} ; {haut:+.4f}]"),
                (f"d > 0 chez au moins {requis} personnes sur {len(d)}", hausse >= requis, f"{hausse}"),
                (f"moyenne de AUC(N) >= {PLANCHER_AUC}", bool(moyenne_n >= PLANCHER_AUC - 1e-12), f"{moyenne_n:.4f}")]
    return criteres, all(ok for _, ok, _ in criteres)


def controles_calcul(faits, retenus, mesures, bornes=BORNES_MELANGE):
    """Section 0, sur les résultats calculés. `faits` = {sujet: (tableaux, fiche)}."""
    fiches = {s: f for s, (_, f) in faits.items()}

    def tous(nom, test, detail=""):
        faux = [s for s, (z, f) in faits.items() if not test(z, f)]
        return nom, bool(faits) and not faux, (f"faux pour {faux[:6]}" if faux else detail)

    def effectifs(z, f):
        c = f["comptes_coupes"]
        return ((z["y"] == 1).sum(), (z["y"] == 0).sum(), z["action"].sum(), z["rien"].sum()) == (
            c["appris_action_m0.5"], c["appris_rien_m1"], c["notes_action_m0.5"], c["notes_rien_m1"])

    c = [tous("R : 64 électrodes ; N : 26 nombres", lambda z, f: (f["canaux"], f["traits"]) == (N_CANAUX, N_TRAITS)),
         tous("R et N décident aux mêmes instants", lambda z, f: f["memes_decisions"]),
         tous("le plancher de variance n'a jamais servi", lambda z, f: f["borne"] == 0),
         tous("apprentissage : runs 4 à 10 seulement", lambda z, f: set(z["runs_appris"].tolist()) <= set(inv.RUNS_APPRIS)),
         tous("notation : runs 12 et 14 seulement", lambda z, f: set(z["run"].tolist()) == set(inv.RUNS_NOTES)),
         tous("fenêtres apprises sans recouvrement", lambda z, f: bool((np.diff(np.sort(z["u_appris"])) >= bu.REGLAGES.duree_s - 1e-6).all())),
         tous("étiquettes apprises vraies (refait échantillon par échantillon)", lambda z, f: f["etiquettes_vraies"]),
         tous("effectifs appris et notés = comptage des fichiers", effectifs)]
    for k in METHODES:
        v = float(np.mean([mesures[s][f"auc_melange_{k}"] for s in faits])) if faits else np.nan
        c.append((f"contrôle négatif, {k} : étiquettes mélangées -> AUC moyenne entre {bornes[0]:g} et {bornes[1]:g}",
                  bool(bornes[0] <= v <= bornes[1]), f"{v:.3f}"))
    c.append(("toutes les personnes retenues sont calculées", set(fiches) == set(retenus), f"{len(fiches)}/{len(retenus)}"))
    return c


def afficher_resultats(mesures):
    df = pd.DataFrame(mesures).T
    ligne = lambda nom, v, s="": f"  {nom:<10}{np.mean(v):>{s}10.3f}{np.median(v):>{s}10.3f}{np.min(v):>{s}10.3f}{np.max(v):>{s}10.3f}"
    print(f"\n=== RÉSULTATS ({len(df)} personnes ; AUC repos contre imagerie, runs 12 et 14) ===")
    print(f"  {'':<10}{'moyenne':>10}{'médiane':>10}{'min':>10}{'max':>10}")
    print(ligne("AUC R", df.auc_R))
    print(ligne("AUC N", df.auc_N))
    print(ligne("d = N - R", df.d, "+"))
    criteres, ok = verdict(df.auc_R.values, df.auc_N.values)
    print("\n=== VERDICT (critère figé, 4 conditions) ===")
    for nom, vrai, detail in criteres:
        print(f"  [{'OUI' if vrai else 'NON'}] {nom} : {detail}")
    print(f"\nVERDICT : {'RÉUSSI' if ok else 'NON RÉUSSI'}")
    print("  suite prévue : " + ("figer le protocole de confirmation AVANT de télécharger Lee2019." if ok
                                 else "piste en flux libre close ; prototype en fenêtre d'écoute."))
    print("\n--- Information, jamais jugée (moyennes sur les personnes) ---")
    print(f"  personnes avec AUC(N) >= {PLANCHER_AUC} : {int((df.auc_N >= PLANCHER_AUC).sum())}/{len(df)} "
          f"(R : {int((df.auc_R >= PLANCHER_AUC).sum())})")
    print(f"  {'':<46}{'R':>8}{'N':>8}")
    for cle, titre, n in (("auc_marge0", "AUC, sans marge de repos à la notation", 3), ("auc_mains", "AUC, repos contre imagerie des mains", 3),
                          ("auc_pieds", "AUC, repos contre imagerie des pieds", 3), ("detection", "détection % à <= 2 fausses/min (après coup)", 1),
                          ("commandes_min_run1", "commandes/min sur le run 1, même seuil", 2)):
        print(f"  {titre:<46}" + "".join(f"{df[f'{cle}_{k}'].mean():>8.{n}f}" for k in METHODES))
    print("  La détection est très grossière par personne (environ 36 s de repos propre) : seules les moyennes se lisent.")


# ================================================================ 5. parité avec le banc 16 (BCI IV jeu 1)
def parite(sortie=SORTIE, dossier_iv1=None, cache=None, csv16=BANC16_CSV, empreintes=None, empreinte_csv=None):
    """R de ce banc = ligne K du banc 16 ; la chaîne depuis le signal brut redonne le cache (sujet b). Écrit la preuve."""
    from experiments import banc_essai_13 as b13
    from experiments import banc_essai_15 as b15
    from experiments import banc_essai_16 as b16

    dossier_iv1, cache = dossier_iv1 or b13.DOSSIER, cache or b15.CACHE
    preuve = Path(sortie) / "parite.json"
    preuve.unlink(missing_ok=True)
    print("=== Parité sur BCI IV jeu 1 (environ 15 min) ===", flush=True)
    controles = controles_empreintes(empreintes or EMPREINTES_CODE, chemins_code())
    controles += controles_empreintes({"resultats_banc_essai_test16.csv": empreinte_csv or EMPREINTES_CSV["resultats_banc_essai_test16.csv"]},
                                      {"resultats_banc_essai_test16.csv": csv16})
    if not afficher_controles(controles):
        print("\nPARITÉ EN ÉCHEC : un fichier n'est pas celui du protocole. Envoyer cet affichage.")
        return 1
    ref = pd.read_csv(csv16)
    ref = ref[ref.variante == "K"]
    resultats = []
    for s in b13.SUJETS:
        try:
            cal, evp = b13.charger_sujet(s, dossier_iv1)
            cfg = b13.cfg_sujet(cal["classes"])
            mat = b15.lire_cache(cache, s, dossier_iv1, cfg)
        except (b13.ErreurLecture, OSError) as e:
            print(f"\nPARITÉ IMPOSSIBLE, sujet {s} : {e}\nIl faut les fichiers BCI IV et le cache du banc 15. Envoyer cet affichage.")
            return 1
        plan = b16.planifier(mat, cal, evp, cfg)
        X, y, _ = b16.exemples(mat["cal_cov"], *plan["K"][0])
        p = scores_r(X, y, mat["ev_cov"])                                        # la fonction R de CE banc
        lignes, extra, _ = b16.noter(b15.detecter(mat, cfg, "T")[0], p, evp, cfg, plan["tranche"], "K")
        na, nr = int((y == 1).sum()), int((y == 0).sum())
        extra.update({"n_modeles": 1, "n_action_min": na, "n_action_max": na, "n_rien_min": nr, "n_rien_max": nr})
        attendu = {(r.ligne, r.mesure): float(r.valeur) for r in ref[ref.sujet == s].itertuples()}
        n, ecarts = b15.comparer_valeurs(attendu, b15.valeurs(lignes, extra))
        auc = attendu.get(("info", "auc_eval"), np.nan)
        resultats.append((f"sujet {s} : R redonne la ligne K du banc 16", n > 100 and not ecarts,
                          f"{n} valeurs à 1e-9, AUC {auc:.3f}" if not ecarts else f"{len(ecarts)} écarts sur {n} : {ecarts[:2]}"))
        afficher_controles(resultats[-1:])
        if s == "b":
            coupe = int(round(mat["coupe_s"] * cal["sf"]))
            f_cal = decisions_r([{"sf": cal["sf"], "x": cal["x"][:, :coupe]}, {"sf": cal["sf"], "x": cal["x"][:, coupe:]}], cfg)
            f_ev = decisions_r([{"sf": evp["sf"], "x": evp["x"]}], cfg)
            ecarts = []
            for f, nom in ((f_cal, "cal"), (f_ev, "ev")):
                if f["cov"].shape != mat[f"{nom}_cov"].shape or not np.allclose(f["u"], mat[f"{nom}_u"], rtol=0, atol=1e-9):
                    ecarts.append(np.inf)
                    continue
                brut = mat[f"{nom}_brut"]
                ecarts += [float(np.abs(f["brut"] - brut).max() / np.abs(brut).max()), float(np.abs(f["cov"] - mat[f"{nom}_cov"]).max())]
            resultats.append(("sujet b : la chaîne depuis le signal brut redonne le cache", max(ecarts) <= 1e-10,
                              f"écart au plus {max(ecarts):.1e}"))
            afficher_controles(resultats[-1:])
    if not all(ok for _, ok, _ in resultats) or len(resultats) != len(b13.SUJETS) + 1:
        print("\nPARITÉ EN ÉCHEC : ne pas lancer le banc, envoyer cet affichage.")
        return 1
    preuve.parent.mkdir(parents=True, exist_ok=True)
    preuve.write_text(json.dumps({"code": empreinte_execution(), "versions": versions()}), encoding="utf-8")
    print(f"\nPARITÉ OK (preuve écrite : {preuve})")
    return 0


def parite_faite(sortie):
    try:
        p = json.loads((Path(sortie) / "parite.json").read_text(encoding="utf-8"))
        return p["code"] == empreinte_execution() and p["versions"] == versions()
    except (OSError, ValueError, KeyError):
        return False


# ================================================================ 6. mode --sujets
def sujets(dossier=inv.DONNEES, sortie=SORTIE, retenus=RETENUS, jobs=1, empreintes=None, empreintes_csv=None, csv16=BANC16_CSV,
           bornes=BORNES_MELANGE, args_parite=None):
    t0 = time.time()
    sortie = Path(sortie)
    csv_sujets, csv_runs = sortie / "inventaire_sujets.csv", sortie / "inventaire_runs.csv"
    print("=== 0. CONTRÔLES (étape A : code, CSV, parité) ===")
    controles = controles_empreintes(empreintes or EMPREINTES_CODE, chemins_code())
    controles += controles_empreintes(empreintes_csv or EMPREINTES_CSV,
                                      {"inventaire_sujets.csv": csv_sujets, "inventaire_runs.csv": csv_runs,
                                       "resultats_banc_essai_test16.csv": csv16})
    if not afficher_controles(controles):
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape A). Rien n'a été décodé.")
        return 1
    if not parite_faite(sortie):
        print("\nPas de preuve de parité pour ce code : je la fais maintenant.")
        if parite(sortie, csv16=csv16, **(args_parite or {})) != 0:
            return 1
    else:
        print("  [OK] parité sur BCI IV déjà prouvée avec ce code (parite.json)")

    print(f"\n=== 1. CALCUL ({len(retenus)} personnes ; aucun score affiché) ===", flush=True)
    erreurs = calculer(retenus, dossier, sortie, jobs)
    faits = {s: f for s in retenus if (f := lire_fait(sortie, s)) is not None}
    if erreurs or len(faits) != len(retenus):
        print(f"\nAUCUN VERDICT : {len(retenus) - len(faits)} personne(s) non calculée(s). Relancer la même commande ; si cela se répète, envoyer l'affichage.")
        return 1

    print("\n=== 0. CONTRÔLES (étape B : fichiers et calculs) ===")
    mesures = {s: mesurer(z) for s, (z, _) in faits.items()}
    controles = controles_fichiers({s: f for s, (_, f) in faits.items()}, retenus, csv_sujets, csv_runs)
    controles += controles_calcul(faits, retenus, mesures, bornes)
    ok = afficher_controles(controles)
    fichier = sortie / NOM_CSV
    pd.DataFrame([{"sujet": s, **m} for s, m in mesures.items()]).to_csv(fichier, index=False)
    if not ok:                                                                   # aucun chiffre à l'écran : on répare avant de regarder
        print("\nAUCUN VERDICT : au moins un contrôle n'est pas OK (étape B). Aucun résultat n'est affiché.")
        print(f"CSV écrit pour audit : {fichier}. Envoyer cet affichage en entier.")
        return 2
    informer_coupe({s: f for s, (_, f) in faits.items()})
    afficher_resultats(mesures)
    print(f"\nCSV : {fichier}  ({(time.time() - t0) / 60:.1f} min pour cette exécution)")
    return 0


# ================================================================ 7. autotest (données inventées)
def muet(f, *args, **kw):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        retour = f(*args, **kw)
    return retour, tampon.getvalue()


def faux_sujet(dossier, s, effet=True, n_essais=12, imagerie_dans_repos=False):
    """Sujet inventé au format PhysioNet : un 11 Hz sur C3 et C4, affaibli pendant l'imagerie si `effet` ; la fin de chaque
    fichier est figée à zéro pendant 0,9 s et mord de 0,1 s sur la dernière annotation, comme sur les vrais fichiers."""
    rng = np.random.default_rng(1000 + s)
    noms = [(c[0] + c[1:].lower()).ljust(4, ".") for c in inv.CANAUX_64]
    racine = Path(dossier) / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0" / f"S{s:03d}"
    for run in inv.RUNS:
        if run == inv.RUN_REPOS:
            duree, evts = 61, [(0, 60.2, "T0")]
            if imagerie_dans_repos:
                evts = [(0, 0.1, "T0"), (0.1, 60.1, "T1")]
        else:
            duree, evts = n_essais * 8 + 1, []
            for k in range(n_essais):
                evts += [(8 * k, 4.0, "T0"), (8 * k + 4, 4.0, inv.TACHES[k % 2])]
            evts[-1] = (evts[-1][0], 4.2, evts[-1][2])
        t = np.arange(duree * 160) / 160
        x = rng.normal(0.0, 8.0, (64, len(t)))
        amplitude = np.full(len(t), 9.0)
        if effet:
            for debut, d, nom in evts:
                if nom in inv.TACHES:
                    amplitude[int(debut * 160):int((debut + d) * 160)] = 4.0
        for c in ("C3", "C4"):
            x[inv.CANAUX_64.index(c)] += amplitude * np.sin(2 * np.pi * 11 * t + rng.uniform(0, 2 * np.pi))
        x[:, -144:] = 0.0
        inv.ecrire_edf(racine / f"S{s:03d}R{run:02d}.edf", noms, x, 160, evts)


def scene(dossier, numeros, sortie, **reglages):
    """Fichiers inventés + leur inventaire. Retourne les empreintes des deux CSV."""
    for s in numeros:
        faux_sujet(dossier, s, **reglages.get(f"s{s}", reglages.get("tous", {})))
    muet(inv.inventaire, numeros, Path(dossier), Path(sortie))
    return {n: empreinte(Path(sortie) / n) for n in ("inventaire_sujets.csv", "inventaire_runs.csv")}


def test_unites(T):
    print("\n--- 1. coupe de la fin, règle du run 1, mesures, critère (réponses calculées à la main) ---")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 1000))
    y = x.copy()
    y[:, -81:] = 0.0
    T.verifier("81 échantillons figés sur toutes les électrodes : coupés", longueur_utile(y) == 919)
    y = x.copy()
    y[:, -100:] = np.arange(5)[:, None] + 1.0
    T.verifier("queue figée à une valeur non nulle, différente par électrode : coupée", longueur_utile(y) == 900)
    y = x.copy()
    y[:, -7:] = 0.0
    T.verifier("7 échantillons figés : laissés", longueur_utile(y) == 1000 and longueur_utile(x) == 1000)
    y = x.copy()
    y[:4, -81:] = 0.0
    T.verifier("figé sur 4 électrodes sur 5 : non coupé, et le contrôle de fin le voit",
               longueur_utile(y) == 1000 and abs(palier_de_fin(y, 160) - 81 / 160) < 1e-12 and palier_de_fin(x, 160) == 1 / 160)

    base = {"sf": 160.0, "manquants": [], "inconnues": [], "plat_s": 0.0, "duree_s": 61.0, "taches_s": [], "repos_s": [60.2],
            "evts": [], "chevauchement_s": 0.0}
    img = dict(base, duree_s=125.0, taches_s=[4.0] * 15, evts=[(0, 4.0, "T0")] * 30)
    infos = {run: (base if run == 1 else img) for run in inv.RUNS}
    T.verifier("règle : personne propre retenue", raisons_17(infos) == [], str(raisons_17(infos)))
    T.verifier("règle : imagerie dans le run 1 (cas S089) écartée", len(raisons_17({**infos, 1: dict(base, taches_s=[60.05], repos_s=[0.1])})) == 2)
    T.verifier("règle : 49 s de T0 dans le run 1 écartée, 50 s retenue",
               raisons_17({**infos, 1: dict(base, repos_s=[49.0])}) != [] and raisons_17({**infos, 1: dict(base, repos_s=[50.0])}) == [])

    # repos : 80 décisions (40 s, donc 1 fausse permise à 2/min, 2 à 3/min) puis deux imageries de 8 décisions
    u = np.arange(100) * 0.5
    rien, action = np.zeros(100, bool), np.zeros(100, bool)
    rien[:80] = True
    action[80:88] = action[92:100] = True
    periode = np.where(rien, 0, np.where(np.arange(100) < 90, 1, 2))
    p = np.zeros(100)
    p[[4, 30, 82, 94]] = 0.9, 0.8, 0.85, 0.5
    p[5] = 0.82                                                                  # dans les 4 s sans commande : sans effet
    det, seuil = detection_2fa(p, np.zeros(100), u, action, rien, periode)
    T.verifier("détection à <= 2 fausses/min : 1 imagerie sur 2, et le plus haut seuil qui y arrive", (det, seuil) == (50.0, 0.82),
               f"{det:g} % à {seuil:g}")
    q = np.zeros(120)
    q[[0, 3, 40, 100]] = 1.0                                                     # la 2e tombe dans les 4 s sans commande
    T.verifier("commandes/min sur un repos continu", abs(commandes_min(q, np.arange(120) * 0.5, 0.5) - 3.0) < 1e-9)

    r = np.full(104, 0.70)
    juge = lambda n, ref=r: verdict(ref, n)
    T.verifier("critère : +0,05 pile et AUC(N) = 0,75 -> réussi", juge(r + 0.05)[1])
    T.verifier("critère : +0,049 -> non", not juge(r + 0.049)[0][0][1])
    T.verifier("critère : AUC(N) 0,749 -> non, même avec +0,05", not juge(r + 0.049 - 0.0, r - 0.05)[0][3][1])
    n69 = r + np.where(np.arange(104) < 69, 0.2, -0.001)
    n70 = r + np.where(np.arange(104) < 70, 0.2, -0.001)
    T.verifier("critère : 69 personnes en hausse sur 104 -> non ; 70 -> oui", not juge(n69)[0][2][1] and juge(n70)[0][2][1])
    T.verifier("critère : écart moyen positif mais très dispersé -> IC95 refuse", not juge(r + np.where(np.arange(104) % 2, 0.5, -0.39))[0][1][1])


def test_exemples(T, tmp):
    print("\n--- 2. fenêtres apprises et chaîne N ---")
    faux_sujet(tmp, 21)
    runs = examiner(lire_sujet(21, tmp)[0])[0]
    flux = [runs[r] for r in inv.RUNS_FLUX]
    T.verifier("la fin figée est coupée (97 s -> 96,1 s)", all(r["rogne_ech"] == 144 for r in runs.values()))
    num, _, cumul, valide = inv.grille_runs([r["x"].shape[1] for r in flux], [r["sf"] for r in flux])
    dec = {"run": num[valide], "u": cumul[valide]}
    action, rien, periode, nom = marquer(dec, flux)
    idx, y = choisir_exemples(dec, action, rien)
    T.verifier("étiquettes : le contrôle échantillon par échantillon accepte les vraies", verifier_exemples(dec, flux, idx, y), f"{len(y)} fenêtres")
    attendu = inv.compter({run: inv.analyser_run(r) for run, r in runs.items()})
    T.verifier("apprentissage : runs 4 à 10 seulement, effectifs = comptage de l'inventaire",
               set(np.array(inv.RUNS_FLUX)[dec["run"][idx]].tolist()) == set(inv.RUNS_APPRIS)
               and (int((y == 1).sum()), int((y == 0).sum())) == (attendu["appris_action_m0.5"], attendu["appris_rien_m1"]))
    T.verifier("contrôle négatif : étiquettes inversées refusées", not verifier_exemples(dec, flux, idx, 1 - y))
    T.verifier("contrôle négatif : fenêtres prises 3 décisions plus tard refusées", not verifier_exemples(dec, flux, idx + 3, y))
    T.verifier("annotations : T2 n'apparaît que sur des décisions « action »", set(nom[action]) == {"T1", "T2"} and set(nom[rien]) == {"T0"})
    n = chaine_n(flux)
    ancienne = inv.chaine_n(flux, inv.controle_montage()[1])
    T.verifier("chaîne N = celle de l'inventaire quand le plancher ne sert pas",
               n["borne"] == 0 and np.array_equal(n["x"], ancienne["x"]) and np.array_equal(n["u"], ancienne["u"]))
    plat = dict(flux[0], x=np.zeros_like(flux[0]["x"]))
    with np.errstate(all="raise"):
        z = chaine_n([plat])
    T.verifier("signal nul : aucun logarithme de zéro, et le plancher est compté", z["borne"] > 0 and np.isfinite(z["x"]).all())


def test_parite(T, tmp):
    print("\n--- 3. parité avec le banc 16, sur un faux jeu BCI IV (quelques minutes) ---", flush=True)
    from experiments import banc_essai_13 as b13
    from experiments import banc_essai_15 as b15
    from experiments import banc_essai_16 as b16
    donnees, cache = tmp / "iv1", tmp / "cache"
    b16.fabriquer_scene(donnees, 10)
    res, extra = {}, {}
    for s in b13.SUJETS:
        cal, evp = b13.charger_sujet(s, donnees)
        cfg = b13.cfg_sujet(cal["classes"])
        mat = b15.construire_matrices(cal, evp, cfg)
        b15.ecrire_cache(cache, s, mat, donnees)
        r = b16.traiter(mat, cal, evp, cfg)
        res[s] = {l: r["out"][l]["lignes"] for l in b16.LIGNES}
        extra[s] = {l: r["out"][l]["extra"] for l in b16.LIGNES}
    csv16 = b16.ecrire_csv(res, extra, b13.SUJETS, tmp)
    ici = {n: empreinte(p) for n, p in chemins_code().items()}                    # le bout en bout ne juge pas les empreintes
    args = dict(dossier_iv1=donnees, cache=cache, empreintes=ici)
    code, texte = muet(parite, tmp / "par", csv16=csv16, empreinte_csv=empreinte(csv16), **args)
    T.verifier("parité réussie sur 4 sujets + chaîne brute, preuve écrite", code == 0 and parite_faite(tmp / "par")
               and texte.count("[OK] sujet") == 5, texte.splitlines()[-1])
    faux = pd.read_csv(csv16)
    faux.loc[(faux.sujet == "f") & (faux.variante == "K") & (faux.ligne == "C2") & (faux.mesure == "justes"), "valeur"] += 0.001
    faux.to_csv(tmp / "faux.csv", index=False)
    code, texte = muet(parite, tmp / "par", csv16=tmp / "faux.csv", empreinte_csv=empreinte(tmp / "faux.csv"), **args)
    T.verifier("une valeur K changée de 0,001 -> échec, preuve effacée", code == 1 and not parite_faite(tmp / "par")
               and "[ÉCHEC] sujet f" in texte)
    code, texte = muet(parite, tmp / "par", csv16=csv16, empreinte_csv=empreinte(csv16), **dict(args, cache=tmp / "nulle_part"))
    T.verifier("cache absent -> message clair, pas de preuve", code == 1 and "PARITÉ IMPOSSIBLE" in texte and not parite_faite(tmp / "par"))
    code, texte = muet(parite, tmp / "par", csv16=csv16, empreinte_csv="0" * 64, **args)
    T.verifier("CSV du banc 16 non conforme -> arrêt avant tout calcul", code == 1 and "sujet a" not in texte)

    vraie = globals()["scores_r"]
    globals()["scores_r"] = lambda c, y, cn: sklearn.pipeline.make_pipeline(
        pyriemann.tangentspace.TangentSpace(metric="riemann"),
        LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")).fit(c, y).predict_proba(cn)[:, 1]
    try:
        code, texte = muet(parite, tmp / "par", csv16=csv16, empreinte_csv=empreinte(csv16), **args)
    finally:
        globals()["scores_r"] = vraie
    T.verifier("contrôle négatif : une recette R différente (C = 0,5) -> échec", code == 1)
    return {"csv16": csv16, "args_parite": args, "ici": ici}


def test_bout_en_bout(T, tmp, par):
    print("\n--- 4. bout en bout sur fichiers inventés (quelques minutes) ---", flush=True)
    d, sortie = tmp / "donnees", tmp / "res"
    h = scene(d, (1, 2, 3, 5), sortie, s5={"imagerie_dans_repos": True})
    code, texte = muet(fichiers_mode, d, sortie, liste=(1, 2, 3, 5), exclus=(5,), empreintes_csv=h)
    T.verifier("--fichiers : OK, la personne au repos faussé est écartée", code == 0 and "écartées : [5]" in texte,
               "" if code == 0 else texte[-900:])
    code, texte = muet(fichiers_mode, d, sortie, liste=(1, 2, 3, 5), exclus=(), empreintes_csv=h)
    T.verifier("--fichiers : liste gelée différente -> échec", code == 1)

    csv16 = par["csv16"]
    h["resultats_banc_essai_test16.csv"] = empreinte(csv16)
    commun = dict(dossier=d, sortie=sortie, retenus=(1, 2, 3), empreintes=par["ici"], empreintes_csv=h, csv16=csv16,
                  bornes=(0.05, 0.95), args_parite={k: v for k, v in par["args_parite"].items() if k != "empreintes"} | {
                      "empreintes": par["ici"], "empreinte_csv": h["resultats_banc_essai_test16.csv"]})
    code, texte = muet(sujets, **commun)
    T.verifier("--sujets : code 0, parité faite d'elle-même, contrôles OK, verdict affiché",
               code == 0 and "PARITÉ OK" in texte and "\nVERDICT :" in texte and "[ÉCHEC]" not in texte,
               "" if code == 0 else texte[-1500:])
    if code != 0:
        return
    df = pd.read_csv(sortie / NOM_CSV)
    T.verifier("effet planté : N et R le trouvent", df.auc_N.min() > 0.8 and df.auc_R.min() > 0.6,
               f"N {df.auc_N.round(2).tolist()}, R {df.auc_R.round(2).tolist()}")
    recalcul = []
    for s in (1, 2, 3):
        z, _ = lire_fait(sortie, s)
        sel = z["action"] | z["rien"]
        recalcul += [abs(roc_auc_score(z["action"][sel], z[f"p_{k}"][sel]) - float(df[df.sujet == s][f"auc_{k}"].iloc[0])) for k in METHODES]
    T.verifier("AUC du CSV = AUC recalculée depuis les scores gardés", max(recalcul) < 1e-12)

    code, texte = muet(sujets, **commun)
    T.verifier("reprise : rien n'est recalculé, parité non refaite", code == 0 and "3 personnes déjà calculées, 0 à calculer" in texte
               and "déjà prouvée" in texte)
    avant = {s: lire_fait(sortie, s)[0] for s in (1, 2)}
    for s in (1, 2):
        fichier_sujet(sortie, s).unlink()
    code, texte = muet(sujets, jobs=2, **commun)
    ecart = max(float(np.abs(avant[s][c] - lire_fait(sortie, s)[0][c]).max()) for s in (1, 2) for c in ("p_R", "p_N", "p1_R", "melange_R"))
    T.verifier("--jobs 2 : deux personnes refaites, mêmes scores", code == 0 and "1 personnes déjà calculées, 2 à calculer" in texte
               and ecart < 1e-9, f"écart {ecart:.1e}")

    code, texte = muet(sujets, **dict(commun, bornes=(0.4999, 0.5001)))
    T.verifier("un contrôle en échec -> code 2 et AUCUN résultat affiché", code == 2 and "\nVERDICT :" not in texte
               and "=== RÉSULTATS" not in texte and "Aucun résultat" in texte)
    faux_sujet(d, 4)                                                             # fichier abîmé exprès (aucun téléchargement)
    abime = next(Path(d).rglob("S004R08.edf"))
    abime.write_bytes(abime.read_bytes()[:300])
    code, texte = muet(sujets, **dict(commun, retenus=(1, 2, 3, 4)))
    T.verifier("une personne non calculable -> aucun verdict", code == 1 and "S004 ÉCHEC" in texte and "\nVERDICT :" not in texte)
    code, texte = muet(sujets, **dict(commun, empreintes_csv={**h, "inventaire_sujets.csv": "0" * 64}))
    T.verifier("CSV d'inventaire non conforme -> arrêt avant tout calcul", code == 1 and "1. CALCUL" not in texte)

    faits = {s: lire_fait(sortie, s) for s in (1, 2, 3)}
    mesures = {s: mesurer(z) for s, (z, _) in faits.items()}
    echoue = lambda f, mot: any(mot in nom and not ok for nom, ok, _ in controles_calcul(f, (1, 2, 3), mesures, (0.0, 1.0)))
    z1, f1 = faits[1]
    cas = (("apprentissage : runs", dict(z1, runs_appris=np.where(np.arange(len(z1["y"])) == 0, 12, z1["runs_appris"])), f1),
           ("effectifs", dict(z1, y=np.where(np.arange(len(z1["y"])) == 0, 1 - z1["y"][0], z1["y"])), f1),
           ("recouvrement", dict(z1, u_appris=np.r_[z1["u_appris"][1] + 0.5, z1["u_appris"][1:]]), f1),
           ("plancher", z1, dict(f1, borne=1)), ("étiquettes apprises", z1, dict(f1, etiquettes_vraies=False)),
           ("mêmes instants", z1, dict(f1, memes_decisions=False)))
    for mot, z, f in cas:
        T.verifier(f"faute glissée dans un résultat -> contrôle « {mot} » en échec", echoue({**faits, 1: (z, f)}, mot))
    fiches = {s: f for s, (_, f) in faits.items()}
    gonflee = dict(fiches[1], comptes=dict(fiches[1]["comptes"], appris_rien_m1=fiches[1]["comptes"]["appris_rien_m1"] + 1))
    res = controles_fichiers({**fiches, 1: gonflee}, (1, 2, 3), sortie / "inventaire_sujets.csv", sortie / "inventaire_runs.csv")
    T.verifier("un compte différent de l'inventaire -> échec", any("comptes = inventaire" in nom and not ok for nom, ok, _ in res))

    d0, s0 = tmp / "sans", tmp / "res_sans"
    h0 = scene(d0, (11, 12), s0, tous={"effet": False})
    h0["resultats_banc_essai_test16.csv"] = h["resultats_banc_essai_test16.csv"]
    code, texte = muet(sujets, **dict(commun, dossier=d0, sortie=s0, retenus=(11, 12), empreintes_csv=h0))
    df = pd.read_csv(s0 / NOM_CSV)
    T.verifier("aucun effet planté : AUC proches de 0,5 et NON RÉUSSI", code == 0 and "VERDICT : NON RÉUSSI" in texte
               and df[["auc_R", "auc_N"]].values.max() < 0.75 and df[["auc_R", "auc_N"]].values.min() > 0.25,
               f"R {df.auc_R.round(2).tolist()}, N {df.auc_N.round(2).tolist()}")


def autotest():
    T = inv.Test()
    t0 = time.time()
    print("=== AUTOTEST banc 17 (données inventées : aucun fichier réel lu) ===")
    for nom, ok, detail in controles_empreintes(EMPREINTES_CODE, chemins_code()):
        T.verifier(nom, ok, detail)
    test_unites(T)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        test_exemples(T, Path(tmp) / "ex")
        par = test_parite(T, Path(tmp))
        test_bout_en_bout(T, Path(tmp), par)
    print(f"\n{T.total - T.echecs}/{T.total} contrôles OK en {(time.time() - t0) / 60:.1f} min")
    print("AUTOTEST OK" if not T.echecs else "AUTOTEST EN ÉCHEC : ne pas lancer le reste, envoyer cette sortie")
    return 1 if T.echecs else 0


def main():
    with contextlib.suppress(AttributeError, io.UnsupportedOperation):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mne.set_log_level("ERROR")
    ap = argparse.ArgumentParser(description="Banc 17 : représentation courte contre recette actuelle")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--autotest", action="store_true", help="données inventées : le script se teste lui-même")
    mode.add_argument("--fichiers", action="store_true", help="aucun décodage : lecture, coupe des fins, comptage")
    mode.add_argument("--parite", action="store_true", help="BCI IV jeu 1 : R redonne la ligne K du banc 16")
    mode.add_argument("--sujets", action="store_true", help="le banc (reprend là où il s'est arrêté)")
    ap.add_argument("--jobs", type=int, default=1, help="personnes calculées en même temps (défaut 1)")
    ap.add_argument("--dossier", default=str(inv.DONNEES))
    a = ap.parse_args()
    if a.autotest:
        return autotest()
    if a.fichiers:
        return fichiers_mode(Path(a.dossier))
    if a.parite:
        return parite()
    return sujets(Path(a.dossier), jobs=max(1, a.jobs))


if __name__ == "__main__":
    sys.exit(main())
