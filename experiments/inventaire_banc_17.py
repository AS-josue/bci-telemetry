"""
Inventaire du banc 17 sur PhysioNet EEGMMIDB. AUCUN DÉCODAGE.

BUT : obtenir les vrais chiffres avant de figer claude/banc_17_protocole.md : électrodes, structure des fichiers,
sujets à écarter, nombre de fenêtres propres par sujet, durée de calcul.

MODES (depuis la racine du dépôt) :
    python -m experiments.inventaire_banc_17 --autotest      # fichiers EDF inventés, sans réseau : le script se teste lui-même
    python -m experiments.inventaire_banc_17 --chrono        # sujets 1 et 2 : durée de calcul, estimation pour tous
    python -m experiments.inventaire_banc_17 --inventaire    # les 109 sujets (environ 1,8 Go ; relancer reprend où il en était)

Termes. EDF : format de fichier EEG. Annotation : repère écrit dans le fichier (T0 = repos, T1/T2 = imagerie). Décision : une
fenêtre de 2 s, prise tous les 0,5 s. Fenêtre propre : qui tient en entier dans un repos ou dans une imagerie. Marge : secondes
jetées au début de la période. Amorçage : début du flux, où la référence n'existe pas encore. Laplacien : une électrode moins la
moyenne de ses 4 voisines.

Ce script n'apprend rien des réponses : en mode --chrono, le classifieur est ajusté sur des étiquettes FACTICES (0, 1, 0, 1…),
uniquement pour mesurer le temps ; aucune prédiction n'est calculée.
"""
import argparse
import contextlib
import io
import shutil
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.datasets import eegbci
from sklearn.linear_model import LogisticRegression

from src import bench_utils as bu

SORTIE = Path("results/banc_17")
DONNEES = Path("data/physionet")
SUJETS = tuple(range(1, 110))
RUN_REPOS, RUNS_APPRIS, RUNS_NOTES = 1, (4, 6, 8, 10), (12, 14)
RUNS_FLUX = RUNS_APPRIS + RUNS_NOTES          # mis bout à bout, dans l'ordre d'enregistrement
RUNS = (RUN_REPOS,) + RUNS_FLUX
TACHES = ("T1", "T2")
MARGES_ACTION, MARGES_REPOS = (0.0, 0.5), (0.0, 0.5, 1.0, 2.0)
MARGE_ACTION, MARGE_REPOS = 0.5, 1.0          # PROPOSÉES au protocole, pas encore figées
N_SUJETS_ESTIMES = 105

# Règle d'exclusion PROPOSÉE (à figer après lecture de l'inventaire, avant tout décodage)
SF = 160.0
DUREE_PERIODE_S = (3.0, 6.0)
N_TACHES = (12, 18)
CHEVAUCHEMENT_MAX_S = 0.1
PLAT_MAX_S = 1.0
RUN_REPOS_MIN_S = 50.0


# ================================================================ 1. les électrodes
GRILLE = [r.split() for r in (
    "F7 F5 F3 F1 Fz F2 F4 F6 F8",
    "FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8",
    "T7 C5 C3 C1 Cz C2 C4 C6 T8",
    "TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8",
    "P7 P5 P3 P1 Pz P2 P4 P6 P8")]
ELECTRODES_20 = "FC5 FC3 FC1 FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6".split()
BANDES_N = ((8.0, 13.0), (13.0, 30.0))
CANAUX_64 = (" ".join(" ".join(r) for r in GRILLE)
             + " Fp1 Fpz Fp2 AF7 AF3 AFz AF4 AF8 T9 T10 PO7 PO3 POz PO4 PO8 O1 Oz O2 Iz").split()
# Lee2019 : les 62 canaux EEG. Source : channels.tsv du sujet 1 (version BIDS NEMAR nm000338), texte seul, aucun signal.
CANAUX_LEE = ("Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 Pz P4 P8 PO9 O1 Oz O2 PO10 "
              "FC3 FC4 C5 C1 C2 C6 CP3 CPz CP4 P1 P2 POz FT9 FTT9h TTP7h TP7 TPP9h FT10 FTT10h TPP8h TP8 TPP10h F9 F10 AF7 AF3 "
              "AF4 AF8 PO3 PO4").split()


def voisins(e):
    """Les 4 voisins exacts dans la grille 10-10 : devant, derrière, à gauche, à droite."""
    for i, ligne in enumerate(GRILLE):
        if e in ligne:
            j = ligne.index(e)
            if not (0 < i < len(GRILLE) - 1 and 0 < j < len(ligne) - 1):
                raise ValueError(f"{e} est au bord de la grille")
            return GRILLE[i - 1][j], GRILLE[i + 1][j], ligne[j - 1], ligne[j + 1]
    raise ValueError(f"{e} n'est pas dans la grille")


def controle_montage():
    """(voisins absents de chaque jeu pour chaque électrode, électrodes utilisables sur les DEUX jeux)."""
    jeux = {"PhysioNet": set(CANAUX_64), "Lee2019": set(CANAUX_LEE)}
    manque = {e: {j: [v for v in (e,) + voisins(e) if v not in c] for j, c in jeux.items()} for e in ELECTRODES_20}
    return manque, [e for e in ELECTRODES_20 if not any(manque[e].values())]


# ================================================================ 2. lire un run
def fichiers(sujet, runs, dossier):
    """Chemins locaux ; télécharge depuis PhysioNet ce qui manque (empreinte vérifiée par MNE au téléchargement)."""
    return eegbci.load_data([sujet], list(runs), path=str(dossier), update_path=False, verbose="ERROR")


def lire_edf(chemin):
    raw = mne.io.read_raw_edf(chemin, preload=True, verbose="ERROR")
    eegbci.standardize(raw)                                              # « Fc5. » devient « FC5 »
    evts = sorted((float(a["onset"]), float(a["duration"]), str(a["description"])) for a in raw.annotations)
    return {"sf": float(raw.info["sfreq"]), "noms": list(raw.ch_names), "x": raw.get_data(), "evts": evts}


def plat_max(x, sf, periodes):
    """Plus long palier (valeur strictement constante sur une électrode) qui touche une période annotée, en secondes."""
    pire = 0.0
    for canal in x:
        bords = np.concatenate([[0], np.flatnonzero(np.diff(canal) != 0) + 1, [len(canal)]])
        longueurs = np.diff(bords)
        for k in np.flatnonzero(longueurs >= max(2, int(0.2 * sf))):
            if any(bords[k + 1] / sf > a and bords[k] / sf < b for a, b in periodes):
                pire = max(pire, longueurs[k] / sf)
    return float(pire)


def analyser_run(r):
    """Tout ce qu'on regarde d'un run, sans aucun modèle."""
    evts, sf = r["evts"], r["sf"]
    paires = list(zip(evts[:-1], evts[1:]))
    return {"sf": sf, "n_ech": int(r["x"].shape[1]), "duree_s": r["x"].shape[1] / sf, "evts": evts,
            "manquants": [c for c in CANAUX_64 if c not in r["noms"]],
            "en_trop": [c for c in r["noms"] if c not in CANAUX_64],
            "inconnues": sorted({l for _, _, l in evts if l not in TACHES + ("T0",)}),
            "taches_s": [d for _, d, l in evts if l in TACHES], "repos_s": [d for _, d, l in evts if l == "T0"],
            "chevauchement_s": max([0.0] + [a[0] + a[1] - b[0] for a, b in paires]),
            "trou_s": max([0.0] + [b[0] - a[0] - a[1] for a, b in paires]),
            "plat_s": plat_max(r["x"], sf, [(o, o + d) for o, d, _ in evts])}


def raisons_exclusion(infos):
    """Pourquoi écarter ce sujet, d'après les seules propriétés des fichiers."""
    raisons = []
    for run, i in sorted(infos.items()):
        ici = []
        if i["sf"] != SF:
            ici.append(f"{i['sf']:g} Hz au lieu de {SF:g}")
        if i["manquants"]:
            ici.append(f"{len(i['manquants'])} canaux manquants")
        if i["inconnues"]:
            ici.append(f"annotations inconnues {i['inconnues']}")
        if i["plat_s"] >= PLAT_MAX_S:
            ici.append(f"signal plat {i['plat_s']:.1f} s")
        if run == RUN_REPOS:
            if i["duree_s"] < RUN_REPOS_MIN_S:
                ici.append(f"repos à part de {i['duree_s']:.0f} s seulement")
        else:
            # la dernière annotation peut être coupée par la fin du fichier : sa durée n'est pas jugée
            durees = [d for _, d, l in i["evts"][:-1]]
            if not N_TACHES[0] <= len(i["taches_s"]) <= N_TACHES[1]:
                ici.append(f"{len(i['taches_s'])} imageries")
            hors = [d for d in durees if not DUREE_PERIODE_S[0] <= d <= DUREE_PERIODE_S[1]]
            if hors:
                ici.append(f"{len(hors)} périodes hors {DUREE_PERIODE_S[0]:g}-{DUREE_PERIODE_S[1]:g} s ({min(hors):.1f} à {max(hors):.1f})")
            if i["chevauchement_s"] > CHEVAUCHEMENT_MAX_S:
                ici.append(f"annotations qui se chevauchent de {i['chevauchement_s']:.1f} s")
        raisons += [f"run {run} : {m}" for m in ici]
    return raisons


# ================================================================ 3. les fenêtres propres
def grille_runs(longueurs, sfs, cfg=bu.REGLAGES):
    """Runs mis bout à bout : (numéro de run, instant de décision dans le run, instant cumulé, référence disponible ?).

    Même règle que bu.flux_decisions : une référence existe si au moins `min_flux` fenêtres du flux (une toutes les 2 s) sont
    terminées avant le bloc de 10 s courant, dans les `memoire_s` dernières secondes. L'autotest compare aux deux.
    """
    debut, num, rel, cumul, fins = 0.0, [], [], [], []
    for r, (n_ech, sf) in enumerate(zip(longueurs, sfs)):
        n, pas, pas_f = (int(round(s * sf)) for s in (cfg.duree_s, cfg.pas_s, cfg.pas_flux_s))
        u = np.arange(n, n_ech + 1, pas) / sf
        fins.append(debut + (np.arange(0, n_ech - n + 1, pas_f) + n) / sf)
        num.append(np.full(len(u), r))
        rel.append(u)
        cumul.append(debut + u)
        debut += n_ech / sf
    num, rel, cumul, fins = (np.concatenate(a) for a in (num, rel, cumul, fins))
    t = np.floor((cumul - cfg.duree_s + 1e-6) / cfg.maj_ref_s) * cfg.maj_ref_s
    connues = np.searchsorted(fins, t + 1e-6, side="right") - np.searchsorted(fins, t - cfg.memoire_s, side="right")
    return num, rel, cumul, connues >= cfg.min_flux


def masques(u, evts, duree_run, marge_action, marge_repos, largeur=bu.REGLAGES.duree_s):
    """Décisions dont la fenêtre [u - 2 s ; u] tient EN ENTIER dans une imagerie (action) ou un repos (rien), marge ôtée.
    Retourne aussi le numéro de la période de chaque décision."""
    action, rien, periode = np.zeros(len(u), bool), np.zeros(len(u), bool), np.full(len(u), -1)
    for i, (debut, duree, nom) in enumerate(evts):
        fin = min(debut + duree, duree_run, evts[i + 1][0] if i + 1 < len(evts) else duree_run)
        marge = marge_action if nom in TACHES else marge_repos
        ici = (u - largeur >= debut + marge - 1e-6) & (u <= fin + 1e-6)
        if nom in TACHES:
            action |= ici
        elif nom == "T0":
            rien |= ici
        else:
            continue
        periode[ici] = i
    return action, rien, periode


def sans_recouvrement(u, masque, duree=bu.REGLAGES.duree_s):
    """Une fenêtre gardée, puis la suivante au moins `duree` plus tard (même règle que compter_banc_16)."""
    garde, dernier = [], -np.inf
    for i in np.flatnonzero(masque):
        if u[i] >= dernier + duree - 1e-6:
            garde.append(i)
            dernier = u[i]
    return np.array(garde, int)


def compter(infos):
    """Fenêtres propres d'un sujet : à apprendre (sans recouvrement), à noter (toutes les 0,5 s), pour chaque marge."""
    num, rel, _, valide = grille_runs([infos[r]["n_ech"] for r in RUNS_FLUX], [infos[r]["sf"] for r in RUNS_FLUX])
    res = {}
    for classe, marges in (("action", MARGES_ACTION), ("rien", MARGES_REPOS)):
        for m in marges:
            appris, notes, essais = 0, 0, 0
            for k, run in enumerate(RUNS_FLUX):
                u, v = rel[num == k], valide[num == k]
                action, rien, periode = masques(u, infos[run]["evts"], infos[run]["duree_s"], m, m)
                masque = (action if classe == "action" else rien) & v
                if run in RUNS_APPRIS:
                    appris += len(sans_recouvrement(u, masque))
                else:
                    notes += int(masque.sum())
                    essais += len(np.unique(periode[masque]))
            res.update({f"appris_{classe}_m{m:g}": appris, f"notes_{classe}_m{m:g}": notes, f"periodes_notees_{classe}_m{m:g}": essais})
    repos = infos[RUN_REPOS]
    valide_repos = grille_runs([repos["n_ech"]], [repos["sf"]])[3]
    res["repos_a_part_utilisable_s"] = float(valide_repos.sum() * bu.REGLAGES.pas_s)
    return res


# ================================================================ 4. l'inventaire
def inventaire(sujets, dossier, sortie):
    lignes_runs, lignes_sujets = [], []
    for s in sujets:
        infos, illisibles = {}, []
        for run in RUNS:
            try:                                                         # réseau coupé ou fichier abîmé : on note et on continue
                infos[run] = analyser_run(lire_edf(fichiers(s, [run], dossier)[0]))
            except Exception as e:                                       # noqa: BLE001
                illisibles.append(f"run {run} : {type(e).__name__} ({str(e)[:80]})")
                continue
            i = infos[run]
            lignes_runs.append({"sujet": s, "run": run, "sf": i["sf"], "duree_s": round(i["duree_s"], 3),
                                "n_canaux_manquants": len(i["manquants"]), "n_canaux_en_trop": len(i["en_trop"]),
                                "n_imageries": len(i["taches_s"]), "n_repos": len(i["repos_s"]),
                                "tache_min_s": min(i["taches_s"], default=np.nan), "tache_med_s": np.median(i["taches_s"] or [np.nan]),
                                "tache_max_s": max(i["taches_s"], default=np.nan), "repos_min_s": min(i["repos_s"], default=np.nan),
                                "repos_med_s": np.median(i["repos_s"] or [np.nan]), "repos_max_s": max(i["repos_s"], default=np.nan),
                                "chevauchement_s": i["chevauchement_s"], "trou_s": i["trou_s"], "plat_s": i["plat_s"]})
        raisons = illisibles if illisibles else raisons_exclusion(infos)
        statut = "NON LU" if illisibles else "écarté" if raisons else "retenu"
        ligne = {"sujet": s, "statut": statut, "raisons": " ; ".join(raisons)}
        if len(infos) == len(RUNS):
            ligne.update(compter(infos))
        lignes_sujets.append(ligne)
        print(f"  S{s:03d} {statut}" + (f" : {ligne['raisons'][:150]}" if raisons else ""), flush=True)
    sortie.mkdir(parents=True, exist_ok=True)
    df_s, df_r = pd.DataFrame(lignes_sujets), pd.DataFrame(lignes_runs)
    df_s.to_csv(sortie / "inventaire_sujets.csv", index=False)
    df_r.to_csv(sortie / "inventaire_runs.csv", index=False)
    return df_s, df_r


def trois(x):
    x = np.asarray(x, float)
    return f"{np.nanmin(x):g} / {np.nanmedian(x):g} / {np.nanmax(x):g}" if len(x) else "-"


def resumer(df_s, df_r):
    manque, retenues = controle_montage()
    print("\n=== 1. Électrodes (4 voisines exactes du Laplacien) ===")
    for jeu in ("PhysioNet", "Lee2019"):
        ko = {e: m[jeu] for e, m in manque.items() if m[jeu]}
        print(f"  {jeu:9s} : {len(ELECTRODES_20) - len(ko)}/{len(ELECTRODES_20)} complètes"
              + ("" if not ko else " ; absentes : " + ", ".join(f"{e} (sans {'+'.join(v)})" for e, v in ko.items())))
    print(f"  Utilisables sur les deux jeux ({len(retenues)}) : {' '.join(retenues)}")
    if df_r.empty:
        print("\nAucun fichier lu.")
        return
    img, rep = df_r[df_r.run != RUN_REPOS], df_r[df_r.run == RUN_REPOS]
    print("\n=== 2. Fichiers (min / médiane / max) ===")
    print(f"  fréquences (runs) : {df_r.sf.value_counts().to_dict()}")
    print(f"  durée d'un run d'imagerie (s) : {trois(img.duree_s)}")
    print(f"  durée du run 1, repos yeux ouverts (s) : {trois(rep.duree_s)}")
    print(f"  imageries par run : {trois(img.n_imageries)} ; repos par run : {trois(img.n_repos)}")
    print(f"  durée d'une imagerie (s) : {trois(np.r_[img.tache_min_s, img.tache_med_s, img.tache_max_s])}")
    print(f"  durée d'un repos (s)     : {trois(np.r_[img.repos_min_s, img.repos_med_s, img.repos_max_s])}")
    print(f"  plus grand chevauchement : {img.chevauchement_s.max():.2f} s ; plus grand trou : {img.trou_s.max():.2f} s ; "
          f"plus long palier plat : {df_r.plat_s.max():.2f} s")
    print("\n=== 3. Sujets ===")
    for statut in ("retenu", "écarté", "NON LU"):
        liste = df_s[df_s.statut == statut].sujet.tolist()
        print(f"  {statut:7s} : {len(liste)}" + (f" -> {liste}" if statut != "retenu" and liste else ""))
    if (df_s.statut == "NON LU").any():
        print("  RELANCER avant de figer quoi que ce soit : un sujet non lu n'est pas un sujet écarté.")
    ok = df_s[df_s.statut == "retenu"]
    if ok.empty:
        return
    print("\n=== 4. Fenêtres propres par sujet retenu (min / médiane / max) ===")
    print("  classe  marge(s)  à apprendre (runs 4-10)   à noter (runs 12, 14)")
    for classe, marges in (("action", MARGES_ACTION), ("rien", MARGES_REPOS)):
        for m in marges:
            prop = "  <- proposée" if m == (MARGE_ACTION if classe == "action" else MARGE_REPOS) else ""
            print(f"  {classe:6s}  {m:<8g}  {trois(ok[f'appris_{classe}_m{m:g}']):24s}  {trois(ok[f'notes_{classe}_m{m:g}'])}{prop}")
    print(f"\n  repos à part utilisable après amorçage (s) : {trois(ok.repos_a_part_utilisable_s)}")


# ================================================================ 5. le chronométrage
def traits_n(r, electrodes, cfg):
    """Laplacien puis filtres causaux mu et bêta d'un run (les deux filtres repartent de zéro à chaque fichier)."""
    i = {n: k for k, n in enumerate(r["noms"])}
    lap = np.stack([r["x"][i[e]] - r["x"][[i[v] for v in voisins(e)]].mean(axis=0) for e in electrodes])
    return [bu.filtrer(lap, r["sf"], True, replace(cfg, bande=b)) for b in BANDES_N]


def log_puissance(bandes, sf, fins_s, cfg):
    """Logarithme de la puissance de chaque électrode dans chaque bande, pour les fenêtres de 2 s qui finissent à `fins_s`."""
    n = int(round(cfg.duree_s * sf))
    fins = np.round(np.asarray(fins_s) * sf).astype(int)
    return np.concatenate([np.log(np.var(bu.reechantillonner(np.stack([s[:, f - n:f] for f in fins]), sf, cfg), axis=-1))
                           for s in bandes], axis=1)


def chaine_n(runs, electrodes, cfg=bu.REGLAGES):
    """Traits N de toutes les décisions d'une suite de runs, moins leur moyenne sur le flux passé (même règle que R)."""
    debut, dec, flux, u_c, f_c = 0.0, [], [], [], []
    for r in runs:
        sf, n_ech = r["sf"], r["x"].shape[1]
        n, pas, pas_f = (int(round(s * sf)) for s in (cfg.duree_s, cfg.pas_s, cfg.pas_flux_s))
        u, f = np.arange(n, n_ech + 1, pas) / sf, (np.arange(0, n_ech - n + 1, pas_f) + n) / sf
        bandes = traits_n(r, electrodes, cfg)
        dec.append(log_puissance(bandes, sf, u, cfg))
        flux.append(log_puissance(bandes, sf, f, cfg))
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
    return {"x": sortie[valide], "u": u_c[valide]}


def session_r(runs, cfg=bu.REGLAGES):
    """Le format de session que lisent bu.cov_flux et bu.flux_decisions."""
    debut, liste = 0.0, []
    for r in runs:
        liste.append({"sf": r["sf"], "debut_s": debut, "causal": bu.filtrer(r["x"], r["sf"], True, cfg)})
        debut += r["x"].shape[1] / r["sf"]
    return {"runs": liste}


def chronometrer(sujet, dossier, cfg=bu.REGLAGES):
    """Toute la chaîne d'un sujet, chronométrée. Aucune prédiction, étiquettes factices."""
    t = {}
    horloge = time.perf_counter
    t0 = horloge()
    chemins = fichiers(sujet, RUNS, dossier)
    t["telechargement"] = horloge() - t0
    t0 = horloge()
    runs = {run: lire_edf(c) for run, c in zip(RUNS, chemins)}
    t["lecture"] = horloge() - t0
    flux_runs = [runs[r] for r in RUNS_FLUX]
    _, retenues = controle_montage()

    t0 = horloge()
    ses, ses_repos = session_r(flux_runs), session_r([runs[RUN_REPOS]])
    t["filtre R"] = horloge() - t0
    t0 = horloge()
    for s in (ses_repos, ses):
        covs_f, fins_f = bu.cov_flux(s, cfg)
        dec = bu.flux_decisions(s, covs_f, fins_f, cfg)
    t["covariances et références R"] = horloge() - t0

    t0 = horloge()
    chaine_n([runs[RUN_REPOS]], retenues)
    n = chaine_n(flux_runs, retenues)
    t["traits N"] = horloge() - t0

    # fenêtres d'apprentissage, puis ajustement sur des étiquettes factices (pour le temps seulement)
    idx, debut = [], 0.0
    for k, run in enumerate(RUNS_APPRIS):
        duree = runs[run]["x"].shape[1] / runs[run]["sf"]
        ici = np.flatnonzero(dec["run"] == k)
        u = dec["u"][ici] - debut
        action, rien, _ = masques(u, runs[run]["evts"], duree, MARGE_ACTION, MARGE_REPOS)
        idx += [ici[sans_recouvrement(u, action)], ici[sans_recouvrement(u, rien)]]
        debut += duree
    idx = np.concatenate(idx)
    factices = np.arange(len(idx)) % 2
    t0 = horloge()
    bu.detecteur(dec["cov"][idx], factices)
    LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(n["x"][idx], factices)
    t["ajustements"] = horloge() - t0
    octets = sum(Path(c).stat().st_size for c in chemins)
    return t, {"octets": octets, "n_exemples": len(idx), "decisions_R": len(dec["u"]), "decisions_N": len(n["u"]),
               "canaux": int(dec["cov"].shape[1]), "traits_N": int(n["x"].shape[1])}


def chrono(sujets, dossier):
    totaux, octets = [], []
    for s in sujets:
        t, infos = chronometrer(s, dossier)
        calcul = sum(v for k, v in t.items() if k != "telechargement")
        totaux.append(calcul)
        octets.append(infos["octets"])
        print(f"\nSujet {s} : {infos['canaux']} canaux (R), {infos['traits_N']} nombres (N), {infos['n_exemples']} fenêtres d'apprentissage, "
              f"{infos['decisions_R']} décisions")
        for k, v in t.items():
            print(f"  {k:30s} {v:8.1f} s")
        print(f"  {'calcul (sans téléchargement)':30s} {calcul:8.1f} s")
        if infos["decisions_R"] != infos["decisions_N"]:
            print("  ATTENTION : R et N n'ont pas le même nombre de décisions.")
    total = float(np.mean(totaux)) * N_SUJETS_ESTIMES
    print(f"\nEstimation pour {N_SUJETS_ESTIMES} sujets : {total / 3600:.1f} h de calcul ({total / 60:.0f} min), "
          f"{np.mean(octets) * len(SUJETS) / 1e9:.1f} Go à télécharger pour les {len(SUJETS)} sujets.")
    if total > 30 * 60:
        print("Plus de 30 min : le banc écrira un fichier par sujet et reprendra là où il s'est arrêté.")
    return total


# ================================================================ 6. l'autotest
class Test:
    def __init__(self):
        self.total, self.echecs = 0, 0

    def verifier(self, nom, ok, detail=""):
        self.total += 1
        self.echecs += 0 if ok else 1
        print(f"  [{'OK' if ok else 'ÉCHEC'}] {nom}" + (f" : {detail}" if detail else ""))


def ecrire_edf(chemin, noms, x_uv, sf, evts):
    """EDF+ minimal pour l'autotest : enregistrements de 1 s, résolution 0,1 µV, annotations."""
    def champ(v, n):
        return str(v)[:n].ljust(n).encode("ascii")

    spr, spr_a, n_rec = int(sf), 64, x_uv.shape[1] // int(sf)
    labels = list(noms) + ["EDF Annotations"]
    ns = len(labels)
    entete = b"".join([champ("0", 8), champ("X X X X", 80), champ("Startdate X X X X", 80), champ("01.01.09", 8),
                       champ("00.00.00", 8), champ(256 * (ns + 1), 8), champ("EDF+C", 44), champ(n_rec, 8), champ(1, 8), champ(ns, 4)])
    colonnes = [(labels, 16), ([""] * ns, 80), (["uV"] * (ns - 1) + [""], 8), ([-3276.8] * (ns - 1) + [-1], 8),
                ([3276.7] * (ns - 1) + [1], 8), ([-32768] * ns, 8), ([32767] * ns, 8), ([""] * ns, 80),
                ([spr] * (ns - 1) + [spr_a], 8), ([""] * ns, 32)]
    entete += b"".join(champ(v, n) for valeurs, n in colonnes for v in valeurs)
    num = np.clip(np.round(x_uv * 10), -32768, 32767).astype("<i2")
    blocs = [entete]
    for r in range(n_rec):
        blocs.append(num[:, r * spr:(r + 1) * spr].tobytes())
        tal = f"+{r}\x14\x14\x00" + "".join(f"+{o}\x15{d}\x14{n}\x14\x00" for o, d, n in evts if r <= o < r + 1)
        blocs.append(tal.encode("ascii").ljust(2 * spr_a, b"\x00"))
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    Path(chemin).write_bytes(b"".join(blocs))


def faux_sujet(dossier, s, n_essais=15, periode=4.0, longueur=125, sf_run=None, chevauche=None, plat=None, essais_run=None,
               abime=None, duree_repos_a_part=61):
    """Un sujet inventé au format PhysioNet : repos `periode` s puis imagerie `periode` s, `n_essais` fois par run."""
    rng = np.random.default_rng(s)
    noms = [(c[0] + c[1:].lower()).ljust(4, ".") for c in CANAUX_64]        # « FC5 » s'écrit « Fc5. » dans PhysioNet
    racine = Path(dossier) / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0" / f"S{s:03d}"
    for run in RUNS:
        sf = (sf_run or {}).get(run, 160)
        n = (essais_run or {}).get(run, n_essais)
        if run == RUN_REPOS:
            duree, evts = duree_repos_a_part, [(0, duree_repos_a_part, "T0")]
        else:
            duree, evts = longueur, []
            for k in range(n):
                evts += [(2 * periode * k, periode, "T0"), (2 * periode * k + periode, periode, TACHES[k % 2])]
        x = rng.normal(0.0, 20.0, (len(noms), duree * sf))
        if chevauche == run:
            evts[4] = (evts[4][0], periode + 1.5, evts[4][2])
        if plat == run:
            x[CANAUX_64.index("C3"), 4 * sf:7 * sf] = 0.0                  # 3 s plates pendant la première imagerie
        f = racine / f"S{s:03d}R{run:02d}.edf"
        ecrire_edf(f, noms, x, sf, evts)
        if abime == run:
            f.write_bytes(f.read_bytes()[:300])


def test_montage(T):
    print("\n--- 1. électrodes ---")
    manque, retenues = controle_montage()
    T.verifier("64 noms PhysioNet et 62 noms Lee2019, sans doublon", len(set(CANAUX_64)) == len(CANAUX_64) == 64
               and len(set(CANAUX_LEE)) == len(CANAUX_LEE) == 62)
    T.verifier("PhysioNet : les 20 électrodes ont leurs 4 voisines", not any(m["PhysioNet"] for m in manque.values()))
    attendu = {"FC5": ["F5", "FT7"], "FC1": ["F1", "FCz"], "FC2": ["F2", "FCz"], "FC6": ["F6", "FT8"], "Cz": ["FCz"],
               "CP5": ["P5"], "CP6": ["P6"]}
    obtenu = {e: sorted(m["Lee2019"]) for e, m in manque.items() if m["Lee2019"]}
    T.verifier("Lee2019 : exactement 7 électrodes sans voisinage complet", obtenu == {k: sorted(v) for k, v in attendu.items()})
    T.verifier("13 électrodes communes, symétriques gauche/droite",
               retenues == "FC3 FC4 C5 C3 C1 C2 C4 C6 CP3 CP1 CPz CP2 CP4".split(), " ".join(retenues))
    T.verifier("voisines de C3", voisins("C3") == ("FC3", "CP3", "C5", "C1"))


def test_inventaire(T, tmp):
    print("\n--- 2. fichiers EDF inventés : lecture, exclusions, comptage (valeurs calculées à la main) ---")
    court = dict(n_essais=12, longueur=100)
    faux_sujet(tmp, 1)
    faux_sujet(tmp, 2, sf_run={8: 128}, **court)
    faux_sujet(tmp, 3, chevauche=10, **court)
    faux_sujet(tmp, 4, plat=6, **court)
    faux_sujet(tmp, 5, essais_run={12: 8}, **court)
    faux_sujet(tmp, 6, abime=8, **court)
    faux_sujet(tmp, 7, periode=7.0, n_essais=12, longueur=170)
    with contextlib.redirect_stdout(io.StringIO()):
        df_s, df_r = inventaire(range(1, 8), tmp, tmp / "sortie")
    d = df_s.set_index("sujet")
    T.verifier("sujet propre retenu", d.loc[1, "statut"] == "retenu", d.loc[1, "raisons"])
    T.verifier("run à 128 Hz écarté, et pour cette seule raison", d.loc[2, "statut"] == "écarté" and d.loc[2, "raisons"] == "run 8 : 128 Hz au lieu de 160",
               d.loc[2, "raisons"])
    T.verifier("annotations qui se chevauchent écartées", d.loc[3, "statut"] == "écarté" and "run 10 : annotations qui se chevauchent de 1.5 s" in d.loc[3, "raisons"],
               d.loc[3, "raisons"])
    T.verifier("électrode plate 3 s écartée", d.loc[4, "raisons"] == "run 6 : signal plat 3.0 s", d.loc[4, "raisons"])
    T.verifier("run avec 8 imageries écarté", d.loc[5, "raisons"] == "run 12 : 8 imageries", d.loc[5, "raisons"])
    T.verifier("fichier abîmé = NON LU, pas « écarté »", d.loc[6, "statut"] == "NON LU" and d.loc[6, "raisons"].startswith("run 8 :"),
               d.loc[6, "raisons"][:70])
    T.verifier("périodes de 7 s écartées", d.loc[7, "statut"] == "écarté" and "périodes hors 3-6 s" in d.loc[7, "raisons"])
    r1 = df_r[(df_r.sujet == 1) & (df_r.run == 4)].iloc[0]
    T.verifier("run lu : 160 Hz, 125 s, 15 imageries de 4 s, 64 noms reconnus",
               (r1.sf, r1.duree_s, r1.n_imageries, r1.tache_med_s, r1.n_canaux_manquants, r1.n_canaux_en_trop) == (160, 125, 15, 4, 0, 0))
    # 4 runs x 15 périodes ; l'amorçage (aucune décision avant u = 22 s dans le run 4) ôte 2 imageries et 3 repos
    attendu = {"appris_action_m0": 116, "appris_action_m0.5": 58, "appris_rien_m0": 114, "appris_rien_m0.5": 57,
               "appris_rien_m1": 57, "appris_rien_m2": 57,
               "notes_action_m0": 150, "notes_action_m0.5": 120, "notes_rien_m0": 150, "notes_rien_m0.5": 120,
               "notes_rien_m1": 90, "notes_rien_m2": 30,
               "periodes_notees_action_m0.5": 30, "periodes_notees_rien_m1": 30, "repos_a_part_utilisable_s": 39.5}
    faux = {k: (d.loc[1, k], v) for k, v in attendu.items() if d.loc[1, k] != v}
    T.verifier("comptage du sujet propre = calcul à la main (15 valeurs)", not faux, str(faux) if faux else "")
    with contextlib.redirect_stdout(io.StringIO()) as sortie:
        resumer(df_s, df_r)
    T.verifier("le résumé annonce 1 retenu, 5 écartés, 1 non lu",
               all(m in sortie.getvalue() for m in ("retenu  : 1", "écarté  : 5", "NON LU  : 1", "RELANCER")))


def test_flux(T):
    print("\n--- 3. mêmes décisions que les fonctions du banc (bu.flux_decisions) et que la chaîne N ---")
    rng = np.random.default_rng(1)
    _, retenues = controle_montage()
    brut = [{"sf": 160.0, "noms": CANAUX_64, "x": 1e-5 * rng.normal(size=(64, n))} for n in (20003, 19880)]
    petit = [{"sf": r["sf"], "x": r["x"][:8]} for r in brut]                 # 8 canaux : la règle n'en dépend pas, et c'est rapide
    ses = session_r(petit)
    covs_f, fins_f = bu.cov_flux(ses)
    f = bu.flux_decisions(ses, covs_f, fins_f)
    num, rel, cumul, valide = grille_runs([20003, 19880], [160.0, 160.0])
    T.verifier("instants valides identiques à ceux de bu.flux_decisions",
               len(f["u"]) == valide.sum() and np.allclose(f["u"], cumul[valide]) and np.array_equal(f["run"], num[valide]),
               f"{len(f['u'])} décisions")
    T.verifier("première décision à u = 22 s", abs(f["u"][0] - 22.0) < 1e-9, f"{f['u'][0]:g}")
    n = chaine_n(brut, retenues)
    T.verifier("la chaîne N décide aux mêmes instants que R", np.array_equal(n["u"], f["u"]), f"{n['x'].shape[1]} nombres")
    commun = 1e-4 * rng.normal(size=20003 + 19880)
    avec = [dict(r, x=r["x"] + commun[d:d + r["x"].shape[1]]) for r, d in zip(brut, (0, 20003))]
    T.verifier("Laplacien : un signal commun à toutes les électrodes ne change rien", np.allclose(chaine_n(avec, retenues)["x"], n["x"], atol=1e-8))
    seul = [dict(r, x=r["x"].copy()) for r in brut]
    seul[1]["x"][CANAUX_64.index("C3")] *= 3.0
    ecart = np.abs(chaine_n(seul, retenues)["x"] - n["x"]).max(axis=0)
    T.verifier("contrôle négatif : changer C3 seule change les traits de C3", ecart[retenues.index("C3")] > 0.5)
    futur = [brut[0], dict(brut[1], x=brut[1]["x"].copy())]
    futur[1]["x"][:, 10000:] *= 5.0
    coupe = 20003 / 160 + 10000 / 160
    g = chaine_n(futur, retenues)
    T.verifier("causalité : modifier le futur ne change pas le passé",
               np.allclose(g["x"][g["u"] <= coupe], n["x"][n["u"] <= coupe], atol=1e-10) and not np.allclose(g["x"], n["x"]))
    double = [dict(r, x=2.0 * r["x"]) for r in brut]
    T.verifier("moyenne du flux retirée : doubler tout le signal ne change rien", np.allclose(chaine_n(double, retenues)["x"], n["x"], atol=1e-8))
    avant = [dict(brut[0], x=2.0 * brut[0]["x"]), brut[1]]
    fin = 20003 / 160 + 100.0                                                 # loin après le run 1
    courte = replace(bu.REGLAGES, memoire_s=40.0)
    a, b = chaine_n(avant, retenues, courte), chaine_n(brut, retenues, courte)
    longue = chaine_n(avant, retenues)
    T.verifier("mémoire : au-delà de sa durée, le passé est oublié (40 s) ; en dessous il compte (8 min)",
               np.allclose(a["x"][a["u"] >= fin], b["x"][b["u"] >= fin], atol=1e-8)
               and not np.allclose(longue["x"][longue["u"] >= fin], n["x"][n["u"] >= fin], atol=1e-3))
    t = np.arange(20003) / 160
    sinus = dict(brut[0], x=brut[0]["x"].copy())
    sinus["x"][CANAUX_64.index("C3")] += 2e-4 * np.sin(2 * np.pi * 10 * t)
    b = traits_n(sinus, ["C3"], bu.REGLAGES)
    T.verifier("un 10 Hz sur C3 sort dans la bande mu, pas dans la bande bêta", b[0].var() > 20 * b[1].var(),
               f"rapport {b[0].var() / b[1].var():.0f}")


def test_chrono(T, tmp):
    print("\n--- 4. chronométrage de bout en bout (sujet inventé court) ---")
    faux_sujet(tmp, 8, n_essais=6, longueur=50, duree_repos_a_part=40)
    t, infos = chronometrer(8, tmp)
    T.verifier("toutes les étapes mesurées", len(t) == 6 and all(v >= 0 for v in t.values()), f"{sum(t.values()):.1f} s")
    T.verifier("R : 64 canaux ; N : 26 nombres ; autant de décisions pour les deux",
               (infos["canaux"], infos["traits_N"]) == (64, 26) and infos["decisions_R"] == infos["decisions_N"] > 0,
               f"{infos['decisions_R']} décisions")
    compte = compter({r: analyser_run(lire_edf(c)) for r, c in zip(RUNS, fichiers(8, RUNS, tmp))})
    voulu = compte[f"appris_action_m{MARGE_ACTION:g}"] + compte[f"appris_rien_m{MARGE_REPOS:g}"]
    T.verifier("l'inventaire compte les mêmes fenêtres d'apprentissage que la chaîne réelle", infos["n_exemples"] == voulu,
               f"{infos['n_exemples']} = {voulu}")


def autotest():
    T = Test()
    t0 = time.time()
    test_montage(T)
    with tempfile.TemporaryDirectory() as tmp:
        test_inventaire(T, Path(tmp))
        test_flux(T)
        test_chrono(T, Path(tmp))
    print(f"\n{T.total - T.echecs}/{T.total} contrôles OK en {(time.time() - t0) / 60:.1f} min")
    print("AUTOTEST OK" if not T.echecs else "AUTOTEST EN ÉCHEC : ne pas lancer le reste, envoyer cette sortie")
    return 1 if T.echecs else 0


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mne.set_log_level("ERROR")
    ap = argparse.ArgumentParser(description="Inventaire du banc 17 (aucun décodage)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--autotest", action="store_true")
    mode.add_argument("--chrono", action="store_true")
    mode.add_argument("--inventaire", action="store_true")
    ap.add_argument("--sujets", type=int, nargs="+", help="sujets (défaut : 1 2 pour --chrono, les 109 pour --inventaire)")
    a = ap.parse_args()
    if a.autotest:
        sys.exit(autotest())
    DONNEES.mkdir(parents=True, exist_ok=True)
    (DONNEES / ".gitignore").write_text("*\n", encoding="utf-8")             # les données ne peuvent pas partir dans Git
    libre = shutil.disk_usage(DONNEES).free / 1e9
    print(f"Données dans {DONNEES} (espace libre : {libre:.0f} Go). Aucun décodage.")
    if a.chrono:
        chrono(a.sujets or (1, 2), DONNEES)
    else:
        df_s, df_r = inventaire(a.sujets or SUJETS, DONNEES, SORTIE)
        resumer(df_s, df_r)
        print(f"\nÀ m'envoyer : ce texte et les deux fichiers de {SORTIE}.")


if __name__ == "__main__":
    main()
