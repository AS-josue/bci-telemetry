"""
banc_essai_7.py  --  ETAPE 7 : vers l'ASYNCHRONE (le casque ne sait plus QUAND tu commences).

Objectif : vérifier que les ingrédients d'un décodeur en temps réel existent (filtre temps réel,
recentrage sur le signal continu, détection repos / action) AVANT de les assembler (étape 8).

Partie 1  gauche/droite, fenêtre 0,5 à 2,5 s après l'indice. UNE seule chose change à chaque ligne :
  A0  contrôle : la méthode gelée avec le chargeur officiel (doit redonner les chiffres du test 6, ligne R)
  A1  même chose, mais signal découpé par nous dans l'enregistrement continu (contrôle du découpage)
  A2  + filtre CAUSAL (n'utilise que le passé : le seul possible en temps réel)
  A3  + recentrage calculé sur TOUT le signal des 8 dernières minutes (sans savoir où sont les essais)
Partie 2  réglages de A3, fenêtre de 2 s qui se termine à différents instants autour de l'indice.
Partie 3  détecteur "repos" (2 s AVANT l'indice) contre "action" (0,5 à 2,5 s APRÈS), appris la veille.

Protocole inchangé : Jour A -> Jour B et inverse, 134 essais de test, aucun label de la session testée.

Utilisation (depuis la racine du projet) :
    python -m experiments.banc_essai_7 --sujets 1        # essai rapide
    python -m experiments.banc_essai_7                   # les 9 sujets
Résultats : results/banc_07/
"""
import argparse
import re
import time
import traceback
import warnings
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001
from pyriemann.tangentspace import TangentSpace
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from src.data_loader import load_and_prepare_data
from src.riemann_utils import (
    apply_euclidean_alignment,
    compute_reference_matrix,
    estimate_covariances,
)

warnings.filterwarnings("ignore")

SESSIONS = ("0train", "1test")
BANDE = (8.0, 32.0)
FS = 128
DUREE_S = 2.0            # longueur d'une fenêtre
T_REF = 2.5              # fenêtre standard : elle se termine 2,5 s après l'indice (= 0,5 à 2,5 s)
INSTANTS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)  # fins de fenêtre, en s après l'indice
N_CALIB = 10
FENETRE_ESSAIS = 30
MEMOIRE_S = 480.0        # recentrage sur le flux : 8 min (environ la durée couverte par 30 essais ici)
PAS_FLUX_S = 2.0
GAUCHE_DROITE = ("left_hand", "right_hand")
PIEDS_LANGUE = ("feet", "tongue")
TOUS = list(range(1, 10))
# Précision par sujet du test 6, ligne R (moyenne des 2 sens)
REF_A0 = {1: 87.7, 2: 66.4, 3: 97.0, 4: 71.6, 5: 67.2, 6: 73.1, 7: 78.0, 8: 95.5, 9: 89.9}
DOSSIER = Path(__file__).resolve().parents[1] / "results" / "banc_07"


# ---------------------------------------------------------------- signal continu
def filtrer(x, sf, causal):
    """Même filtre que MOABB (Butterworth d'ordre 4). causal=True : n'utilise que le passé."""
    return mne.filter.filter_data(
        x.copy(), sf, *BANDE, method="iir", phase="forward" if causal else "zero", verbose=False
    )


def reechantillonner(segments, sf):
    """Passe à 128 Hz, fenêtre par fenêtre : rien en dehors de la fenêtre n'est utilisé."""
    r = Fraction(FS, int(round(sf)))
    return resample_poly(segments, r.numerator, r.denominator, axis=-1, padtype="line")


def reperes(raw, dataset):
    """Position des indices (en échantillons depuis le début du run) et nom des classes."""
    if len(mne.pick_types(raw.info, meg=False, stim=True)):
        ev = mne.find_events(raw, shortest_event=0, verbose=False)
        noms = {code: nom for nom, code in dataset.event_id.items()}
        ev = ev[np.isin(ev[:, 2], list(noms))]
        # le canal repère marque le DÉBUT de l'essai ; l'indice arrive dataset.interval[0] s plus tard
        decalage = int(round(dataset.interval[0] * raw.info["sfreq"]))
    else:
        ev, ids = mne.events_from_annotations(raw, event_id=dataset.event_id, verbose=False)
        noms = {code: nom for nom, code in ids.items()}
        decalage = 0  # les annotations MOABB sont déjà placées sur l'indice
    return ev[:, 0] - raw.first_samp + decalage, np.array([noms[c] for c in ev[:, 2]])


def charger_continu(sujet):
    """Pour chaque session : les runs filtrés (causal et non causal) et la liste des essais."""
    dataset = BNCI2014_001()
    brut = dataset.get_data(subjects=[sujet])[sujet]
    sessions = []
    for nom_session in SESSIONS:
        runs, essais, debut_s = [], [], 0.0
        noms_runs = sorted(brut[nom_session], key=lambda n: int(re.match(r"\d+", n).group()))
        for nom_run in noms_runs:
            raw = brut[nom_session][nom_run]
            sf = raw.info["sfreq"]
            indices, classes = reperes(raw, dataset)
            if not len(indices):
                continue
            x = raw.get_data(picks="eeg") * 1e6  # en microvolts
            if x.shape[0] != 22 or not np.isfinite(x).all():
                raise ValueError(f"Signal inattendu : {x.shape[0]} canaux ou valeurs manquantes")
            for i, classe in zip(indices, classes):
                essais.append((len(runs), int(i), debut_s + i / sf, classe))
            runs.append({"sf": sf, "debut_s": debut_s,
                         "causal": filtrer(x, sf, True), "non_causal": filtrer(x, sf, False)})
            debut_s += x.shape[1] / sf
        run, ech, t_s, classe = zip(*essais)
        sessions.append({"runs": runs, "run": np.array(run), "ech": np.array(ech),
                         "t_s": np.array(t_s), "classe": np.array(classe)})
    return sessions


def segments_essais(ses, idx, debut_rel_s, duree_s, filtre):
    """Morceaux de signal commençant debut_rel_s secondes après l'indice de chaque essai."""
    morceaux = []
    for i in idx:
        run = ses["runs"][ses["run"][i]]
        n = int(round(duree_s * run["sf"]))
        d = ses["ech"][i] + int(round(debut_rel_s * run["sf"]))
        if d < 0 or d + n > run[filtre].shape[1]:
            raise ValueError("Fenêtre en dehors du run")
        morceaux.append(run[filtre][:, d:d + n])
    return reechantillonner(np.stack(morceaux), ses["runs"][0]["sf"])


def cov_essais(ses, idx, t, filtre="causal"):
    """Covariances des fenêtres de 2 s qui SE TERMINENT t secondes après l'indice."""
    return estimate_covariances(segments_essais(ses, idx, t - DUREE_S, DUREE_S, filtre))


def cov_flux(ses):
    """Covariances de fenêtres de 2 s couvrant TOUT l'enregistrement, et leur instant de fin."""
    covs, fins = [], []
    for run in ses["runs"]:
        sf = run["sf"]
        n, pas = int(round(DUREE_S * sf)), int(round(PAS_FLUX_S * sf))
        debuts = np.arange(0, run["causal"].shape[1] - n + 1, pas)
        seg = np.stack([run["causal"][:, d:d + n] for d in debuts])
        covs.append(estimate_covariances(reechantillonner(seg, sf)))
        fins.append(run["debut_s"] + (debuts + n) / sf)
    return np.concatenate(covs), np.concatenate(fins)


# ---------------------------------------------------------------- recentrage et modèle
def recentrer(c):
    return apply_euclidean_alignment(c, compute_reference_matrix(c))


def recentrage_glissant(c, fenetre=FENETRE_ESSAIS):
    """Méthode gelée : référence = les 30 derniers ESSAIS."""
    sortie = []
    for t in range(N_CALIB, len(c)):
        ref = compute_reference_matrix(c[max(0, t - fenetre + 1):t + 1])
        sortie.append(apply_euclidean_alignment(c[t:t + 1], ref)[0])
    return np.array(sortie)


def references_flux(covs, fins, instants):
    """Une référence par instant : moyenne du flux des 8 dernières minutes, passé uniquement."""
    refs = []
    for t in instants:
        garde = (fins <= t + 1e-6) & (fins > t - MEMOIRE_S)
        refs.append(compute_reference_matrix(covs[garde]))
    return np.array(refs)


def recentrer_chacun(c, refs):
    return np.array([apply_euclidean_alignment(c[i:i + 1], refs[i])[0] for i in range(len(c))])


def modele(c, y):
    return make_pipeline(
        TangentSpace(metric="riemann"), LogisticRegression(C=1.0, max_iter=2000)
    ).fit(c, y)


# ---------------------------------------------------------------- évaluation d'un sujet
def preparer(ses, X_officiel, y_officiel):
    """Tout ce qu'il faut pour une session, après avoir vérifié le découpage."""
    gd = np.flatnonzero(np.isin(ses["classe"], GAUCHE_DROITE))
    if len(gd) != len(y_officiel) or not np.array_equal(ses["classe"][gd], np.asarray(y_officiel)):
        raise RuntimeError("Les essais retrouvés ne correspondent pas à ceux du chargeur officiel")
    nous = segments_essais(ses, gd, 0.0, 4.0, "non_causal")
    m = min(nous.shape[-1], X_officiel.shape[-1])
    corr = np.median([np.corrcoef(a[:, :m].ravel(), b[:, :m].ravel())[0, 1]
                      for a, b in zip(nous, X_officiel)])
    if corr < 0.95:
        raise RuntimeError(f"Découpage mal aligné (corrélation médiane {corr:.3f} < 0,95)")

    pl = np.flatnonzero(np.isin(ses["classe"], PIEDS_LANGUE))
    pl = pl[ses["t_s"][pl] > ses["t_s"][gd[N_CALIB]]]
    covs_f, fins_f = cov_flux(ses)
    i0 = int(round(0.5 * FS))
    return {
        "corr": corr,
        "y": ses["classe"][gd],
        "A0": estimate_covariances(X_officiel[:, :, i0:i0 + int(DUREE_S * FS)]),
        "A1": cov_essais(ses, gd, T_REF, "non_causal"),
        "A2": cov_essais(ses, gd, T_REF, "causal"),
        "t": {t: cov_essais(ses, gd, t) for t in INSTANTS},
        "pl": cov_essais(ses, pl, T_REF),
        "flux": covs_f,
        "ref_tout": compute_reference_matrix(covs_f),  # pour la session d'entraînement (hors ligne)
        "refs_gd": references_flux(covs_f, fins_f, ses["t_s"][gd[N_CALIB:]]),
        "refs_pl": references_flux(covs_f, fins_f, ses["t_s"][pl]),
    }


def chronometrer(ses, prep, m_gd, m_actif):
    """Temps de calcul (ms) d'une décision, puis d'une mise à jour de la référence."""
    run = ses["runs"][0]
    morceau = run["causal"][None, :, :int(DUREE_S * run["sf"])]
    ref = prep["refs_gd"][0]
    durees = []
    for _ in range(50):
        t0 = time.perf_counter()
        c = apply_euclidean_alignment(
            estimate_covariances(reechantillonner(morceau, run["sf"])), ref)
        m_actif.predict_proba(c)
        m_gd.predict_proba(c)
        durees.append(time.perf_counter() - t0)
    n_ref = int(MEMOIRE_S / PAS_FLUX_S)
    t0 = time.perf_counter()
    compute_reference_matrix(prep["flux"][:n_ref])
    return 1000 * np.median(durees), 1000 * (time.perf_counter() - t0)


def evaluer(sujet):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    sessions = charger_continu(sujet)
    prep = [preparer(sessions[0], X1, y1), preparer(sessions[1], X2, y2)]
    lignes = []

    for k, sens in ((1, "A->B"), (0, "B->A")):
        app, test = prep[1 - k], prep[k]
        y_app, y_test = app["y"], test["y"][N_CALIB:]

        def noter(mesure, valeur, t=T_REF, n=len(y_test)):
            lignes.append({"sujet": sujet, "sens": sens, "mesure": mesure, "t": t,
                           "valeur": float(valeur), "n": n})

        noter("alignement_corr", test["corr"])
        # A0, A1, A2 : recentrage sur les essais (méthode gelée)
        for nom in ("A0", "A1", "A2"):
            m = modele(recentrer(app[nom]), y_app)
            noter(nom, 100 * np.mean(m.predict(recentrage_glissant(test[nom])) == y_test))

        # A3 : recentrage sur le flux continu
        app_actif = apply_euclidean_alignment(app["t"][T_REF], app["ref_tout"])
        app_repos = apply_euclidean_alignment(app["t"][0.0], app["ref_tout"])
        m_gd = modele(app_actif, y_app)
        m_actif = modele(np.concatenate([app_repos, app_actif]), np.repeat([0, 1], len(y_app)))

        proba = {}
        for t in INSTANTS:
            c = recentrer_chacun(test["t"][t][N_CALIB:], test["refs_gd"])
            juste = 100 * np.mean(m_gd.predict(c) == y_test)
            proba[t] = m_actif.predict_proba(c)[:, 1]
            noter("gd", juste, t)
            noter("actif", 100 * np.mean(proba[t] > 0.5), t)
            if t == T_REF:
                noter("A3", juste)
        verite = np.repeat([0, 1], len(y_test))
        noter("auc", 100 * roc_auc_score(verite, np.concatenate([proba[0.0], proba[T_REF]])))
        c_pl = recentrer_chacun(test["pl"], test["refs_pl"])
        noter("actif_pieds_langue", 100 * np.mean(m_actif.predict_proba(c_pl)[:, 1] > 0.5),
              n=len(c_pl))

        if sens == "A->B":
            ms_decision, ms_ref = chronometrer(sessions[k], test, m_gd, m_actif)
            noter("ms_decision", ms_decision)
            noter("ms_reference", ms_ref)
    return lignes


# ---------------------------------------------------------------- tableaux et verdicts
def ic95(ecarts):
    """Fourchette plausible de la moyenne (tirage des sujets au sort, graine fixe)."""
    rng = np.random.default_rng(0)
    moyennes = ecarts[rng.integers(0, len(ecarts), (100_000, len(ecarts)))].mean(axis=1)
    return np.percentile(moyennes, [2.5, 97.5])


def par_sujet(df, mesure, t=T_REF):
    d = df[(df.mesure == mesure) & (df.t == t)]
    return d.groupby("sujet")["valeur"].mean()


def tableau(lignes_dict):
    t = pd.DataFrame(lignes_dict).T
    t.columns = [f"S{s}" for s in t.columns]
    t["Moyenne"] = t.mean(axis=1)
    return t


def rapport(df):
    sujets = sorted(df.sujet.unique())
    n_sujets = len(sujets)
    complet = sujets == TOUS

    a = {nom: par_sujet(df, nom) for nom in ("A0", "A1", "A2", "A3")}
    avant = par_sujet(df, "gd", 0.0).mean()
    n_essais = int(df[(df.mesure == "gd") & (df.t == 0.0)].n.sum())
    marge = 3 * 50 / np.sqrt(n_essais)
    pire_a0 = max(abs(a["A0"][s] - REF_A0[s]) for s in sujets)
    ecart_a1 = (a["A1"] - a["A0"]).mean()
    tol_a1 = 1.5 if complet else 3.0
    corr = df[df.mesure == "alignement_corr"].valeur.min()

    def ok(condition):
        return "OK" if condition else "ÉCHEC"

    print("\n=== 0. CONTRÔLES (à vérifier AVANT d'interpréter) ===")
    print(f"  Découpage vs chargeur officiel : corrélation médiane minimale {corr:.3f} "
          f"[> 0,95] {ok(corr > 0.95)}")
    print(f"  A0 = {a['A0'].mean():.1f} % ; plus gros écart à la référence par sujet : "
          f"{pire_a0:.2f} pt [<= 0,15] {ok(pire_a0 <= 0.15)}")
    print(f"  A1 - A0 (notre découpage) : {ecart_a1:+.2f} pt [entre -{tol_a1} et +{tol_a1}] "
          f"{ok(abs(ecart_a1) <= tol_a1)}")
    print(f"  Gauche/droite AVANT l'indice : {avant:.1f} % [50 ± {marge:.1f}, sinon fuite] "
          f"{ok(abs(avant - 50) <= marge)}")

    print("\n=== 1. VERS LE TEMPS RÉEL : gauche/droite (%), fenêtre 0,5 à 2,5 s ===\n")
    noms = {"A0": "A0 méthode gelée", "A1": "A1 découpage maison",
            "A2": "A2 + filtre causal", "A3": "A3 + recentrage flux"}
    t1 = tableau({noms[k]: v for k, v in a.items()})
    for sens, titre in (("A->B", "A->B"), ("B->A", "B->A")):
        t1[titre] = [df[(df.mesure == k) & (df.sens == sens)].valeur.mean() for k in a]
    textes = ["-"]
    for avant_k, k in (("A0", "A1"), ("A1", "A2"), ("A2", "A3")):
        e = (a[k] - a[avant_k]).to_numpy()
        texte = f"{e.mean():+.1f}"
        if n_sujets > 1:
            bas, haut = ic95(e)
            texte += f" [{bas:+.1f} ; {haut:+.1f}]"
        textes.append(texte)
    t1["Écart / ligne au-dessus [IC95]"] = textes
    print(t1.round(1).to_string())

    print("\n=== 2. AU FIL DU TEMPS : fenêtre de 2 s qui se termine t secondes après l'indice ===\n")
    courbe = pd.DataFrame({
        f"t={t:g}": [par_sujet(df, "gd", t).mean(), par_sujet(df, "actif", t).mean()]
        for t in INSTANTS
    }, index=["Gauche/droite juste (%)", "Détecteur dit « action » (%)"])
    print(courbe.round(1).to_string())

    print("\n=== 3. REPOS contre ACTION, par sujet (%) ===\n")
    t3 = tableau({
        "Séparation (AUC)": par_sujet(df, "auc"),
        "Mains : action détectée": par_sujet(df, "actif", T_REF),
        "Avant l'indice : fausses alarmes": par_sujet(df, "actif", 0.0),
        "Pieds/langue : détecté aussi": par_sujet(df, "actif_pieds_langue"),
    })
    print(t3.round(1).to_string())

    ms_d = df[df.mesure == "ms_decision"].valeur.median()
    ms_r = df[df.mesure == "ms_reference"].valeur.median()
    print("\n=== 4. TEMPS DE CALCUL sur cette machine ===")
    print(f"  une décision : {ms_d:.1f} ms   |   une mise à jour de la référence : {ms_r:.0f} ms")

    print("\n=== VERDICTS (critères fixés avant les résultats) ===")
    if not complet:
        print("  (essai partiel : verdicts donnés pour information seulement)")
    effet_causal = (a["A2"] - a["A1"]).mean()
    effet_flux = (a["A3"] - a["A2"]).mean()
    auc = par_sujet(df, "auc").mean()
    marge_pl = par_sujet(df, "actif", T_REF).mean() - par_sujet(df, "actif_pieds_langue").mean()
    print(f"  Filtre causal : {effet_causal:+.1f} pt -> "
          f"{'acceptable' if effet_causal >= -2 else 'coût à traiter'} (limite -2)")
    print(f"  Recentrage sur le flux : {effet_flux:+.1f} pt -> "
          f"{'adopté' if effet_flux >= -2 else 'à repenser'} (limite -2)")
    verdict = "viable" if auc >= 80 else "partiel" if auc >= 65 else "non séparable"
    print(f"  Repos contre action : AUC {auc:.1f} -> {verdict} (viable >= 80, non séparable < 65)")
    print(f"  Spécificité aux mains : {marge_pl:+.1f} pt d'avance sur pieds/langue -> "
          f"{'réagit surtout aux mains' if marge_pl >= 10 else 'détecte « une tâche », pas les mains'}"
          " (seuil 10)")


def chemin_csv(sujets):
    nom = "resultats_banc_essai_test7"
    if sorted(set(sujets)) != TOUS:
        nom += "_partiel_sujets" + "-".join(map(str, sujets))
    return DOSSIER / f"{nom}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=TOUS)
    args = parser.parse_args()
    sortie = chemin_csv(args.sujets)
    sortie.parent.mkdir(parents=True, exist_ok=True)

    lignes, depart = [], time.time()
    for sujet in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {sujet} #####")
        try:
            lignes += evaluer(sujet)
        except Exception:
            print(f"!! Échec pour le sujet {sujet} :")
            traceback.print_exc()
            continue
        pd.DataFrame(lignes).to_csv(sortie, index=False)  # sauvegarde au fur et à mesure
        print(f"Sujet {sujet} terminé en {time.time() - t0:.0f} s")

    if not lignes:
        print("Aucun résultat.")
        return
    rapport(pd.DataFrame(lignes))
    print(f"\nDurée totale : {(time.time() - depart) / 60:.1f} min")
    print(f"Fichier sauvegardé : {sortie}")


if __name__ == "__main__":
    main()
