"""
banc_essai_8.py  --  ETAPE 8 : PSEUDO-ONLINE (le signal enregistré est rejoué comme en direct).

Toutes les 0,5 s, le décodeur regarde les 2 dernières secondes et répond : rien / main gauche / main droite.
Il ne sait jamais quand les essais commencent : les repères servent UNIQUEMENT à noter ses réponses.

Lignes (une seule chose change à chaque ligne) :
  R0  déclenche dès que le détecteur "action" dépasse 0,5 (brut)
  R1  + seuil appris sur l'AUTRE session (visé : 1 fausse commande par minute de repos)
  R2  + lissage : moyenne des 3 dernières décisions
  R3  + détecteur qui a appris "rien" sur toutes les pauses ET sur pieds/langue
  R4  + côté (gauche/droite) choisi 1 s après le déclenchement
Après une commande, le décodeur ne peut pas en émettre une autre pendant 4 s.

Protocole : Jour A -> Jour B et inverse. Aucun label de la session testée. Mêmes 134 essais notés.

Utilisation (depuis la racine du projet) :
    python -m experiments.banc_essai_8 --sujets 1        # essai rapide
    python -m experiments.banc_essai_8                   # les 9 sujets
Résultats : results/banc_08/
"""
import argparse
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from experiments.banc_essai_7 import (
    DUREE_S, GAUCHE_DROITE, MEMOIRE_S, N_CALIB, PIEDS_LANGUE, T_REF, TOUS,
    charger_continu, cov_essais, cov_flux, filtrer, ic95, modele, preparer, reechantillonner,
)
from src.data_loader import load_and_prepare_data
from src.riemann_utils import (
    apply_euclidean_alignment,
    compute_reference_matrix,
    estimate_covariances,
)

warnings.filterwarnings("ignore")

# Réglages fixés AVANT les résultats : ne pas les retoucher après coup
PAS_S = 0.5             # une décision toutes les 0,5 s
MAJ_REF_S = 10.0        # la référence de recentrage est rafraîchie toutes les 10 s
MIN_FLUX = 10           # pas de décision avant 10 fenêtres de flux connues
IMAGERIE_S = 4.0        # la consigne d'imagerie dure 4 s après l'indice
TRAINE_S = DUREE_S      # juste après, la fenêtre de 2 s contient encore de l'imagerie
REFRACTAIRE_S = 4.0     # délai minimal entre deux commandes
LISSAGE = 3             # nombre de décisions moyennées (R2 et suivantes)
ATTENTE_COTE = 2        # R4 : 2 décisions = 1 s
CIBLE_FA = 1.0          # fausses commandes par minute de repos visées sur la session d'entraînement
LIMITE_FA = 2.0         # limite maximale acceptée sur la session testée (fausses/min)
SEUIL_PROTO = 60.0      # commandes justes (%) minimum pour un prototype
SEUIL_PARTIEL = 40.0    # commandes justes (%) minimum pour un résultat partiel
LIGNES = {
    "R0": {"detecteur": "base", "lissage": 1, "attente": 0, "appris": False},
    "R1": {"detecteur": "base", "lissage": 1, "attente": 0, "appris": True},
    "R2": {"detecteur": "base", "lissage": LISSAGE, "attente": 0, "appris": True},
    "R3": {"detecteur": "riche", "lissage": LISSAGE, "attente": 0, "appris": True},
    "R4": {"detecteur": "riche", "lissage": LISSAGE, "attente": ATTENTE_COTE, "appris": True},
}
NOMS = {"R0": "R0 brut (seuil 0,5)", "R1": "R1 + seuil appris", "R2": "R2 + lissage",
        "R3": "R3 + détecteur enrichi", "R4": "R4 + côté 1 s plus tard"}
# Résultats du banc 7 par sujet (moyenne des 2 sens) : ligne A3, détecteur à t=2,5 et à t=0
REF_A3 = {1: 89.2, 2: 66.8, 3: 97.0, 4: 72.8, 5: 67.2, 6: 72.0, 7: 76.9, 8: 95.5, 9: 92.2}
REF_ACTIF = {1: 91.0, 2: 64.2, 3: 91.4, 4: 81.7, 5: 72.8, 6: 72.0, 7: 98.1, 8: 77.2, 9: 77.6}
REF_AVANT = {1: 16.8, 2: 34.3, 3: 9.0, 4: 17.5, 5: 35.1, 6: 20.9, 7: 2.2, 8: 22.8, 9: 18.7}
DOSSIER = Path(__file__).resolve().parents[1] / "results" / "banc_08"


# ---------------------------------------------------------------- flux de décisions
def flux_decisions(ses, covs_flux, fins_flux):
    """Toutes les décisions d'une session : run, instant de fin u, covariance brute et recentrée.

    La référence utilisée à l'instant u ne contient que du signal terminé avant la fenêtre en cours.
    """
    numeros, instants, covs = [], [], []
    for r, run in enumerate(ses["runs"]):
        sf = run["sf"]
        n, pas = int(round(DUREE_S * sf)), int(round(PAS_S * sf))
        fins = np.arange(n, run["causal"].shape[1] + 1, pas)
        seg = np.stack([run["causal"][:, e - n:e] for e in fins])
        covs.append(estimate_covariances(reechantillonner(seg, sf)))
        instants.append(run["debut_s"] + fins / sf)
        numeros.append(np.full(len(fins), r))
    covs, u, numeros = np.concatenate(covs), np.concatenate(instants), np.concatenate(numeros)

    blocs = np.floor((u - DUREE_S + 1e-6) / MAJ_REF_S) * MAJ_REF_S
    recentrees, valide = np.empty_like(covs), np.zeros(len(u), bool)
    for t in np.unique(blocs):
        garde = (fins_flux <= t + 1e-6) & (fins_flux > t - MEMOIRE_S)
        if garde.sum() < MIN_FLUX:
            continue
        ici = blocs == t
        recentrees[ici] = apply_euclidean_alignment(covs[ici], compute_reference_matrix(covs_flux[garde]))
        valide[ici] = True
    return {"run": numeros[valide], "u": u[valide], "brut": covs[valide], "cov": recentrees[valide]}


def situer(flux, ses):
    """Range chaque décision : 'mains', 'autre' (pieds/langue), 'traine' ou 'repos'."""
    zone = np.full(len(flux["u"]), "repos", dtype=object)
    essai = np.full(len(flux["u"]), -1)
    for r in np.unique(flux["run"]):
        essais_run = np.flatnonzero(ses["run"] == r)
        indices = ses["t_s"][essais_run]
        ici = np.flatnonzero(flux["run"] == r)
        j = np.searchsorted(indices, flux["u"][ici] - 1e-6, side="left") - 1
        for i, k in zip(ici, j):
            if k < 0:
                continue
            ecart = flux["u"][i] - indices[k]
            if ecart <= IMAGERIE_S + 1e-6:
                zone[i] = "mains" if ses["classe"][essais_run[k]] in GAUCHE_DROITE else "autre"
                essai[i] = essais_run[k]
            elif ecart <= IMAGERIE_S + TRAINE_S + 1e-6:
                zone[i] = "traine"
                essai[i] = essais_run[k]
    return zone, essai


# ---------------------------------------------------------------- détecteurs
def donnees_detecteurs(prep, ses, flux, zone):
    """Exemples d'apprentissage (session d'entraînement) : covariances, 0/1, numéro de run."""
    ref = prep["ref_tout"]
    runs_gd = ses["run"][np.isin(ses["classe"], GAUCHE_DROITE)]
    actif = apply_euclidean_alignment(prep["t"][T_REF], ref)
    avant = apply_euclidean_alignment(prep["t"][0.0], ref)
    base = (np.concatenate([avant, actif]), np.repeat([0, 1], len(actif)),
            np.concatenate([runs_gd, runs_gd]))

    pl = np.flatnonzero(np.isin(ses["classe"], PIEDS_LANGUE))
    rien = np.concatenate([
        apply_euclidean_alignment(flux["brut"][zone == "repos"], ref),
        apply_euclidean_alignment(cov_essais(ses, pl, T_REF), ref),
    ])
    runs_rien = np.concatenate([flux["run"][zone == "repos"], ses["run"][pl]])
    riche = (np.concatenate([rien, actif]), np.repeat([0, 1], [len(rien), len(actif)]),
             np.concatenate([runs_rien, runs_gd]))
    return {"base": base, "riche": riche}, actif


def detecteur(c, y):
    # "balanced" : les deux classes pèsent autant, même si "rien" a beaucoup plus d'exemples
    return make_pipeline(
        TangentSpace(metric="riemann"),
        LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
    ).fit(c, y)


def scores_hors_pli(donnees, flux):
    """Scores sur la session d'entraînement, chaque run étant noté par un détecteur qui ne l'a pas vu."""
    c, y, runs = donnees
    score = np.zeros(len(flux["u"]))
    for r in np.unique(flux["run"]):
        ici = flux["run"] == r
        m = detecteur(c[runs != r], y[runs != r])
        score[ici] = m.predict_proba(flux["cov"][ici])[:, 1]
    return score


# ---------------------------------------------------------------- règle de déclenchement
def lisser(p, runs, k):
    """Moyenne des k dernières décisions (passé uniquement, remise à zéro à chaque run)."""
    if k == 1:
        return p
    return pd.Series(p).groupby(runs).transform(lambda x: x.rolling(k, min_periods=1).mean()).to_numpy()


def declencher(score, seuil, runs, u, zone):
    """Instants des commandes, et instants où une fausse commande était possible."""
    tirs, comptable = np.zeros(len(u), bool), np.zeros(len(u), bool)
    fin_blocage, parti_du_repos, run_courant = -np.inf, False, None
    for i in range(len(u)):
        if runs[i] != run_courant:
            fin_blocage, run_courant = -np.inf, runs[i]
        libre = u[i] >= fin_blocage - 1e-6
        # un blocage causé par une commande en pleine tâche ne compte pas comme du repos "réussi"
        comptable[i] = libre or parti_du_repos
        if libre and score[i] > seuil:
            tirs[i] = True
            fin_blocage, parti_du_repos = u[i] + REFRACTAIRE_S, zone[i] == "repos"
    return tirs, comptable


def fausses_par_minute(tirs, comptable, zone, periode):
    repos = (zone == "repos") & periode
    minutes = (comptable & repos).sum() * PAS_S / 60
    return (tirs & repos).sum() / minutes if minutes > 0 else 0.0


def choisir_seuil(score, flux, zone, periode):
    """Le seuil le plus bas qui respecte la cible de fausses commandes sur la session d'entraînement."""
    candidats = np.unique(np.quantile(score, np.linspace(0, 1, 401)))[::-1]
    seuil = candidats[0]
    for s in candidats:
        tirs, comptable = declencher(score, s, flux["run"], flux["u"], zone)
        if fausses_par_minute(tirs, comptable, zone, periode) > CIBLE_FA:
            break
        seuil = s
    return seuil


# ---------------------------------------------------------------- notation
def periode_notee(flux, ses):
    """Tout ce qui suit le début du 11e essai gauche/droite (les 10 premiers amorcent)."""
    gd = np.flatnonzero(np.isin(ses["classe"], GAUCHE_DROITE))
    pl = np.flatnonzero(np.isin(ses["classe"], PIEDS_LANGUE))
    premier = ses["t_s"][gd[N_CALIB]]
    return flux["u"] >= premier - 2.0, gd[N_CALIB:], pl[ses["t_s"][pl] > premier]


def noter_commandes(tirs, comptable, p_droite, attente, flux, zone, essai, ses):
    """Compare chaque commande à ce que faisait la personne à ce moment-là."""
    periode, essais_gd, essais_pl = periode_notee(flux, ses)
    notes_gd, notes_pl = set(essais_gd.tolist()), set(essais_pl.tolist())
    deja, latences, journal = set(), [], []
    n = dict.fromkeys(("juste", "mauvais_cote", "doublon", "autre", "repos", "traine"), 0)
    for i in np.flatnonzero(tirs & periode):
        j = i
        while j - i < attente and j + 1 < len(tirs) and flux["run"][j + 1] == flux["run"][i]:
            j += 1
        cote = GAUCHE_DROITE[int(p_droite[j] > 0.5)]
        e = int(essai[i])
        if zone[i] == "mains" and e in notes_gd:
            if e in deja:
                issue = "doublon"
            else:
                deja.add(e)
                issue = "juste" if cote == ses["classe"][e] else "mauvais_cote"
                if issue == "juste":
                    latences.append(flux["u"][j] - ses["t_s"][e])
        elif zone[i] == "autre" and e in notes_pl:
            issue = "autre"
        elif zone[i] in ("traine", "repos"):
            issue = zone[i]
        else:
            continue
        n[issue] += 1
        journal.append({"run": int(flux["run"][i]), "u": float(flux["u"][j]), "issue": issue,
                        "cote": cote, "essai": e})

    autres_touches = len({x["essai"] for x in journal if x["issue"] == "autre"})
    total = sum(n.values())
    mesures = {
        "juste": (100 * n["juste"] / len(essais_gd), len(essais_gd)),
        "mauvais_cote": (100 * n["mauvais_cote"] / len(essais_gd), len(essais_gd)),
        "fa_repos_min": (fausses_par_minute(tirs, comptable, zone, periode), n["repos"]),
        "autres_touches": (100 * autres_touches / len(essais_pl), len(essais_pl)),
        "fiabilite": (100 * n["juste"] / total if total else np.nan, total),
        "latence_s": (np.median(latences) if latences else np.nan, len(latences)),
    }
    for issue, nombre in n.items():
        mesures[f"n_{issue}"] = (nombre, total)
    return mesures, journal


# ---------------------------------------------------------------- contrôles
def controle_futur(ses, flux):
    """Coupe le signal au milieu d'un run : les décisions déjà prises ne doivent pas bouger."""
    r = len(ses["runs"]) // 2
    run = ses["runs"][r]
    moitie = run["causal"].shape[1] // 2
    tronquee = {"runs": ses["runs"][:r] + [dict(run, causal=run["causal"][:, :moitie])]}
    partiel = flux_decisions(tronquee, *cov_flux(tronquee))
    avant = partiel["cov"][partiel["run"] == r]
    complet = flux["cov"][flux["run"] == r][:len(avant)]
    ecart_decisions = np.abs(complet - avant).max()

    bruit = np.random.default_rng(0).standard_normal((2, 4000))
    ecart_filtre = np.abs(filtrer(bruit[:, :2000], 250.0, True) - filtrer(bruit, 250.0, True)[:, :2000]).max()
    return float(max(ecart_decisions, ecart_filtre))


def accord_rejeu(flux, p_droite, ses):
    """Gauche/droite avec la décision du rejeu la plus proche de indice + 2,5 s (comparaison à A3)."""
    gd = np.flatnonzero(np.isin(ses["classe"], GAUCHE_DROITE))[N_CALIB:]
    justes = []
    for e in gd:
        ici = np.flatnonzero(flux["run"] == ses["run"][e])
        i = ici[np.argmin(np.abs(flux["u"][ici] - ses["t_s"][e] - T_REF))]
        justes.append(GAUCHE_DROITE[int(p_droite[i] > 0.5)] == ses["classe"][e])
    return 100 * np.mean(justes)


# ---------------------------------------------------------------- un sujet
def evaluer(sujet):
    X1, y1, X2, y2 = load_and_prepare_data(subject=sujet)
    sessions = charger_continu(sujet)
    prep = [preparer(sessions[0], X1, y1), preparer(sessions[1], X2, y2)]
    flux, zones = [], []
    for ses in sessions:
        f = flux_decisions(ses, *cov_flux(ses))
        flux.append(f)
        zones.append(situer(f, ses))

    lignes, journal, a_sauver = [], [], {}
    for k, sens in ((1, "A->B"), (0, "B->A")):
        app, test = prep[1 - k], prep[k]
        ses_app, ses_test = sessions[1 - k], sessions[k]
        f_app, f_test = flux[1 - k], flux[k]
        (zone_app, _), (zone_test, essai_test) = zones[1 - k], zones[k]

        def noter(ligne, mesure, valeur, n):
            lignes.append({"sujet": sujet, "sens": sens, "ligne": ligne, "mesure": mesure,
                           "valeur": float(valeur), "n": int(n)})

        donnees, app_actif = donnees_detecteurs(app, ses_app, f_app, zone_app)
        m_gd = modele(app_actif, app["y"])
        detecteurs = {nom: detecteur(c, y) for nom, (c, y, _) in donnees.items()}

        # P0 : reproduction exacte du banc 7 (fenêtre calée sur l'indice)
        y_test = test["y"][N_CALIB:]
        cal = np.array([apply_euclidean_alignment(test["t"][T_REF][N_CALIB + i:N_CALIB + i + 1], ref)[0]
                        for i, ref in enumerate(test["refs_gd"])])
        cal_avant = np.array([apply_euclidean_alignment(test["t"][0.0][N_CALIB + i:N_CALIB + i + 1], ref)[0]
                              for i, ref in enumerate(test["refs_gd"])])
        noter("P0", "A3", 100 * np.mean(m_gd.predict(cal) == y_test), len(y_test))
        noter("P0", "actif", 100 * np.mean(detecteurs["base"].predict_proba(cal)[:, 1] > 0.5), len(y_test))
        noter("P0", "avant", 100 * np.mean(detecteurs["base"].predict_proba(cal_avant)[:, 1] > 0.5), len(y_test))

        # rejeu
        p_droite = m_gd.predict_proba(f_test["cov"])[:, 1]
        noter("P0", "rejeu_gd", accord_rejeu(f_test, p_droite, ses_test), len(y_test))
        if sens == "A->B":
            noter("P0", "ecart_futur", controle_futur(ses_test, f_test), 1)

        periode_app = periode_notee(f_app, ses_app)[0]
        p_test = {nom: m.predict_proba(f_test["cov"])[:, 1] for nom, m in detecteurs.items()}
        p_app = {nom: scores_hors_pli(d, f_app) for nom, d in donnees.items()}

        for ligne, r in LIGNES.items():
            nom, lis = r["detecteur"], r["lissage"]
            seuil = 0.5
            if r["appris"]:
                seuil = choisir_seuil(lisser(p_app[nom], f_app["run"], lis), f_app, zone_app, periode_app)
            score = lisser(p_test[nom], f_test["run"], lis)
            tirs, comptable = declencher(score, seuil, f_test["run"], f_test["u"], zone_test)
            mesures, evenements = noter_commandes(
                tirs, comptable, lisser(p_droite, f_test["run"], lis), r["attente"],
                f_test, zone_test, essai_test, ses_test)
            for mesure, (valeur, n) in mesures.items():
                noter(ligne, mesure, valeur, n)
            noter(ligne, "seuil", seuil, 1)
            journal += [dict(sujet=sujet, sens=sens, ligne=ligne, **e) for e in evenements]

        prefixe = "AB" if sens == "A->B" else "BA"
        a_sauver.update({
            f"{prefixe}_run": f_test["run"], f"{prefixe}_u": f_test["u"],
            f"{prefixe}_zone": zone_test.astype(str), f"{prefixe}_essai": essai_test,
            f"{prefixe}_p_droite": p_droite,
            f"{prefixe}_p_base": p_test["base"], f"{prefixe}_p_riche": p_test["riche"],
        })
    return lignes, journal, a_sauver


# ---------------------------------------------------------------- tableaux et verdicts
def par_sujet(df, ligne, mesure):
    d = df[(df.ligne == ligne) & (df.mesure == mesure)]
    return d.groupby("sujet")["valeur"].mean()


def ecart(df, apres, avant, mesure):
    e = (par_sujet(df, apres, mesure) - par_sujet(df, avant, mesure)).to_numpy()
    texte = f"{e.mean():+.1f}"
    if len(e) > 1:
        bas, haut = ic95(e)
        texte += f" [{bas:+.1f} ; {haut:+.1f}]"
    return texte


def rapport(df):
    sujets = sorted(df.sujet.unique())
    complet = sujets == TOUS

    def ok(condition):
        return "OK" if condition else "ÉCHEC"

    print("\n=== 0. CONTRÔLES (à vérifier AVANT d'interpréter) ===")
    for mesure, ref, nom in (("A3", REF_A3, "A3 (banc 7)"), ("actif", REF_ACTIF, "Détecteur à t=2,5"),
                             ("avant", REF_AVANT, "Détecteur à t=0")):
        v = par_sujet(df, "P0", mesure)
        pire = max(abs(v[s] - ref[s]) for s in sujets)
        print(f"  {nom} = {v.mean():.1f} % ; plus gros écart au banc 7 par sujet : {pire:.2f} pt "
              f"[<= 0,15] {ok(pire <= 0.15)}")
    d = (par_sujet(df, "P0", "rejeu_gd") - par_sujet(df, "P0", "A3")).mean()
    tol = 1.5 if complet else 3.0
    print(f"  Rejeu - A3 à l'instant de l'indice + 2,5 s : {d:+.2f} pt [entre -{tol} et +{tol}] "
          f"{ok(abs(d) <= tol)}")
    futur = df[df.mesure == "ecart_futur"].valeur.max()
    print(f"  Effet du futur sur les décisions passées : {futur:.1e} [< 1e-8] {ok(futur < 1e-8)}")

    colonnes = [("juste", "commande juste %"), ("mauvais_cote", "mauvais côté %"),
                ("fa_repos_min", "fausses/min repos"), ("autres_touches", "pieds/langue %"),
                ("fiabilite", "fiabilité %"), ("latence_s", "délai s"), ("seuil", "seuil")]
    print("\n=== 1. PSEUDO-ONLINE (moyenne des sujets) ===\n")
    t1 = pd.DataFrame({titre: [par_sujet(df, l, m).mean() for l in LIGNES] for m, titre in colonnes},
                      index=[NOMS[l] for l in LIGNES])
    print(t1.round(2).to_string())
    print("\n  commande juste   : part des essais main gauche/droite qui reçoivent la bonne commande en 4 s")
    print("  pieds/langue     : part des essais pieds/langue qui déclenchent une commande (à tort)")
    print("  fiabilité        : parmi toutes les commandes émises, part qui est juste")
    print("  délai            : temps entre l'indice et la commande juste (médiane)")

    print("\n=== 2. CE QU'APPORTE CHAQUE LIGNE (écart avec la ligne au-dessus, IC95) ===\n")
    noms = list(LIGNES)
    t2 = pd.DataFrame(
        {titre: [ecart(df, b, a, m) for a, b in zip(noms, noms[1:])]
         for m, titre in (("juste", "commande juste"), ("fa_repos_min", "fausses/min"),
                          ("autres_touches", "pieds/langue"))},
        index=[NOMS[l] for l in noms[1:]])
    print(t2.to_string())

    print("\n=== 3. PAR SUJET ===")
    for mesure, titre in (("juste", "Commande juste (%)"), ("fa_repos_min", "Fausses commandes / min au repos"),
                          ("autres_touches", "Pieds/langue qui déclenchent (%)")):
        t = pd.DataFrame({NOMS[l]: par_sujet(df, l, mesure) for l in ("R2", "R3", "R4")}).T
        t.columns = [f"S{s}" for s in t.columns]
        print(f"\n{titre}\n{t.round(1).to_string()}")

    print("\n=== VERDICTS (critères fixés avant les résultats) ===")
    if not complet:
        print("  (essai partiel : verdicts donnés pour information seulement)")
    m = {l: {x: par_sujet(df, l, x).mean() for x in ("juste", "fa_repos_min", "autres_touches")}
         for l in LIGNES}
    fa = m["R2"]["fa_repos_min"]
    print(f"  Seuil appris la veille : {fa:.1f} fausses/min le jour testé (visé {CIBLE_FA:.1f}) -> "
          f"{'il tient' if fa <= LIMITE_FA else 'il ne se transfère pas'} (limite {LIMITE_FA:.1f})")
    lisse = m["R2"]["juste"] >= m["R1"]["juste"] and fa <= m["R1"]["fa_repos_min"] + 0.5
    print(f"  Lissage (R2) : {'adopté' if lisse else 'non adopté'} "
          "(commande juste au moins égale, fausses/min pas plus de +0,5)")
    riche = (m["R2"]["autres_touches"] - m["R3"]["autres_touches"] >= 10
             and m["R3"]["juste"] >= m["R2"]["juste"] - 5)
    print(f"  Détecteur enrichi (R3) : {'adopté' if riche else 'non adopté'} "
          "(au moins 10 pts de moins sur pieds/langue, commande juste -5 pts au pire)")
    cote = m["R4"]["juste"] - m["R3"]["juste"]
    print(f"  Côté choisi 1 s plus tard (R4) : {cote:+.1f} pt -> {'adopté' if cote >= 3 else 'non adopté'} "
          "(au moins +3 pts, au prix de 1 s de délai)")
    for l in ("R2", "R3", "R4"):
        juste, faux = m[l]["juste"], m[l]["fa_repos_min"]
        verdict = ("minimum prototype atteint" if juste >= SEUIL_PROTO and faux <= LIMITE_FA
                   else "partiel" if juste >= SEUIL_PARTIEL and faux <= LIMITE_FA else "insuffisant")
        hasard = 50 * (1 - np.exp(-faux * IMAGERIE_S / 60))
        print(f"  {NOMS[l]} : {juste:.1f} % de commandes justes, {faux:.1f} fausses/min -> {verdict} "
              f"(au hasard, même débit de fausses : {hasard:.0f} %)")


def chemin(sujets, nom):
    base = f"resultats_banc_essai_test8{nom}"
    if sorted(set(sujets)) != TOUS:
        base += "_partiel_sujets" + "-".join(map(str, sujets))
    return DOSSIER / f"{base}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=TOUS)
    args = parser.parse_args()
    sortie, sortie_journal = chemin(args.sujets, ""), chemin(args.sujets, "_commandes")
    sortie.parent.mkdir(parents=True, exist_ok=True)

    lignes, journal, depart = [], [], time.time()
    for sujet in args.sujets:
        t0 = time.time()
        print(f"\n##### Sujet {sujet} #####")
        try:
            l, j, flux = evaluer(sujet)
        except Exception:
            print(f"!! Échec pour le sujet {sujet} :")
            traceback.print_exc()
            continue
        lignes += l
        journal += j
        pd.DataFrame(lignes).to_csv(sortie, index=False)  # sauvegarde au fur et à mesure
        pd.DataFrame(journal).to_csv(sortie_journal, index=False)
        # probabilités de chaque décision : permet de tester d'autres règles sans tout recalculer
        np.savez_compressed(DOSSIER / f"flux_sujet{sujet}.npz", **flux)
        print(f"Sujet {sujet} terminé en {time.time() - t0:.0f} s")

    if not lignes:
        print("Aucun résultat.")
        return
    rapport(pd.DataFrame(lignes))
    print(f"\nDurée totale : {(time.time() - depart) / 60:.1f} min")
    print(f"Fichiers sauvegardés : {sortie}\n                       {sortie_journal}")


if __name__ == "__main__":
    main()
