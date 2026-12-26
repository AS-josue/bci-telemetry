"""
Banc 16, étape préalable : COMPTER les fenêtres d'apprentissage des lignes K et E.
AUCUN DÉCODAGE : ni covariance, ni modèle, ni score. Lit les repères de calibration et les étiquettes vraies. N'écrit rien.
Règles : claude/banc_16_protocole.md (sections 3 et 4). Le banc 16 importera ces mêmes fonctions.

MODES (depuis la racine du dépôt) :
    python -m experiments.compter_banc_16 --autotest   # sans données : le script se teste lui-même
    python -m experiments.compter_banc_16              # les vrais fichiers de data/bci_iv_1/
"""
import argparse
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import banc_essai_13 as b13
from src import bench_utils as bu

REFERENCE = Path("results/banc_13/resultats_banc_essai_test13.csv")
COUPURES_ATTENDUES = {"a": 2, "b": 3, "f": 3, "g": 3}   # pauses longues entre les runs d'évaluation
GARDE_S = 2.0                                           # écart minimal entre une fenêtre apprise et une décision notée par le même modèle
RESERVE_N = 100                                         # moins de 100 exemples par classe : « avec réserve » (moitié de D0)


# ================================================================ les règles de sélection
def sans_recouvrement(u, masque, duree):
    """Parmi les décisions du masque, dans l'ordre du temps : une fenêtre gardée, puis la suivante au moins `duree` plus tard."""
    garde, dernier = [], -np.inf
    for i in np.flatnonzero(masque):
        if u[i] >= dernier + duree - 1e-6:
            garde.append(i)
            dernier = u[i]
    return np.array(garde, int)


def dans_une_imagerie(u, debuts, fins, duree):
    """Vrai si la fenêtre [u - duree ; u] tient EN ENTIER dans une imagerie [debut ; fin] (imageries triées, sans recouvrement)."""
    k = np.searchsorted(debuts, u - duree + 1e-6, side="right") - 1
    return (k >= 0) & (u <= fins[np.maximum(k, 0)] + 1e-6)


def prelever(idx, n):
    """Exactement n éléments, à intervalles réguliers dans l'ordre du temps (aucun tirage)."""
    if n > len(idx):
        raise ValueError(f"{n} demandés pour {len(idx)} disponibles")
    return idx[np.round(np.linspace(0, len(idx) - 1, n)).astype(int)]


def choisir_calibration(ses, grille, cfg):
    """(indices « action », indices « rien ») de la calibration, sur la grille des décisions."""
    u, run = grille["u"], grille["run"]
    zone, _ = bu.situer(grille, ses, cfg)
    zone_hp = b13.zone_calibration(grille, ses, zone, cfg)        # « repos » sans les pauses de calibration
    action, rien = [], []
    for r in np.unique(run):
        ici = run == r
        debuts = np.sort(ses["t_s"][ses["run"] == r])
        action.append(sans_recouvrement(u, ici & dans_une_imagerie(u, debuts, debuts + cfg.imagerie_s, cfg.duree_s), cfg.duree_s))
        rien.append(sans_recouvrement(u, ici & (zone_hp == "repos"), cfg.duree_s))
    return np.concatenate(action), np.concatenate(rien)


def choisir_evaluation(ana, u, sf, cfg):
    """(« action », « rien », coupures en s) de l'évaluation. Début d'une imagerie = début de la consigne (NaN, amendement A1)."""
    debuts = np.array([i["debut"] for i in ana["imageries"]]) / sf
    fins = np.array([i["fin"] for i in ana["imageries"]]) / sf
    zone, _ = b13.zones_depuis(ana, u, sf)
    action = sans_recouvrement(u, dans_une_imagerie(u, debuts, fins, cfg.duree_s), cfg.duree_s)
    rien = sans_recouvrement(u, zone == "repos", cfg.duree_s)     # « repos » court : les pauses sont une autre zone
    coupures = np.array([(p["debut"] + p["fin"]) / 2 / sf for p in ana["nan"] if p["type"] == "pause"])
    return action, rien, coupures


def echantillons_imagerie(u, ana, sf, cfg):
    """Contrôle indépendant, échantillon par échantillon : part d'imagerie (0 à 1) dans chaque fenêtre finissant en u."""
    imag = np.zeros(ana["n"], bool)
    for i in ana["imageries"]:
        imag[i["debut"]:i["fin"]] = True
    n = int(round(cfg.duree_s * sf))
    fins = np.rint(u * sf).astype(int)
    return np.array([imag[f - n:f].mean() for f in fins])


# ================================================================ un sujet
def compter_sujet(cal, evp, cfg):
    ses = b13.session_calibration(cal, cfg, signal=False)
    grille_c = b13.grille_decisions(b13.longueurs(ses), cfg)
    k_action, k_rien = choisir_calibration(ses, grille_c, cfg)

    sf = evp["sf"]
    if evp["lab"] is None:
        raise ValueError("étiquettes vraies absentes ou de longueur inattendue")
    ana = b13.analyser_etiquettes(evp["lab"], sf, cfg)
    if ana["anomalies"]:
        raise ValueError(f"étiquettes non conformes : {ana['anomalies'][:3]}")
    u = b13.grille_decisions(b13.longueurs(b13.session_signal_evaluation(evp["x"], sf, cfg, signal=False)), cfg)["u"]
    action, rien, coupures = choisir_evaluation(ana, u, sf, cfg)
    n_tranches = len(coupures) + 1
    tranche = np.searchsorted(coupures, u)
    tranche_imagerie = np.searchsorted(coupures, np.array([i["debut"] for i in ana["imageries"]]) / sf)

    apprend = [(action[tranche[action] != f], rien[tranche[rien] != f]) for f in range(n_tranches)]
    n_action = min([len(k_action)] + [len(a) for a, _ in apprend])
    n_rien = min([len(k_rien)] + [len(r) for _, r in apprend])

    ecart = np.inf
    for f, (a, r) in enumerate(apprend):
        appris = u[np.concatenate([prelever(a, n_action), prelever(r, n_rien)])]
        notees = u[tranche == f]
        if len(appris) and len(notees):
            d = np.maximum((appris - cfg.duree_s)[:, None] - notees[None, :], (notees - cfg.duree_s)[None, :] - appris[:, None])
            ecart = min(ecart, float(d.min()))

    pur_a = echantillons_imagerie(u[action], ana, sf, cfg)
    pur_r = echantillons_imagerie(u[rien], ana, sf, cfg)
    return {"n_imageries": len(ana["imageries"]), "n_coupures": len(coupures), "coupures": coupures,
            "imageries": [int((tranche_imagerie == f).sum()) for f in range(n_tranches)],
            "action": [int((tranche[action] == f).sum()) for f in range(n_tranches)],
            "rien": [int((tranche[rien] == f).sum()) for f in range(n_tranches)],
            "apprend_action": [len(a) for a, _ in apprend], "apprend_rien": [len(r) for _, r in apprend],
            "k_action": len(k_action), "k_rien": len(k_rien), "n_action": n_action, "n_rien": n_rien, "ecart_s": ecart,
            "action_pure": bool(len(pur_a) and pur_a.min() == 1.0), "rien_pur": bool(len(pur_r) and pur_r.max() == 0.0)}


def afficher(lettre, c, reference):
    attendu = COUPURES_ATTENDUES.get(lettre)
    controles = [("pauses longues entre runs", c["n_coupures"] == attendu, f"{c['n_coupures']} (attendu {attendu})"),
                 ("toute fenêtre « action » est 100 % imagerie", c["action_pure"], "vérifié échantillon par échantillon"),
                 ("toute fenêtre « rien » est 0 % imagerie", c["rien_pur"], "vérifié échantillon par échantillon"),
                 (f"écart appris / noté >= {GARDE_S:g} s", c["ecart_s"] >= GARDE_S - 1e-6, f"plus petit écart {c['ecart_s']:.1f} s")]
    if reference is not None:
        controles.append(("imageries = banc 13", c["n_imageries"] == reference, f"{c['n_imageries']} (banc 13 : {reference})"))
    print(f"\n--- sujet {lettre} ---")
    for nom, ok, det in controles:
        print(f"  {'OK   ' if ok else 'ÉCHEC'} {nom} : {det}")
    print(f"  {'tranche':<10}{'imageries':>10}{'action':>8}{'rien':>7}   | modèle qui la note apprend : action, rien")
    for f, (i, a, r) in enumerate(zip(c["imageries"], c["action"], c["rien"])):
        print(f"  {f + 1:<10}{i:>10}{a:>8}{r:>7}   | {c['apprend_action'][f]:>5} {c['apprend_rien'][f]:>5}")
    print(f"  calibration (K) : action {c['k_action']}, rien {c['k_rien']}")
    reserve = "  -> AVEC RÉSERVE" if min(c["n_action"], c["n_rien"]) < RESERVE_N else ""
    print(f"  RETENU pour K et chaque modèle de E : action {c['n_action']}, rien {c['n_rien']}{reserve}")
    return all(ok for _, ok, _ in controles)


def compter(dossier, lettres=b13.SUJETS, reference=REFERENCE):
    refs = {}
    if reference is not None and Path(reference).exists():
        df = pd.read_csv(reference)
        d = df[(df.ligne == "info") & (df.mesure == "n_imageries")]
        refs = {str(s): int(v) for s, v in zip(d.sujet, d.valeur)}
    else:
        print(f"CSV du banc 13 absent ({reference}) : pas de recoupement du nombre d'imageries.")
    print("=== Banc 16 : COMPTAGE des fenêtres d'apprentissage (aucun décodage) ===")
    tout_ok = True
    for s in lettres:
        try:
            cal, evp = b13.charger_sujet(s, dossier)
            c = compter_sujet(cal, evp, b13.cfg_sujet(cal["classes"]))
        except (b13.ErreurLecture, ValueError) as e:
            print(f"\n--- sujet {s} ---\n  ÉCHEC : {e}")
            tout_ok = False
            continue
        tout_ok &= afficher(s, c, refs.get(s))
    print(f"\n{'TOUS LES CONTRÔLES SONT OK' if tout_ok else 'AU MOINS UN ÉCHEC'} : envoyer cet affichage en entier.")
    return 0 if tout_ok else 1


# ================================================================ autotest
def etiquettes_par_runs(rng, sf, n_runs=4, par_run=60):
    """Étiquettes simulées à la structure réelle : comme `b13.etiquettes_simulees`, mais les pauses longues séparent des runs."""
    n = n_runs * par_run
    ordre = rng.permutation([-1] * (n // 2) + [1] * (n // 2))
    morceaux = [(np.nan, 31.9), (0, 4.6)]
    for k in range(n):
        morceaux += [(np.nan, 1.0), (ordre[k], round(rng.uniform(1.5, 8.0), 2) - 1.0)]
        if k == n - 1:
            morceaux.append((np.nan, 4.6))
        elif (k + 1) % par_run == 0:
            morceaux += [(np.nan, round(rng.uniform(36.0, 39.0), 2)), (0, round(rng.uniform(0.4, 8.4), 2))]
        else:
            morceaux += [(np.nan, 1.0), (0, round(rng.uniform(1.5, 8.0) - 1.0, 2))]
    return np.concatenate([np.full(int(round(d * sf)), float(v)) for v, d in morceaux])


def scene_evaluation():
    """Étiquettes écrites à la main (100 Hz) : 4 imageries de 5 / 1,5 / 7 / 4 s et UNE pause longue. Réponses connues."""
    morceaux = [(np.nan, 10), (0, 4),                                        # 0-14 : début puis repos
                (np.nan, 1), (-1, 4), (np.nan, 1), (0, 5),                   # imagerie 1 : 14-19 ; repos 21-25
                (np.nan, 1), (1, 0.5), (np.nan, 1), (0, 1),                  # imagerie 2 : 25-26,5 (trop courte) ; aucun repos
                (np.nan, 1), (-1, 6), (np.nan, 37), (0, 3),                  # imagerie 3 : 28,5-35,5 ; pause 35,5-72,5 ; repos 72,5-75,5
                (np.nan, 1), (1, 3), (np.nan, 5)]                            # imagerie 4 : 75,5-79,5 ; fin
    return np.concatenate([np.full(int(round(d * 100)), float(v)) for v, d in morceaux])


def scene_calibration():
    """4 flèches à 10 / 18,2 / 60 / 68 s, 80 s de signal, coupure des 2 runs à 41,1 s. Réponses connues."""
    return {"sf": 100.0, "pos": np.array([1001, 1821, 6001, 6801]), "y": np.array([-1.0, 1.0, -1.0, 1.0]),
            "classes": ["left", "right"], "x": np.zeros((2, 8000))}


def test_scenes(T):
    cfg = b13.cfg_sujet(["left", "right"])
    ana = b13.analyser_etiquettes(scene_evaluation(), 100.0, cfg)
    T("scène évaluation : étiquettes conformes, 4 imageries", not ana["anomalies"] and len(ana["imageries"]) == 4)
    u = np.arange(2.0, 84.5 + 1e-9, 0.5)
    action, rien, coupures = choisir_evaluation(ana, u, 100.0, cfg)
    T("évaluation « action » (calculée à la main)", list(u[action]) == [16.0, 18.0, 30.5, 32.5, 34.5, 77.5, 79.5])
    T("évaluation « rien » (calculée à la main)", list(u[rien]) == [10.5, 12.5, 21.5, 23.5, 73.0, 75.0])
    T("une coupure au milieu de la pause (54,0 s)", len(coupures) == 1 and abs(coupures[0] - 54.0) < 1e-9)
    T("fenêtres « action » 100 % imagerie", echantillons_imagerie(u[action], ana, 100.0, cfg).min() == 1.0)
    T("fenêtres « rien » 0 % imagerie", echantillons_imagerie(u[rien], ana, 100.0, cfg).max() == 0.0)
    ses = b13.session_calibration(scene_calibration(), cfg, signal=False)
    u_c = np.concatenate([np.arange(2.0, 41.1, 0.5), np.arange(43.0, 80.0 + 1e-9, 0.5)])
    grille = {"u": u_c, "run": (u_c > 41.1).astype(int)}
    action, rien = choisir_calibration(ses, grille, cfg)
    T("calibration « action » (calculée à la main)", list(u_c[action]) == [12.0, 14.0, 20.5, 62.0, 64.0, 70.0, 72.0])
    T("calibration « rien » (calculée à la main)", list(u_c[rien]) == [16.5, 66.5, 74.5, 76.5, 78.5])
    idx = np.arange(10, 27)
    p = prelever(idx, 5)
    T("prélèvement régulier : 5 sur 17, premier et dernier compris", list(p) == [10, 14, 18, 22, 26])
    T("prélèvement de tout = tout", np.array_equal(prelever(idx, 17), idx))
    try:
        prelever(idx, 18)
        T("prélèvement de plus que disponible refusé", False)
    except ValueError:
        T("prélèvement de plus que disponible refusé", True)


def test_bout_en_bout(T, dossier):
    """Fichiers simulés au format réel (4 sujets, 59 canaux sur 1, 8 sur les autres), lus par le code du banc 13."""
    for graine, lettre in enumerate(b13.SUJETS):
        rng = np.random.default_rng(100 + graine)
        s = b13.fabriquer_sujet(graine, ["left", "right"], n_canaux=59 if lettre == "a" else 8)
        s["lab_ev"] = etiquettes_par_runs(rng, b13.FS, par_run=30 if lettre == "f" else 60)   # f : runs courts, E limite N
        s["cnt_ev"] = np.zeros((len(s["lab_ev"]), s["cnt_cal"].shape[1]), np.int16)
        b13.ecrire_fichiers(dossier, lettre, s)
    resultats = {}
    for lettre in b13.SUJETS:
        cal, evp = b13.charger_sujet(lettre, dossier)
        resultats[lettre] = compter_sujet(cal, evp, b13.cfg_sujet(cal["classes"]))
    for s, c in resultats.items():
        T(f"{s} : pauses longues trouvées", c["n_coupures"] == COUPURES_ATTENDUES[s])
        T(f"{s} : fenêtres pures", c["action_pure"] and c["rien_pur"])
        T(f"{s} : écart appris / noté >= 2 s", c["ecart_s"] >= GARDE_S - 1e-6)
        T(f"{s} : N = le plus petit effectif", c["n_action"] == min([c["k_action"]] + c["apprend_action"])
          and c["n_rien"] == min([c["k_rien"]] + c["apprend_rien"]))
        T(f"{s} : apprend = total - tranche notée", c["apprend_action"] == [sum(c["action"]) - x for x in c["action"]]
          and c["apprend_rien"] == [sum(c["rien"]) - x for x in c["rien"]])
    T("f : quand un pli de E est le plus petit, c'est lui qui fixe N", resultats["f"]["n_rien"] < resultats["f"]["k_rien"])
    T("b : quand la calibration est la plus petite, c'est elle qui fixe N", resultats["b"]["n_action"] == resultats["b"]["k_action"])
    T("l'affichage complet passe", compter(dossier, reference=None) == 0)


def autotest():
    echecs, lignes = [], []

    def T(nom, ok):
        lignes.append(f"  {'OK   ' if ok else 'ÉCHEC'} {nom}")
        if not ok:
            echecs.append(nom)

    test_scenes(T)
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        test_bout_en_bout(T, Path(d))
    print("\n".join(lignes))
    print(f"\n{len(lignes) - len(echecs)}/{len(lignes)} contrôles OK")
    return 1 if echecs else 0


def main():
    p = argparse.ArgumentParser(description="Banc 16 : comptage des fenêtres, sans décodage")
    p.add_argument("--autotest", action="store_true")
    p.add_argument("--dossier", default=str(b13.DOSSIER))
    a = p.parse_args()
    return autotest() if a.autotest else compter(Path(a.dossier))


if __name__ == "__main__":
    sys.exit(main())
