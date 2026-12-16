"""
banc_essai_10a.py  --  ETAPE 10a : FENÊTRE D'ÉCOUTE ouverte par le jeu (relecture du banc 9, sans réentraîner).

Question : si le jeu annonce quand un choix est attendu, combien de commandes justes obtient-on,
et pour combien de commandes envoyées à quelqu'un qui ne voulait rien faire ?

La fenêtre s'ouvre à l'indice (t0). Seules les décisions dont la fin est entre t0+2 et t0+3 s comptent.
La première qui dépasse le seuil déclenche ; le côté est lu au même instant ; une commande au plus.
  fenêtres "main"          : les 134 essais notés
  fenêtres "pas pour moi"  : essais pieds / langue -> toute commande est une ACCEPTATION À TORT

Lignes :
  C   contrôle : la configuration L0 du banc 9, rejouée commande par commande
  B0  fenêtre sans détecteur (répond à tout) : borne, aucun refus possible
  F0  fenêtre, seuil de L0, côté lu 1 s après        (information : seul "la fenêtre" change)
  F1  fenêtre, seuil de L0, côté lu au déclenchement (information : seul "le délai" change)
  F2  fenêtre, seuil idéal connu APRÈS COUP, côté immédiat  <- LA LIGNE JUGÉE
  F2+ comme F2 avec le côté lu 1 s après             (information)

Règle figée avant les résultats (décision de l'utilisateur, 2026-12-14) :
  F2 < 60 % de justes à <= 20 % d'acceptation à tort -> banc 10b ; sinon confirmer avec un seuil appris.
F2 n'est PAS un niveau (prototype / partiel) : son seuil est choisi en regardant les réponses.

    python -m experiments.banc_essai_10a                  # les 9 sujets
    python -m experiments.banc_essai_10a --sujets 1       # essai rapide
Entrées : results/banc_09/ (flux9_sujetN.npz + les 2 CSV).  Sorties : results/banc_10/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analyse_flux_banc8 import mesurer
from experiments.banc_essai_7 import GAUCHE_DROITE, TOUS, ic95
from experiments.banc_essai_8 import ATTENTE_COTE, SEUIL_PROTO, periode_notee
from experiments.banc_essai_9 import LIGNES9, chemin as chemin9

# Réglages et critères fixés AVANT les résultats : ne pas les retoucher après coup
OUVERTURE_S = (2.0, 3.0)      # fins de fenêtre EEG acceptées, en s après l'ouverture
LIMITE_ACCEPT = 20.0          # acceptation à tort maximale (%)
BUDGETS = (5, 10, 13, 20, 25, 30, 40, 50, 100)   # pour tracer la courbe de compromis
SENS = (("A->B", "AB"), ("B->A", "BA"))
DOSSIER = Path(__file__).resolve().parents[1] / "results"


# ---------------------------------------------------------------- la fenêtre d'écoute (réutilisé par 10b)
def fenetres(flux, ses):
    """Pour chaque fenêtre notée : numéros de ses décisions (-1 = case vide), classe, ouverture t0."""
    _, essais_gd, essais_pl = periode_notee(flux, ses)
    essais = np.concatenate([essais_gd, essais_pl])
    t0 = ses["t_s"][essais]
    if not np.all(np.diff(flux["u"]) > 0):
        raise RuntimeError("Les décisions ne sont pas dans l'ordre du temps")
    debut = np.searchsorted(flux["u"], t0 + OUVERTURE_S[0] - 1e-6)
    n = np.searchsorted(flux["u"], t0 + OUVERTURE_S[1] + 1e-6) - debut
    if n.min() < 1:
        raise RuntimeError("Une fenêtre d'écoute ne contient aucune décision")
    colonnes = np.arange(n.max())
    idx = np.where(colonnes[None, :] < n[:, None], debut[:, None] + colonnes, -1)
    return idx, ses["classe"][essais], t0


def decalee(i, runs, attente):
    """La décision située `attente` pas plus tard, sans sortir du run."""
    j = i.copy()
    for _ in range(attente):
        suivant = np.minimum(j + 1, len(runs) - 1)
        j = np.where(runs[suivant] == runs[i], suivant, j)
    return j


def scores_fenetres(score, idx):
    return np.where(idx >= 0, score[idx], -np.inf)


def repondre(score, seuil, p_cote, flux, idx, attente):
    """Réponse de chaque fenêtre (-1 rien, 0 gauche, 1 droite) et numéro de la décision lue."""
    au_dessus = scores_fenetres(score, idx) > seuil
    premier = idx[np.arange(len(idx)), au_dessus.argmax(axis=1)]
    lu = decalee(premier, flux["run"], attente)
    return np.where(au_dessus.any(axis=1), (p_cote[lu] > 0.5).astype(int), -1), lu


def mesures(cote, lu, classes, t0, flux):
    main = np.isin(classes, GAUCHE_DROITE)
    vrai = (classes == GAUCHE_DROITE[1]).astype(int)
    bon = main & (cote == vrai)
    m = {
        "juste": 100 * np.mean(cote[main] == vrai[main]),
        "mauvais_cote": 100 * np.mean((cote[main] >= 0) & (cote[main] != vrai[main])),
        "sans_reponse": 100 * np.mean(cote[main] < 0),
        "latence_s": np.median((flux["u"][lu] - t0)[bon]) if bon.any() else np.nan,
    }
    if (~main).any():
        m["acceptation"] = 100 * np.mean(cote[~main] >= 0)
        for c in np.unique(classes[~main]):
            m[f"acceptation_{c}"] = 100 * np.mean(cote[classes == c] >= 0)
    return m


def courbe(score, p_cote, flux, idx, classes, t0, attente):
    """Tous les seuils possibles : liste de (acceptation à tort, justes, seuil)."""
    s = scores_fenetres(score, idx)
    points = []
    for seuil in np.concatenate([[-np.inf], np.unique(s[np.isfinite(s)])]):
        m = mesures(*repondre(score, seuil, p_cote, flux, idx, attente), classes, t0, flux)
        points.append((m["acceptation"], m["juste"], seuil))
    return np.array(points)


def meilleur(points, budget):
    """(acceptation, justes, seuil) du meilleur seuil sous le budget (seuil connu après coup)."""
    ok = points[points[:, 0] <= budget + 1e-9]
    ordre = np.lexsort((ok[:, 0], -ok[:, 1]))     # d'abord le plus de justes, puis le moins d'acceptation
    return ok[ordre[0]]


# ---------------------------------------------------------------- un sujet
def fichiers_banc9(sujets):
    """CSV complet du banc 9 ; à défaut, celui d'un essai partiel sur les mêmes sujets."""
    for liste in (TOUS, sujets):
        res, cmd = chemin9(liste, ""), chemin9(liste, "_commandes")
        if res.exists() and cmd.exists():
            res = pd.read_csv(res, float_precision="round_trip")
            cmd = pd.read_csv(cmd)
            if set(sujets) <= set(res.sujet):
                return res, cmd
    raise FileNotFoundError("CSV du banc 9 introuvables dans results/banc_09/")


def evaluer(sujet, res, cmd):
    lignes, points, controle = [], [], {"commandes": 0, "n_min": 99, "n_max": 0, "n_mains": set()}
    for sens, prefixe in SENS:
        with np.load(DOSSIER / "banc_09" / f"flux9_sujet{sujet}.npz") as z:
            flux = {k: z[f"{prefixe}_{k}"] for k in ("run", "u", "zone", "essai")}
            p_det, p_cote = z[f"{prefixe}_p_det_un"], z[f"{prefixe}_p_cote_un"]
            ses = {"classe": z[f"{prefixe}_classe"], "t_s": z[f"{prefixe}_t_s"]}

        choix = res[(res.sujet == sujet) & (res.sens == sens) & (res.config == LIGNES9["L0"])]
        seuil_l0 = float(choix[choix.mesure == "seuil"].valeur.iloc[0])

        def noter(config, m):
            lignes.extend({"sujet": sujet, "sens": sens, "config": config, "mesure": k, "valeur": float(v)}
                          for k, v in m.items())

        # C : rejouer L0 et comparer au journal du banc 9
        m, evenements = mesurer(p_det, seuil_l0, p_cote, ATTENTE_COTE, flux, ses)
        noter("C", m)
        journal = cmd[(cmd.sujet == sujet) & (cmd.sens == sens) & (cmd.config == LIGNES9["L0"])]
        refait = {(x["run"], round(x["u"], 3), x["issue"], x["cote"], x["essai"]) for x in evenements}
        voulu = {(x.run, round(x.u, 3), x.issue, x.cote, x.essai) for x in journal.itertuples()}
        controle["commandes"] += len(refait ^ voulu)

        idx, classes, t0 = fenetres(flux, ses)
        n = (idx >= 0).sum(axis=1)
        controle["n_min"], controle["n_max"] = min(controle["n_min"], n.min()), max(controle["n_max"], n.max())
        controle["n_mains"].add(int(np.isin(classes, GAUCHE_DROITE).sum()))

        def ligne(config, seuil, attente):
            noter(config, mesures(*repondre(p_det, seuil, p_cote, flux, idx, attente), classes, t0, flux))

        ligne("B0", -np.inf, 0)
        ligne("F0", seuil_l0, ATTENTE_COTE)
        ligne("F1", seuil_l0, 0)
        for config, attente, lecture in (("F2", 0, "immédiat"), ("F2+", ATTENTE_COTE, "+1 s")):
            pts = courbe(p_det, p_cote, flux, idx, classes, t0, attente)
            ligne(config, meilleur(pts, LIMITE_ACCEPT)[2], attente)
            for budget in BUDGETS:
                acc, juste, seuil = meilleur(pts, budget)
                points.append({"sujet": sujet, "sens": sens, "lecture": lecture, "budget": budget,
                               "juste": juste, "acceptation": acc, "seuil": seuil})
    return lignes, points, controle


# ---------------------------------------------------------------- tableaux et verdict
TITRES = {"C": "C   L0 du banc 9 (tout le flux)", "B0": "B0  fenêtre sans détecteur",
          "F0": "F0  fenêtre, seuil L0, +1 s", "F1": "F1  fenêtre, seuil L0",
          "F2": "F2  fenêtre, seuil idéal (JUGÉE)", "F2+": "F2+ fenêtre, seuil idéal, +1 s"}


def rapport(df, pts, controles, res9):
    sujets = sorted(df.sujet.unique())

    def ps(config, mesure):
        d = df[(df.config == config) & (df.mesure == mesure)]
        return d.groupby("sujet")["valeur"].mean()

    def ok(condition):
        return "OK" if condition else "ÉCHEC"

    def ecart(a, b):
        e = (ps(a, "juste") - ps(b, "juste")).to_numpy()
        texte = f"{e.mean():+.1f}"
        if len(e) > 1:
            bas, haut = ic95(e)
            texte += f" [{bas:+.1f} ; {haut:+.1f}]"
        return texte + f", {(e > 0).sum()}/{len(e)} en hausse"

    def ref9(mesure):
        d = res9[(res9.config == LIGNES9["L0"]) & (res9.mesure == mesure) & res9.sujet.isin(sujets)]
        return d.groupby("sujet")["valeur"].mean()

    print("\n=== 0. CONTRÔLES (à vérifier AVANT d'interpréter) ===")
    diff = sum(c["commandes"] for c in controles)
    print(f"  Commandes de L0 différentes du journal du banc 9 : {diff} [0] {ok(diff == 0)}")
    j = (ps("C", "juste") - ref9("juste")).abs().max()
    fa = (ps("C", "fa_repos_min") - ref9("fa_repos_min")).abs().max()
    print(f"  L0 rejouée, plus gros écart par sujet : justes {j:.2f} pt [<= 0,15], fausses/min {fa:.3f} "
          f"[<= 0,02] {ok(j <= 0.15 and fa <= 0.02)}")
    n_min, n_max = min(c["n_min"] for c in controles), max(c["n_max"] for c in controles)
    mains = set().union(*[c["n_mains"] for c in controles])
    print(f"  Décisions par fenêtre d'écoute : {n_min} à {n_max} [2 à 3] {ok(n_min >= 2 and n_max <= 3)}")
    print(f"  Fenêtres \"main\" par session : {sorted(mains)} [134] {ok(mains == {134})}")

    print("\n=== 1. RÉSULTATS (moyenne des sujets) ===\n")
    col = [("juste", "justes %"), ("mauvais_cote", "mauvais côté %"), ("sans_reponse", "sans réponse %"),
           ("acceptation", "acceptation à tort %"), ("latence_s", "délai s")]
    lignes = ["B0", "F0", "F1", "F2", "F2+"]
    t = pd.DataFrame({titre: [ps(l, m).mean() for l in lignes] for m, titre in col},
                     index=[TITRES[l] for l in lignes])
    t["hasard %"] = (t["justes %"] + t["mauvais côté %"]) / 2
    print(t.round(1).to_string())
    print(f"  Pour mémoire, C (L0, tout le flux) : {ps('C', 'juste').mean():.1f} % de justes "
          "(définition différente : ne pas comparer comme un progrès)")
    print("  acceptation à tort : part des fenêtres pieds/langue où une commande part quand même")
    print("  hasard             : justes attendues avec un côté tiré à pile ou face")

    print("\n=== 2. ÉCARTS SUR LES JUSTES (appariés par sujet, IC95) ===\n")
    print(f"  F1 - F0  lire le côté tout de suite (même seuil)  : {ecart('F1', 'F0')}")
    print(f"  F2 - F1  changer de seuil (idéal, après coup)     : {ecart('F2', 'F1')}")
    print(f"  F2+ - F2 attendre 1 s, à acceptation égale (info) : {ecart('F2+', 'F2')}")

    print("\n=== 3. COURBE DE COMPROMIS : justes % selon l'acceptation à tort permise (après coup) ===\n")
    c = pts.groupby(["lecture", "budget", "sujet"]).juste.mean().groupby(["lecture", "budget"]).mean()
    c = c.unstack().loc[["immédiat", "+1 s"]]
    c.columns = [f"<={b}%" for b in c.columns]
    print(c.round(1).to_string())

    print("\n=== 4. PAR SUJET (ligne F2) ===\n")
    t = pd.DataFrame({"justes %": ps("F2", "juste"), "acceptation %": ps("F2", "acceptation"),
                      "pieds %": ps("F2", "acceptation_feet"), "langue %": ps("F2", "acceptation_tongue"),
                      "sans détecteur, justes %": ps("B0", "juste")}).T
    t.columns = [f"S{s}" for s in t.columns]
    print(t.round(1).to_string())

    print("\n=== VERDICT 10a (règle figée) ===")
    if sujets != TOUS:
        print("  (essai partiel : verdict donné pour information seulement)")
    juste, acc = ps("F2", "juste").mean(), ps("F2", "acceptation").mean()
    print(f"  F2 : {juste:.1f} % de justes à {acc:.1f} % d'acceptation à tort (limite {LIMITE_ACCEPT:.0f} %)")
    if juste < SEUIL_PROTO:
        print("  -> sous 60 % même avec le seuil idéal : lancer le banc 10b")
    else:
        print("  -> 60 % atteint avec un seuil idéal seulement : à confirmer avec un seuil appris "
              "(ligne D0 du banc 10b)")


def chemin(sujets, suffixe):
    base = f"resultats_banc_essai_test10a{suffixe}"
    if sorted(set(sujets)) != TOUS:
        base += "_partiel_sujets" + "-".join(map(str, sujets))
    return DOSSIER / "banc_10" / f"{base}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sujets", type=int, nargs="+", default=TOUS)
    args = parser.parse_args()
    res, cmd = fichiers_banc9(args.sujets)
    sortie, sortie_courbe = chemin(args.sujets, ""), chemin(args.sujets, "_courbe")
    sortie.parent.mkdir(parents=True, exist_ok=True)

    lignes, points, controles = [], [], []
    for sujet in args.sujets:
        l, p, c = evaluer(sujet, res, cmd)
        lignes += l
        points += p
        controles.append(c)
        print(f"Sujet {sujet} relu")
    df, pts = pd.DataFrame(lignes), pd.DataFrame(points)
    df.to_csv(sortie, index=False)
    pts.to_csv(sortie_courbe, index=False)
    rapport(df, pts, controles, res)
    print(f"\nFichiers sauvegardés : {sortie}\n                       {sortie_courbe}")


if __name__ == "__main__":
    main()
