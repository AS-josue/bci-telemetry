"""
analyse_flux_banc8.py  --  ETAPE 9a : BIEN MESURER le banc 8, sans rien réentraîner.

Entrées (dans results/banc_08/) : flux_sujet1..9.npz + les deux CSV du banc 8.
    python -m experiments.analyse_flux_banc8
Sortie : results/banc_08/analyse_flux_banc8.csv

Les npz ne contiennent ni les classes gauche/droite ni les instants des indices :
  - les classes sont relues dans le journal des commandes (juste = côté donné ; mauvais côté = l'autre) ;
  - l'indice est placé juste avant la première décision de chaque essai (à 0,5 s près).
  - un essai jamais commandé a une classe inconnue : les courbes l'encadrent (tout faux / tout juste),
    le côté au fil de l'essai l'ignore, le hasard la tire au sort.
La section 0 vérifie que cette reconstruction redonne le banc 8 commande par commande.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.banc_essai_7 import GAUCHE_DROITE, N_CALIB, TOUS, ic95
from experiments.banc_essai_8 import (
    ATTENTE_COTE, LIGNES, PAS_S, declencher, lisser, noter_commandes, periode_notee,
)

DOSSIER = Path(__file__).resolve().parents[1] / "results" / "banc_08"
SENS = (("A->B", "AB"), ("B->A", "BA"))
N_DECALAGES = 2000


def charger(sujet, prefixe):
    with np.load(DOSSIER / f"flux_sujet{sujet}.npz") as z:
        return {k: z[f"{prefixe}_{k}"] for k in
                ("run", "u", "zone", "essai", "p_droite", "p_base", "p_riche")}


def reconstruire(flux, journal):
    """Recrée ce que la notation attend : classe et instant d'indice de chacun des 288 essais."""
    n_essais = int(flux["essai"].max()) + 1
    classe = np.full(n_essais, "feet", dtype=object)
    t_s, connu = np.zeros(n_essais), np.zeros(n_essais, bool)
    verite, contradictions = {}, 0
    for c in journal.itertuples():
        if c.issue in ("juste", "mauvais_cote"):
            v = c.cote if c.issue == "juste" else [x for x in GAUCHE_DROITE if x != c.cote][0]
            contradictions += verite.setdefault(c.essai, v) != v
    # les tout premiers essais n'ont aucune décision (20 s de signal nécessaires) : combien sont des mains ?
    sans = [e for e in range(n_essais) if not (flux["essai"] == e).any()]
    manquants = 144 - len(np.unique(flux["essai"][flux["zone"] == "mains"]))
    for rang, e in enumerate(sans):
        classe[e] = "left_hand" if rang < manquants else "feet"
        t_s[e], connu[e] = float(e), True
    for e in range(n_essais):
        if e in sans:
            continue
        ici = (flux["essai"] == e) & np.isin(flux["zone"], ("mains", "autre"))
        t_s[e] = flux["u"][ici].min() - PAS_S / 2
        if flux["zone"][ici][0] == "mains":
            connu[e] = e in verite
            classe[e] = verite.get(e, "left_hand")
        else:
            connu[e] = True
    return {"classe": classe.astype(str), "t_s": t_s}, connu, contradictions


def mesurer(score, seuil, p_cote, attente, flux, ses):
    tirs, comptable = declencher(score, seuil, flux["run"], flux["u"], flux["zone"])
    m, journal = noter_commandes(tirs, comptable, p_cote, attente, flux, flux["zone"], flux["essai"], ses)
    m = {k: v[0] for k, v in m.items()}
    minutes = periode_notee(flux, ses)[0].sum() * PAS_S / 60
    total = sum(m[f"n_{k}"] for k in ("juste", "mauvais_cote", "doublon", "autre", "repos", "traine"))
    m["non_voulues_min"] = (total - m["n_juste"]) / minutes
    m["detection"] = m["juste"] + m["mauvais_cote"]
    return m, journal


def hasard_decalage(journal, flux, ses, rng):
    """Même nombre de commandes, mêmes côtés, mais toutes décalées dans le temps au hasard."""
    periode, essais_gd, _ = periode_notee(flux, ses)
    idx = np.flatnonzero(periode)
    rang = {(int(flux["run"][i]), round(float(flux["u"][i]), 3)): k for k, i in enumerate(idx)}
    pos = np.array([rang[(c["run"], round(c["u"], 3))] for c in journal], dtype=int)
    cote = np.array([c["cote"] for c in journal])
    note = np.zeros(len(ses["classe"]), bool)
    note[essais_gd] = True
    essai = flux["essai"][idx]
    cible = (flux["zone"][idx] == "mains") & note[np.clip(essai, 0, None)]
    justes = np.zeros(N_DECALAGES)
    for n, decalage in enumerate(rng.integers(32, len(idx) - 32, N_DECALAGES)):   # au moins 16 s
        p = (pos + decalage) % len(idx)
        ordre = np.argsort(p)
        p, c = p[ordre], cote[ordre]
        garde = cible[p]
        e, premier = np.unique(essai[p][garde], return_index=True)
        justes[n] = 100 * np.sum(ses["classe"][e] == c[garde][premier]) / len(essais_gd)
    return justes


def courbe(score, p_cote, flux, ses, connu):
    """Tous les seuils : commandes non voulues/min et justes %. Les essais de classe inconnue comptent
    pour 0 (borne basse), 0,5 (valeur retenue) ou 1 (borne haute) commande juste."""
    periode, essais_gd, _ = periode_notee(flux, ses)
    minutes = periode.sum() * PAS_S / 60
    points, inconnus = {0.0: [], 0.5: [], 1.0: []}, 0
    for seuil in np.unique(np.quantile(score[periode], np.linspace(0.0, 1.0, 201))):
        _, journal = mesurer(score, seuil, p_cote, ATTENTE_COTE, flux, ses)
        sur = sum(c["issue"] == "juste" and bool(connu[c["essai"]]) for c in journal)
        flou = sum(c["issue"] in ("juste", "mauvais_cote") and not connu[c["essai"]] for c in journal)
        inconnus = max(inconnus, flou)
        for part, liste in points.items():
            justes = sur + part * flou
            liste.append(((len(journal) - justes) / minutes, 100 * justes / len(essais_gd)))
    return {k: np.array(v) for k, v in points.items()}, inconnus


def instants(flux, ses, connu, periode):
    """Selon le temps écoulé depuis l'indice : côté juste, et séparation détecteur / repos (AUC)."""
    _, essais_gd, _ = periode_notee(flux, ses)
    premiers = np.searchsorted(flux["u"], ses["t_s"][essais_gd] + 1e-6)
    repos = (flux["zone"] == "repos") & periode
    lignes = []
    for k in range(1, 13):
        i = premiers + k - 1
        bon = i < len(flux["u"])
        i, e, depart = i[bon], essais_gd[bon], premiers[bon]
        meme_run = flux["run"][i] == flux["run"][depart]
        i, e = i[meme_run], e[meme_run]
        dit = np.where(flux["p_droite"][i] > 0.5, "right_hand", "left_hand")
        y = np.repeat([0, 1], [repos.sum(), len(i)])
        lignes.append({
            "t": k * PAS_S,
            "cote": 100 * np.mean(dit[connu[e]] == ses["classe"][e][connu[e]]),
            "auc_base": 100 * roc_auc_score(y, np.r_[flux["p_base"][repos], flux["p_base"][i]]),
            "auc_riche": 100 * roc_auc_score(y, np.r_[flux["p_riche"][repos], flux["p_riche"][i]]),
        })
    return lignes


def texte_ecart(a, b):
    e = (a - b).to_numpy()
    bas, haut = ic95(e)
    return f"{e.mean():+.1f} [{bas:+.1f} ; {haut:+.1f}], {(e > 0).sum()}/{len(e)} en hausse"


def main():
    res = pd.read_csv(DOSSIER / "resultats_banc_essai_test8.csv")
    cmd = pd.read_csv(DOSSIER / "resultats_banc_essai_test8_commandes.csv")
    rng = np.random.default_rng(0)
    lignes, courbes, temps = [], [], []
    ecarts_journal, contradictions, inconnus_courbe, n_inconnus = 0, 0, 0, 0

    for sujet in TOUS:
        for sens, prefixe in SENS:
            flux = charger(sujet, prefixe)
            journal = cmd[(cmd.sujet == sujet) & (cmd.sens == sens)]
            ses, connu, c = reconstruire(flux, journal)
            ses["classe"][~connu] = rng.choice(GAUCHE_DROITE, int((~connu).sum()))
            contradictions += c
            n_inconnus += int((~connu).sum())

            def noter(config, m):
                lignes.append(dict(sujet=sujet, sens=sens, config=config, **m))

            # 0. rejouer le banc 8 avec ses seuils et comparer commande par commande
            seuils = res[(res.sujet == sujet) & (res.sens == sens) & (res.mesure == "seuil")]
            seuils = dict(zip(seuils.ligne, seuils.valeur))
            regles = {}
            for nom, r in LIGNES.items():
                score = lisser(flux[f"p_{r['detecteur']}"], flux["run"], r["lissage"])
                p_cote = lisser(flux["p_droite"], flux["run"], r["lissage"])
                regles[nom] = (score, seuils[nom], p_cote, r["attente"])
            # R1d : la configuration retenue par les critères (R1 + côté différé), jamais mesurée
            regles["R1d"] = (flux["p_base"], seuils["R1"], flux["p_droite"], ATTENTE_COTE)

            for nom, regle in regles.items():
                m, evenements = mesurer(*regle, flux, ses)
                noter(nom, m)
                if nom != "R1d":
                    refait = {(x["run"], round(x["u"], 3), x["issue"], x["cote"], x["essai"])
                              for x in evenements}
                    voulu = {(x.run, round(x.u, 3), x.issue, x.cote, x.essai)
                             for x in journal[journal.ligne == nom].itertuples()}
                    ecarts_journal += len(refait ^ voulu)
                if nom != "R0":
                    h = hasard_decalage(evenements, flux, ses, rng)
                    lignes[-1]["hasard"] = h.mean()
                    lignes[-1]["p_hasard"] = (1 + np.sum(h >= m["juste"])) / (1 + len(h))

            # courbes de compromis (diagnostic : le seuil idéal est connu après coup)
            for det in ("base", "riche"):
                for k in (1, 3):
                    points, inc = courbe(lisser(flux[f"p_{det}"], flux["run"], k), flux["p_droite"],
                                         flux, ses, connu)
                    inconnus_courbe = max(inconnus_courbe, inc)
                    d = {"sujet": sujet, "sens": sens, "config": f"{det}, lissage {k}"}
                    for budget in (1, 2, 3, 5):
                        for part, suffixe in ((0.5, ""), (0.0, "_bas"), (1.0, "_haut")):
                            pts = points[part]
                            d[f"b{budget}{suffixe}"] = pts[pts[:, 0] <= budget, 1].max(initial=0.0)
                    pts = points[0.5]
                    assez = pts[pts[:, 1] >= 60, 0]
                    d["prix_60"] = assez.min() if len(assez) else np.nan
                    courbes.append(d)

            periode = periode_notee(flux, ses)[0]
            temps += [dict(sujet=sujet, sens=sens, **x) for x in instants(flux, ses, connu, periode)]

    d = pd.DataFrame(lignes)
    d.to_csv(DOSSIER / "analyse_flux_banc8.csv", index=False)
    ps = d.groupby(["config", "sujet"]).mean(numeric_only=True)

    print("\n=== 0. CONTRÔLES ===")
    print(f"  Commandes de R0 à R4 différentes du journal du banc 8 : {ecarts_journal} [0]")
    print(f"  Contradictions entre étiquettes reconstruites : {contradictions} [0]")
    print(f"  Essais mains jamais commandés (classe inconnue) : {n_inconnus} sur {9 * 2 * 144} ; "
          f"au plus {inconnus_courbe} touché(s) par un seuil des courbes")

    print("\n=== 1. LA CONFIGURATION RETENUE (R1d = R1 + côté différé) ===\n")
    col = ["juste", "mauvais_cote", "detection", "fa_repos_min", "non_voulues_min", "autres_touches",
           "fiabilite", "latence_s", "hasard"]
    ordre = ["R1", "R1d", "R2", "R3", "R4"]
    print(pd.DataFrame({c: [ps.loc[n][c].mean() for n in ordre] for c in col}, index=ordre)
          .round(2).to_string())
    for c in ("juste", "fiabilite", "non_voulues_min"):
        print(f"  R1d - R1  {c:<16}: {texte_ecart(ps.loc['R1d'][c], ps.loc['R1'][c])}")
    print(f"  R4 - R1d  juste           : {texte_ecart(ps.loc['R4'].juste, ps.loc['R1d'].juste)}")
    print("\n  Par sujet (R1d)")
    t = ps.loc["R1d"][["juste", "detection", "fa_repos_min", "non_voulues_min", "hasard"]].T
    t.columns = [f"S{s}" for s in t.columns]
    print(t.round(1).to_string())
    sig = d[d.config == "R1d"].groupby("sujet").p_hasard.max()
    print("  p-valeur la MOINS bonne des 2 sens, par sujet (< 0,05 = mieux que le hasard) :",
          ", ".join(f"S{s} {p:.3f}" for s, p in sig.items()))

    c = pd.DataFrame(courbes)
    pc = c.groupby(["config", "sujet"]).mean(numeric_only=True)
    noms = sorted(c.config.unique())
    print("\n=== 2. COMPROMIS : meilleur % de justes sous un budget de commandes non voulues/min ===")
    print("    (seuil idéal connu après coup : optimiste, sert à comparer, pas à choisir un seuil)\n")
    print(pd.DataFrame({f"<= {b}/min": [pc.loc[n][f"b{b}"].mean() for n in noms] for b in (1, 2, 3, 5)},
                       index=noms).round(1).to_string())
    flou = {b: max((pc.loc[n][f"b{b}_haut"] - pc.loc[n][f"b{b}_bas"]).mean() for n in noms) for b in (1, 2, 3, 5)}
    print("  Largeur maximale de l'incertitude due aux classes inconnues (pts) :",
          ", ".join(f"<= {b}/min : {v:.1f}" for b, v in flou.items()))
    ref = pc.loc["base, lissage 1"].b2
    for n in noms:
        if n != "base, lissage 1":
            print(f"  à 2/min, {n} - base sans lissage : {texte_ecart(pc.loc[n].b2, ref)}")
    prix = c[c.config == "base, lissage 1"].prix_60
    print(f"  Atteindre 60 % de justes (base) : possible dans {prix.notna().sum()} cas sur 18 ; "
          f"prix médian dans ces cas : {prix.median():.1f} non voulues/min")

    h = pd.DataFrame(temps).groupby(["t", "sujet"])[["cote", "auc_base", "auc_riche"]].mean()
    h = h.groupby("t").mean()
    print("\n=== 3. AU FIL DE L'ESSAI (fin de fenêtre, s après l'indice, à 0,5 s près) ===")
    print("    cote = gauche/droite juste (%) ; auc = séparation essai mains / repos (50 = hasard)\n")
    print(h.round(1).T.to_string())


if __name__ == "__main__":
    main()
