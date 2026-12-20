"""
bench_utils.py  --  BRIQUES COMMUNES des bancs d'essai 7 à 12 (refactor iso-fonctionnel, voir STATE.md §5).

Les bancs 7 à 12 restent INTACTS (ce sont les preuves des verdicts figés). Ce module reprend à l'identique les
fonctions qu'ils se réimportent en chaîne (7 -> 8 -> 9 -> 10a -> 10b -> 11 -> 12), avec UNE seule différence :
tout ce qui était écrit en dur (fréquence cible, bande, durées, noms de classes, instants) vit dans une fiche de
réglages `Reglages`, dont les valeurs par défaut sont EXACTEMENT celles des bancs archivés. Aucun algorithme ni
paramètre ne change. Les fonctions prennent `cfg=REGLAGES` en dernier argument (sauf celles qui n'en ont pas besoin).

Agnostique au nombre de canaux (aucune brique ne suppose 22 canaux : seules les formes des tableaux comptent) et à
la fréquence d'échantillonnage (la fréquence propre à chaque run, `run["sf"]`, est lue dans la session ; la fréquence
CIBLE du rééchantillonnage est `cfg.fs_cible`, 128 Hz par défaut). Les noms de classes sont des réglages.

Jeux à 2 classes SANS pensée à refuser (BCI IV jeu 1) : `pieds_langue=()`. `preparer_session` ne réclame alors plus d'essais
pieds/langue (tableaux vides) et le détecteur « riche » apprend « rien » = repos seul. Aucun effet quand `pieds_langue` est
non vide : la parité avec les archives est inchangée (contrôlé par `verifier_bench_utils --autotest`).

Contrat de session `ses` (celui que produit `charger_continu` du banc 7, à produire aussi pour un autre jeu) :
    ses["runs"]   liste de dicts {"sf": fréquence (Hz), "debut_s": début du run (s, cumulatif), "causal": (canaux, échantillons),
                  "non_causal": idem (non utilisé ici)} ; "causal" = signal filtré avec un filtre causal
    ses["run"]    numéro de run de chaque essai ; ses["ech"] : échantillon de l'indice dans son run
    ses["t_s"]    instant de l'indice (s, cumulatif) ; ses["classe"] : nom de la classe de chaque essai
Contrat de flux (`flux_decisions`) : {"run", "u" (instant de fin), "brut" (covariances), "cov" (recentrées)}.

CE QUI N'EST PAS ICI (reste dans les bancs, car propre à 2a ou à un banc précis) :
  lecture des données et des .mat de 2a (`charger_continu`, `reperes`, `lire_runs_mat`, `lire_repos`, `structure`,
  `physio_run`) ; `preparer` du banc 7 (compare au chargeur officiel de 2a : ici `preparer_session` en reprend le calcul
  sans cette comparaison) ; `noter_commandes`, `mesurer`, `hasard_decalage` (banc 8 / `analyse_flux_banc8.py`) ;
  la validation croisée du banc 12 (tranches, bande de garde : piste close) ; tous les `rapport`, `evaluer`, `main`.

Vérification : `python -m experiments.verifier_bench_utils --autotest` puis `--sujets 1` (écart < 1e-9 avec les archives).
"""
from dataclasses import dataclass
from fractions import Fraction

import mne
import numpy as np
import pandas as pd
from pyriemann.tangentspace import TangentSpace
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.riemann_utils import apply_euclidean_alignment, compute_reference_matrix, estimate_covariances


# ---------------------------------------------------------------- la fiche de réglages
@dataclass(frozen=True)
class Reglages:
    """Valeurs par défaut = celles des bancs 7 à 12 (BNCI2014_001). Changer une valeur = changer le protocole."""
    # signal
    bande: tuple = (8.0, 32.0)             # Hz, passe-bande (banc 7 : BANDE)
    fs_cible: int = 128                    # Hz, fréquence après rééchantillonnage (banc 7 : FS)
    # fenêtres, flux, recentrage
    duree_s: float = 2.0                   # durée d'une fenêtre (banc 7 : DUREE_S)
    pas_s: float = 0.5                     # une décision toutes les 0,5 s (banc 8 : PAS_S)
    pas_flux_s: float = 2.0                # pas des fenêtres du flux de référence (banc 7 : PAS_FLUX_S)
    maj_ref_s: float = 10.0                # la référence de recentrage est rafraîchie toutes les 10 s (banc 8 : MAJ_REF_S)
    memoire_s: float = 480.0               # mémoire du recentrage sur le flux : 8 min (banc 7 : MEMOIRE_S)
    min_flux: int = 10                     # pas de décision avant 10 fenêtres de flux connues (banc 8 : MIN_FLUX)
    fenetre_essais: int = 30               # recentrage glissant sur les 30 derniers essais (banc 7 : FENETRE_ESSAIS)
    n_calib: int = 10                      # essais gauche/droite qui amorcent, jamais notés (banc 7 : N_CALIB)
    t_ref: float = 2.5                     # la fenêtre standard finit 2,5 s après l'indice (banc 7 : T_REF)
    t_avant: float = 0.0                   # instant de fin « avant l'indice » (banc 8 : prep["t"][0.0])
    instants: tuple = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)   # fins de fenêtre calculées (banc 7 : INSTANTS)
    marge_note_s: float = 2.0              # la période notée commence 2 s avant le 11e essai (banc 8 : « - 2.0 »)
    # règle de déclenchement (L0)
    imagerie_s: float = 4.0                # la consigne d'imagerie dure 4 s (banc 8 : IMAGERIE_S)
    refractaire_s: float = 4.0             # délai minimal entre deux commandes (banc 8 : REFRACTAIRE_S)
    cible_fa: float = 1.0                  # fausses commandes/min visées pour le seuil du banc 8 (CIBLE_FA)
    # fenêtre d'écoute
    ouverture_s: tuple = (2.0, 3.0)        # fins de fenêtre EEG acceptées après l'ouverture (banc 10a : OUVERTURE_S)
    # vrai repos
    saut_s: float = 2.0                    # secondes ignorées au début d'un run de repos (banc 11 : SAUT_S)
    n_par_bloc: int = 3                    # décisions par fenêtre d'écoute simulée (banc 11 : N_PAR_BLOC)
    pas_bloc: int = 6                      # décisions entre deux débuts de bloc (banc 11 : PAS_BLOC)
    # seuils appris
    cible_seuil: float = 15.0              # acceptation visée en apprenant le seuil, % (banc 10b : CIBLE_SEUIL)
    cible_flux: float = 1.0                # fausses/min visées pour le seuil de flux libre (banc 12 : CIBLE_FLUX)
    # classes (noms des classes dans ses["classe"])
    gauche_droite: tuple = ("left_hand", "right_hand")   # (classe 0, classe 1) du côté (banc 7 : GAUCHE_DROITE)
    pieds_langue: tuple = ("feet", "tongue")              # pensées à refuser (banc 7 : PIEDS_LANGUE) ; () = jeu SANS distraction (BCI IV jeu 1)

    @property
    def traine_s(self):
        """Juste après l'imagerie, la fenêtre contient encore de l'imagerie (banc 8 : TRAINE_S = DUREE_S)."""
        return self.duree_s


REGLAGES = Reglages()
BUDGETS = (5, 10, 13, 20, 25, 30, 40, 50, 100)   # courbe de compromis (banc 10a)
SENS = (("A->B", "AB"), ("B->A", "BA"))           # les deux sens du test croisé (banc 10a)


# ---------------------------------------------------------------- statistique
def ic95(ecarts):
    """Fourchette plausible de la moyenne (tirage des sujets au sort, graine fixe). Banc 7, à l'identique."""
    rng = np.random.default_rng(0)
    moyennes = ecarts[rng.integers(0, len(ecarts), (100_000, len(ecarts)))].mean(axis=1)
    return np.percentile(moyennes, [2.5, 97.5])


# ---------------------------------------------------------------- signal
def filtrer(x, sf, causal, cfg=REGLAGES):
    """Butterworth d'ordre 4 (même filtre que MOABB). causal=True : n'utilise que le passé."""
    return mne.filter.filter_data(
        x.copy(), sf, *cfg.bande, method="iir", phase="forward" if causal else "zero", verbose=False
    )


def reechantillonner(segments, sf, cfg=REGLAGES):
    """Passe à `cfg.fs_cible`, fenêtre par fenêtre : rien en dehors de la fenêtre n'est utilisé."""
    r = Fraction(cfg.fs_cible, int(round(sf)))
    return resample_poly(segments, r.numerator, r.denominator, axis=-1, padtype="line")


def segments_essais(ses, idx, debut_rel_s, duree_s, filtre, cfg=REGLAGES):
    """Morceaux de signal commençant debut_rel_s secondes après l'indice de chaque essai."""
    morceaux = []
    for i in idx:
        run = ses["runs"][ses["run"][i]]
        n = int(round(duree_s * run["sf"]))
        d = ses["ech"][i] + int(round(debut_rel_s * run["sf"]))
        if d < 0 or d + n > run[filtre].shape[1]:
            raise ValueError("Fenêtre en dehors du run")
        morceaux.append(run[filtre][:, d:d + n])
    return reechantillonner(np.stack(morceaux), ses["runs"][0]["sf"], cfg)


def cov_essais(ses, idx, t, filtre="causal", cfg=REGLAGES):
    """Covariances des fenêtres de `cfg.duree_s` qui SE TERMINENT t secondes après l'indice."""
    return estimate_covariances(segments_essais(ses, idx, t - cfg.duree_s, cfg.duree_s, filtre, cfg))


def cov_flux(ses, cfg=REGLAGES):
    """Covariances de fenêtres couvrant TOUT l'enregistrement, et leur instant de fin."""
    covs, fins = [], []
    for run in ses["runs"]:
        sf = run["sf"]
        n, pas = int(round(cfg.duree_s * sf)), int(round(cfg.pas_flux_s * sf))
        debuts = np.arange(0, run["causal"].shape[1] - n + 1, pas)
        seg = np.stack([run["causal"][:, d:d + n] for d in debuts])
        covs.append(estimate_covariances(reechantillonner(seg, sf, cfg)))
        fins.append(run["debut_s"] + (debuts + n) / sf)
    return np.concatenate(covs), np.concatenate(fins)


# ---------------------------------------------------------------- recentrage et modèles
def recentrer(c):
    return apply_euclidean_alignment(c, compute_reference_matrix(c))


def recentrage_glissant(c, fenetre=None, cfg=REGLAGES):
    """Méthode gelée : référence = les `fenetre` derniers ESSAIS (30 par défaut)."""
    fenetre = cfg.fenetre_essais if fenetre is None else fenetre
    sortie = []
    for t in range(cfg.n_calib, len(c)):
        ref = compute_reference_matrix(c[max(0, t - fenetre + 1):t + 1])
        sortie.append(apply_euclidean_alignment(c[t:t + 1], ref)[0])
    return np.array(sortie)


def references_flux(covs, fins, instants, cfg=REGLAGES):
    """Une référence par instant : moyenne du flux des `memoire_s` dernières secondes, passé uniquement."""
    refs = []
    for t in instants:
        garde = (fins <= t + 1e-6) & (fins > t - cfg.memoire_s)
        refs.append(compute_reference_matrix(covs[garde]))
    return np.array(refs)


def recentrer_chacun(c, refs):
    return np.array([apply_euclidean_alignment(c[i:i + 1], refs[i])[0] for i in range(len(c))])


def modele(c, y):
    """Côté (gauche/droite) : Tangent Space + régression logistique, C = 1 (méthode gelée)."""
    return make_pipeline(
        TangentSpace(metric="riemann"), LogisticRegression(C=1.0, max_iter=2000)
    ).fit(c, y)


def detecteur(c, y):
    """Détecteur repos/action : « balanced » = les deux classes pèsent autant, même si « rien » a plus d'exemples."""
    return make_pipeline(
        TangentSpace(metric="riemann"),
        LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
    ).fit(c, y)


# ---------------------------------------------------------------- préparation d'une session
def covariances_vides(covs):
    """Zéro covariance, de la même taille que celles de `covs` : jeu SANS pensée à refuser (`pieds_langue` vide)."""
    return np.zeros((0, *covs.shape[1:]))


def preparer_session(ses, cfg=REGLAGES):
    """Ce que les bancs 8 à 12 lisent dans `preparer` (banc 7), SANS la comparaison au chargeur officiel de 2a.

    Retourne y, t (covariances aux instants `cfg.instants`), pl, flux, ref_tout, refs_gd, refs_pl, à l'identique du
    banc 7. Seul ajout : des erreurs explicites quand il manque des essais (le banc 7 plantait dans un np.stack).
    """
    gd = np.flatnonzero(np.isin(ses["classe"], cfg.gauche_droite))
    if len(gd) <= cfg.n_calib:
        raise ValueError(f"{len(gd)} essais {cfg.gauche_droite}, il en faut plus de {cfg.n_calib} (amorçage non noté)")
    pl = np.flatnonzero(np.isin(ses["classe"], cfg.pieds_langue))
    pl = pl[ses["t_s"][pl] > ses["t_s"][gd[cfg.n_calib]]]
    if not len(pl) and len(cfg.pieds_langue):
        raise ValueError(f"Aucun essai {cfg.pieds_langue} après le {cfg.n_calib + 1}e essai {cfg.gauche_droite}")
    covs_f, fins_f = cov_flux(ses, cfg)
    return {
        "y": ses["classe"][gd],
        "t": {t: cov_essais(ses, gd, t, cfg=cfg) for t in cfg.instants},
        "pl": cov_essais(ses, pl, cfg.t_ref, cfg=cfg) if len(pl) else covariances_vides(covs_f),
        "flux": covs_f,
        "ref_tout": compute_reference_matrix(covs_f),  # pour la session d'entraînement (hors ligne)
        "refs_gd": references_flux(covs_f, fins_f, ses["t_s"][gd[cfg.n_calib:]], cfg),
        "refs_pl": references_flux(covs_f, fins_f, ses["t_s"][pl], cfg) if len(pl) else covariances_vides(covs_f),
    }


# ---------------------------------------------------------------- flux de décisions (banc 8)
def flux_decisions(ses, covs_flux, fins_flux, cfg=REGLAGES):
    """Toutes les décisions d'une session : run, instant de fin u, covariance brute et recentrée.

    La référence utilisée à l'instant u ne contient que du signal terminé avant la fenêtre en cours.
    """
    numeros, instants, covs = [], [], []
    for r, run in enumerate(ses["runs"]):
        sf = run["sf"]
        n, pas = int(round(cfg.duree_s * sf)), int(round(cfg.pas_s * sf))
        fins = np.arange(n, run["causal"].shape[1] + 1, pas)
        seg = np.stack([run["causal"][:, e - n:e] for e in fins])
        covs.append(estimate_covariances(reechantillonner(seg, sf, cfg)))
        instants.append(run["debut_s"] + fins / sf)
        numeros.append(np.full(len(fins), r))
    covs, u, numeros = np.concatenate(covs), np.concatenate(instants), np.concatenate(numeros)

    bloc_ref = np.floor((u - cfg.duree_s + 1e-6) / cfg.maj_ref_s) * cfg.maj_ref_s
    recentrees, valide = np.empty_like(covs), np.zeros(len(u), bool)
    for t in np.unique(bloc_ref):
        garde = (fins_flux <= t + 1e-6) & (fins_flux > t - cfg.memoire_s)
        if garde.sum() < cfg.min_flux:
            continue
        ici = bloc_ref == t
        recentrees[ici] = apply_euclidean_alignment(covs[ici], compute_reference_matrix(covs_flux[garde]))
        valide[ici] = True
    return {"run": numeros[valide], "u": u[valide], "brut": covs[valide], "cov": recentrees[valide]}


def situer(flux, ses, cfg=REGLAGES):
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
            if ecart <= cfg.imagerie_s + 1e-6:
                zone[i] = "mains" if ses["classe"][essais_run[k]] in cfg.gauche_droite else "autre"
                essai[i] = essais_run[k]
            elif ecart <= cfg.imagerie_s + cfg.traine_s + 1e-6:
                zone[i] = "traine"
                essai[i] = essais_run[k]
    return zone, essai


def donnees_detecteurs(prep, ses, flux, zone, cfg=REGLAGES):
    """Exemples d'apprentissage (session d'entraînement) : covariances, 0/1, numéro de run."""
    ref = prep["ref_tout"]
    runs_gd = ses["run"][np.isin(ses["classe"], cfg.gauche_droite)]
    actif = apply_euclidean_alignment(prep["t"][cfg.t_ref], ref)
    avant = apply_euclidean_alignment(prep["t"][cfg.t_avant], ref)
    base = (np.concatenate([avant, actif]), np.repeat([0, 1], len(actif)),
            np.concatenate([runs_gd, runs_gd]))

    pl = np.flatnonzero(np.isin(ses["classe"], cfg.pieds_langue))
    rien = [apply_euclidean_alignment(flux["brut"][zone == "repos"], ref)]
    runs_rien = [flux["run"][zone == "repos"]]
    if len(pl):  # jeu sans pieds/langue (BCI IV jeu 1) : « rien » = repos seul
        rien.append(apply_euclidean_alignment(cov_essais(ses, pl, cfg.t_ref, cfg=cfg), ref))
        runs_rien.append(ses["run"][pl])
    rien, runs_rien = np.concatenate(rien), np.concatenate(runs_rien)
    riche = (np.concatenate([rien, actif]), np.repeat([0, 1], [len(rien), len(actif)]),
             np.concatenate([runs_rien, runs_gd]))
    return {"base": base, "riche": riche}, actif


def scores_hors_pli(donnees, flux):
    """Scores sur la session d'entraînement, chaque run étant noté par un détecteur qui ne l'a pas vu."""
    c, y, runs = donnees
    score = np.zeros(len(flux["u"]))
    for r in np.unique(flux["run"]):
        ici = flux["run"] == r
        m = detecteur(c[runs != r], y[runs != r])
        score[ici] = m.predict_proba(flux["cov"][ici])[:, 1]
    return score


# ---------------------------------------------------------------- règle de déclenchement L0 (banc 8)
def lisser(p, runs, k):
    """Moyenne des k dernières décisions (passé uniquement, remise à zéro à chaque run)."""
    if k == 1:
        return p
    return pd.Series(p).groupby(runs).transform(lambda x: x.rolling(k, min_periods=1).mean()).to_numpy()


def declencher(score, seuil, runs, u, zone, cfg=REGLAGES):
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
            fin_blocage, parti_du_repos = u[i] + cfg.refractaire_s, zone[i] == "repos"
    return tirs, comptable


def fausses_par_minute(tirs, comptable, zone, periode, cfg=REGLAGES):
    repos = (zone == "repos") & periode
    minutes = (comptable & repos).sum() * cfg.pas_s / 60
    return (tirs & repos).sum() / minutes if minutes > 0 else 0.0


def choisir_seuil(score, flux, zone, periode, cfg=REGLAGES):
    """Le seuil le plus bas qui respecte la cible de fausses commandes sur la session d'entraînement."""
    candidats = np.unique(np.quantile(score, np.linspace(0, 1, 401)))[::-1]
    seuil = candidats[0]
    for s in candidats:
        tirs, comptable = declencher(score, s, flux["run"], flux["u"], zone, cfg)
        if fausses_par_minute(tirs, comptable, zone, periode, cfg) > cfg.cible_fa:
            break
        seuil = s
    return seuil


def periode_notee(flux, ses, cfg=REGLAGES):
    """Tout ce qui suit le début du 11e essai gauche/droite (les `n_calib` premiers amorcent)."""
    gd = np.flatnonzero(np.isin(ses["classe"], cfg.gauche_droite))
    pl = np.flatnonzero(np.isin(ses["classe"], cfg.pieds_langue))
    premier = ses["t_s"][gd[cfg.n_calib]]
    return flux["u"] >= premier - cfg.marge_note_s, gd[cfg.n_calib:], pl[ses["t_s"][pl] > premier]


def controle_futur(ses, flux, cfg=REGLAGES, sf_bruit=None):
    """Coupe le signal au milieu d'un run : les décisions déjà prises ne doivent pas bouger (et le filtre causal non plus).

    Le banc 8 testait le filtre à 250,0 Hz en dur ; ici, la fréquence du run (identique pour 2a), ou `sf_bruit`.
    """
    r = len(ses["runs"]) // 2
    run = ses["runs"][r]
    moitie = run["causal"].shape[1] // 2
    tronquee = {"runs": ses["runs"][:r] + [dict(run, causal=run["causal"][:, :moitie])]}
    partiel = flux_decisions(tronquee, *cov_flux(tronquee, cfg), cfg=cfg)
    avant = partiel["cov"][partiel["run"] == r]
    complet = flux["cov"][flux["run"] == r][:len(avant)]
    ecart_decisions = np.abs(complet - avant).max()

    sf = run["sf"] if sf_bruit is None else sf_bruit
    bruit = np.random.default_rng(0).standard_normal((2, 4000))
    ecart_filtre = np.abs(filtrer(bruit[:, :2000], sf, True, cfg) - filtrer(bruit, sf, True, cfg)[:, :2000]).max()
    return float(max(ecart_decisions, ecart_filtre))


# ---------------------------------------------------------------- fenêtre d'écoute (banc 10a)
def fenetres(flux, ses, cfg=REGLAGES):
    """Pour chaque fenêtre notée : numéros de ses décisions (-1 = case vide), classe, ouverture t0."""
    _, essais_gd, essais_pl = periode_notee(flux, ses, cfg)
    essais = np.concatenate([essais_gd, essais_pl])
    t0 = ses["t_s"][essais]
    if not np.all(np.diff(flux["u"]) > 0):
        raise RuntimeError("Les décisions ne sont pas dans l'ordre du temps")
    debut = np.searchsorted(flux["u"], t0 + cfg.ouverture_s[0] - 1e-6)
    n = np.searchsorted(flux["u"], t0 + cfg.ouverture_s[1] + 1e-6) - debut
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


def mesures(cote, lu, classes, t0, flux, cfg=REGLAGES):
    main = np.isin(classes, cfg.gauche_droite)
    vrai = (classes == cfg.gauche_droite[1]).astype(int)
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


def courbe(score, p_cote, flux, idx, classes, t0, attente, cfg=REGLAGES):
    """Tous les seuils possibles : liste de (acceptation à tort, justes, seuil)."""
    s = scores_fenetres(score, idx)
    points = []
    for seuil in np.concatenate([[-np.inf], np.unique(s[np.isfinite(s)])]):
        m = mesures(*repondre(score, seuil, p_cote, flux, idx, attente), classes, t0, flux, cfg)
        points.append((m["acceptation"], m["juste"], seuil))
    return np.array(points)


def meilleur(points, budget):
    """(acceptation, justes, seuil) du meilleur seuil sous le budget (seuil connu après coup)."""
    ok = points[points[:, 0] <= budget + 1e-9]
    ordre = np.lexsort((ok[:, 0], -ok[:, 1]))     # d'abord le plus de justes, puis le moins d'acceptation
    return ok[ordre[0]]


# ---------------------------------------------------------------- seuil appris (banc 10b)
def seuil_appris(score, idx, cible):
    """Le seuil le plus bas laissant passer au plus `cible` % de ces fenêtres."""
    maxima = np.sort(scores_fenetres(score, idx).max(axis=1))[::-1]
    return maxima[int(np.floor(cible / 100 * len(maxima) + 1e-9))]


# ---------------------------------------------------------------- vrai repos (banc 11) et seuils de repos (banc 12)
def decisions_brutes(x_causal, sf, cfg=REGLAGES):
    """Même découpage que flux_decisions (banc 8) : fenêtres toutes les `pas_s` ; covariances brutes."""
    n, pas = int(round(cfg.duree_s * sf)), int(round(cfg.pas_s * sf))
    fins = np.arange(n, x_causal.shape[1] + 1, pas)
    seg = np.stack([x_causal[:, e - n:e] for e in fins])
    return fins / sf, estimate_covariances(reechantillonner(seg, sf, cfg))


def blocs(u, cfg=REGLAGES):
    """Numéros des décisions de chaque fenêtre d'écoute simulée (3 par défaut), sans recouvrement."""
    premiers = np.flatnonzero(u >= cfg.saut_s + cfg.duree_s - 1e-6)
    if not len(premiers):
        return np.zeros((0, cfg.n_par_bloc), int)
    debut = np.arange(premiers[0], len(u) - cfg.n_par_bloc + 1, cfg.pas_bloc)
    return debut[:, None] + np.arange(cfg.n_par_bloc)


def scorer_repos(rep, ref, d0, cfg=REGLAGES):
    """Scores de D0 sur tout le repos d'une session, recentré par `ref`. None si pas de repos.

    `rep` = {condition : {"u": instants de fin, "brut": covariances brutes}} (clés en plus : ignorées).
    """
    if not rep:
        return None
    p, u, run, idx, cond, conds, decalage = [], [], [], [], [], [], 0
    for r, (c, d) in enumerate(rep.items()):
        score = d0.predict_proba(apply_euclidean_alignment(d["brut"], ref))[:, 1]
        b = blocs(d["u"], cfg) + decalage
        p.append(score)
        u.append(d["u"])
        run.append(np.full(len(score), r))
        idx.append(b)
        cond += [c] * len(b)
        conds.append(c)
        decalage += len(score)
    return {"p": np.concatenate(p), "u": np.concatenate(u), "run": np.concatenate(run),
            "idx": np.concatenate(idx), "cond": np.array(cond), "conds": conds}


def maxima_blocs(rs):
    return scores_fenetres(rs["p"], rs["idx"]).max(axis=1)


def acceptation_repos(rs, seuil):
    """% de blocs de repos où une commande sortirait : tout, puis par condition."""
    m = maxima_blocs(rs)
    sortie = {"tout": 100 * np.mean(m > seuil)}
    for c in rs["conds"]:
        sortie[c] = 100 * np.mean(m[rs["cond"] == c] > seuil)
    return sortie


def fausses_min_repos(rs, seuil, cfg=REGLAGES):
    """Fausses commandes par minute en flux libre (règle de L0), tout le repos puis par condition."""
    garde = rs["u"] >= cfg.saut_s + cfg.duree_s - 1e-6
    p, u, run = rs["p"][garde], rs["u"][garde], rs["run"][garde]
    zone = np.full(len(p), "repos", dtype=object)
    tirs, comptable = declencher(p, seuil, run, u, zone, cfg)
    periode = np.ones(len(p), bool)
    sortie = {"tout": fausses_par_minute(tirs, comptable, zone, periode, cfg)}
    for r, c in enumerate(rs["conds"]):
        ici = run == r
        sortie[c] = fausses_par_minute(tirs[ici], comptable[ici], zone[ici], periode[ici], cfg)
    return sortie


def reference_amorcee(ses, covs_f, fins_f, cfg=REGLAGES):
    """Référence du flux au premier essai noté (celle que le jeu aurait alors), figée."""
    gd = np.flatnonzero(np.isin(ses["classe"], cfg.gauche_droite))
    debut_note = ses["t_s"][gd[cfg.n_calib]] - cfg.marge_note_s
    t = np.floor((debut_note - cfg.duree_s + 1e-6) / cfg.maj_ref_s) * cfg.maj_ref_s
    garde = (fins_f <= t + 1e-6) & (fins_f > t - cfg.memoire_s)
    if garde.sum() < cfg.min_flux:
        raise RuntimeError("Référence du premier essai noté : flux trop court")
    return compute_reference_matrix(covs_f[garde]), int(garde.sum())


def courbe_repos(p_det, p_cote, f_test, idx, classes, t0, rs, cfg=REGLAGES):
    """Tous les seuils utiles : (acceptation repos, justes, seuil, acceptation pieds/langue)."""
    m_rep = maxima_blocs(rs)
    s_fen = scores_fenetres(p_det, idx)
    candidats = np.concatenate([[-np.inf], np.unique(np.concatenate([m_rep, s_fen[np.isfinite(s_fen)]]))])
    points = []
    for s in candidats:
        m = mesures(*repondre(p_det, s, p_cote, f_test, idx, 0), classes, t0, f_test, cfg)
        points.append((100 * np.mean(m_rep > s), m["juste"], s, m["acceptation"]))
    return np.array(points)


def seuil_sur_blocs(p, idx, cible=None, cfg=REGLAGES):
    """seuil_appris sur les seules décisions des blocs (les autres peuvent être non notées)."""
    s = p[idx]
    return seuil_appris(s.reshape(-1), np.arange(s.size).reshape(s.shape), cfg.cible_seuil if cible is None else cible)


def seuil_flux(rs, p, cible=None, cfg=REGLAGES):
    """Plus petit seuil dont les fausses commandes par minute (règle L0, flux libre) sur ce repos sont <= cible.
    Seules les décisions notées comptent. Recherche par dichotomie sur les scores observés."""
    cible = cfg.cible_flux if cible is None else cible
    note = np.isfinite(p)
    r = {"p": p[note], "u": rs["u"][note], "run": rs["run"][note], "conds": rs["conds"]}
    cands = np.unique(r["p"])
    cands = np.append(cands, np.nextafter(cands[-1], np.inf))       # au-dessus du maximum : aucune commande
    lo, hi = 0, len(cands) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if fausses_min_repos(r, cands[mid], cfg)["tout"] <= cible:
            hi = mid
        else:
            lo = mid + 1
    return float(cands[lo])
