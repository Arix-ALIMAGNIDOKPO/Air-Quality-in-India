"""Tests de stationnarité ADF, KPSS et Zivot-Andrews (tâche D3)."""

import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews

from .preparation import log_complete


def versions(serie, composantes):
    """Les versions de la série à tester, toutes sans trou (jours manquants interpolés sur le log)."""
    log_serie, _ = log_complete(serie)
    saisons = composantes["saison_annuelle"] + composantes["saison_hebdo"]
    return {
        "brute": np.exp(log_serie),
        "log": log_serie,
        "log différenciée": log_serie.diff().dropna(),
        "log désaisonnalisée": log_serie - saisons,
        "résidu (sans tendance ni saisons)": log_serie - saisons - composantes["tendance"],
    }


def conclure(p_adf, p_kpss, seuil=0.05):
    """Conclusion croisée : l'ADF suppose une racine unitaire, le KPSS la stationnarité."""
    adf_rejette, kpss_rejette = p_adf < seuil, p_kpss < seuil
    if adf_rejette and not kpss_rejette:
        return "stationnaire"
    if not adf_rejette and kpss_rejette:
        return "non stationnaire"
    if adf_rejette and kpss_rejette:
        return "à préciser"   # pas de racine unitaire, mais pas stationnaire autour du terme déterministe testé
    return "indéterminé"


def p_kpss_texte(p):
    """Les p-valeurs du KPSS sont tabulées entre 0,01 et 0,10 : statsmodels renvoie la borne en dehors."""
    if p >= 0.1:
        return "≥ 0.10"
    if p <= 0.01:
        return "≤ 0.01"
    return f"{p:.3f}"


def kpss_sans_alerte(x, regression):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        return kpss(x, regression=regression, nlags="auto")


def tests_stationnarite(x, regression="c", seuil=0.05):
    """ADF et KPSS sur une série sans trou.

    regression="c" : autour d'une constante ; "ct" : autour d'une tendance linéaire.
    """
    adf = adfuller(x, regression=regression, autolag="AIC")
    stat_kpss, p_kpss, _, _ = kpss_sans_alerte(x, regression)
    return {
        "ADF stat": adf[0], "ADF p": adf[1],
        "KPSS stat": stat_kpss, "KPSS p": p_kpss_texte(p_kpss),
        "conclusion ADF + KPSS": conclure(adf[1], p_kpss, seuil),
    }


def test_zivot_andrews(x, trim=0.15):
    """Zivot-Andrews avec rupture de niveau, cherchée hors des trim premiers et derniers pourcents.

    Renvoie la statistique, la p-valeur et la date de rupture (premier jour du nouveau niveau).
    """
    stat, p, _, _, indice = zivot_andrews(x, regression="c", autolag="AIC", trim=trim)
    # statsmodels renvoie le dernier jour avant la rupture
    return {"ZA stat": stat, "ZA p": p, "ZA rupture": x.index[indice + 1].date()}
