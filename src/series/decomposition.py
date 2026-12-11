"""Décomposition MSTL des séries de PM2.5 (tâche D2).

La décomposition est faite sur le log de la série, ce qui revient à un modèle
multiplicatif : PM2.5 = tendance x saison x résidu.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL

from .preparation import log_complete

PERIODES = (7, 365)    # saisonnalité hebdomadaire et annuelle, en jours
# fenêtres du lissage saisonnier, en nombre de cycles : 11 semaines pour la saison
# hebdomadaire (valeur par défaut), et une fenêtre bien plus longue que les 5-6 années
# disponibles pour la saison annuelle, qui reste ainsi la même chaque année
FENETRES = (11, 1001)
LISSAGE_ANNUEL = 31    # jours, lissage post-saisonnier de la saison annuelle


def decomposer(serie):
    """Décompose le log de la série en tendance, saison annuelle, saison hebdomadaire et résidu.

    seasonal_deg=0 : chaque jour de l'année (ou de la semaine) est estimé par une
    moyenne locale et non par une droite, ce qui empêche la saison de dériver
    d'une année à l'autre quand il y a peu d'années.
    Avec 5 à 6 années, la saison annuelle reste bruitée d'un jour à l'autre. Elle est
    lissée par une moyenne mobile centrée (lissage post-saisonnier, Cleveland et al.,
    1990), réduite à une demi-fenêtre aux deux bords de la série. Le résidu est
    recalculé pour que la somme des composantes redonne la série.
    Les jours comblés par interpolation ont un résidu vide.
    """
    log_serie, comble = log_complete(serie)
    # robust=True : les pics ponctuels (Diwali...) déforment moins la saison et la tendance
    resultat = MSTL(log_serie, periods=PERIODES, windows=FENETRES,
                    stl_kwargs={"robust": True, "seasonal_deg": 0}).fit()
    composantes = pd.DataFrame({
        "log_observe": log_serie,
        "tendance": resultat.trend,
        "saison_annuelle": resultat.seasonal["seasonal_365"]
                           .rolling(LISSAGE_ANNUEL, center=True, min_periods=1).mean(),
        "saison_hebdo": resultat.seasonal["seasonal_7"],
    })
    composantes["residu"] = (composantes["log_observe"] - composantes["tendance"]
                             - composantes["saison_annuelle"] - composantes["saison_hebdo"])
    composantes.loc[comble, "residu"] = np.nan
    return composantes


def table_decomposition(serie, composantes):
    """Table au format de decomposition.csv, en unités d'origine.

    tendance est en µg/m³ ; saison et residu sont des facteurs multiplicatifs
    (1,3 = +30 %), donc observe = tendance x saison x residu.
    Les jours comblés gardent observe et residu vides.
    """
    saison = composantes["saison_annuelle"] + composantes["saison_hebdo"]
    return pd.DataFrame({
        "ville": serie.name,
        "date": serie.index,
        "observe": serie.values,
        "tendance": np.exp(composantes["tendance"]).values,
        "saison": np.exp(saison).values,
        "residu": np.exp(composantes["residu"]).values,
    })
