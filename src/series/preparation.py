"""Préparation des séries journalières de PM2.5 (tâche D1).

Une série = une ville, un polluant, une valeur par jour. Les valeurs exclues
au prétraitement sont traitées comme manquantes.
"""

import numpy as np
import pandas as pd

VILLES = ["Delhi", "Chennai"]
POLLUANT = "PM2.5"


def charger_mesures(chemin):
    """Lit mesures.csv et convertit la colonne date en vraies dates."""
    mesures = pd.read_csv(chemin)
    mesures["date"] = pd.to_datetime(mesures["date"])
    return mesures


def serie_journaliere(mesures, ville, polluant=POLLUANT):
    """Série journalière d'une ville, indexée par date, NaN pour les jours non mesurés.

    Les valeurs exclues et les valeurs imputées au prétraitement sont retirées :
    la série ne garde que de vraies mesures. Les jours vides du début et de la
    fin sont retirés : la série commence au premier jour mesuré et s'arrête au dernier.
    """
    lignes = mesures[(mesures["ville"] == ville) & (mesures["polluant"] == polluant)].set_index("date")
    serie = lignes["valeur"].where(~lignes["exclue"] & ~lignes["imputee"])
    serie = serie.asfreq("D")   # calendrier continu, un jour par ligne
    serie = serie[serie.first_valid_index():serie.last_valid_index()]
    serie.name = ville
    return serie


def log_complete(serie):
    """Log de la série, trous comblés par interpolation linéaire (sur le log).

    La décomposition a besoin d'une série sans trou. Renvoie aussi un masque
    des jours comblés pour pouvoir les retirer des résultats.
    """
    if (serie.dropna() <= 0).any():
        raise ValueError("le log demande des valeurs strictement positives")
    comble = serie.isna()
    log_serie = np.log(serie).interpolate()
    return log_serie, comble
