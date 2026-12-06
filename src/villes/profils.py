
"""Profils de pollution des villes (tâche C4).

Chaque ville est résumée par la moyenne et l'écart-type de chaque polluant
sur une année donnée. Seules les villes assez bien mesurées sont gardées.
"""

import pandas as pd

POLLUANTS = ["PM2.5", "NO2", "CO","SO2","O3"]


def charger_mesures(chemin):
    """Lit mesures.csv et convertit la colonne date en vraies dates"""
    mesures = pd.read_csv(chemin)
    mesures["date"] = pd.to_datetime(mesures["date"])
    return mesures


def villes_retenues(mesures, annee=2019, polluants=POLLUANTS, seuil=0.5):
    """Villes dont chaque polluant est mesuré au moins 'seuil des jours de l'année."""
    base = mesures[(mesures["polluant"].isin(polluants))
                   & (mesures["exclue"] == False)
                   & (mesures["date"].dt.year==annee)]
    nb_jours = base["date"].nunique()
    taux = base.groupby(["ville", "polluant"])["valeur"].count().unstack().fillna(0)/nb_jours
    taux = taux.reindex(columns=polluants, fill_value=0)
    return taux[(taux >= seuil).all(axis=1)].index.tolist() 




def construire_profils(mesures, annee=2019, polluants=POLLUANTS, seuil=0.5):
    """Tableau ville x (polluant_mean, polluant_std) pour les villes retenues."""
    villes = villes_retenues(mesures, annee, polluants, seuil)
    base = mesures[(mesures["polluant"].isin(polluants))
                       & (mesures["exclue"] == False)
                       & (mesures["date"].dt.year == annee)
                       & (mesures["ville"].isin(villes))]
    profils = base.groupby(["ville", "polluant"])["valeur"].agg(["mean","std"]).unstack("polluant")
    profils.columns = [f"{polluant}_{stat}" for stat, polluant in profils.columns]
    return profils


