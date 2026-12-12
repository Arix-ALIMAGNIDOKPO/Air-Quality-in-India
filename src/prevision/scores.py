"""Indicateurs d'erreur des prévisions : MAE, RMSE et MAPE par horizon (tâche F2).

Les erreurs sont calculées en µg/m³ (MAE, RMSE) et en % (MAPE), sur les seuls
couples marqués « evaluee » par la validation : cible mesurée et prévision
disponible pour tous les modèles.
"""

import numpy as np
import pandas as pd

SEUIL_MAPE = 1.0   # µg/m³ : en dessous, l'erreur relative n'a plus de sens (division par presque 0)
COLONNES_SCORES = ["ville", "modele", "horizon", "mae", "rmse", "mape"]   # contrat de scores.csv


def mae(erreur):
    """Erreur absolue moyenne : l'écart typique entre prévision et observation, en µg/m³."""
    return erreur.abs().mean()


def rmse(erreur):
    """Racine de l'erreur quadratique moyenne, en µg/m³ : pénalise davantage les grosses erreurs."""
    return np.sqrt((erreur ** 2).mean())


def mape(prevision, observe, seuil=SEUIL_MAPE):
    """Erreur absolue moyenne en pourcentage de l'observation.

    Les observations inférieures ou égales au seuil sont retirées : diviser par une valeur
    presque nulle donnerait un pourcentage énorme et sans signification.
    Renvoie la MAPE (en %) et le nombre d'observations retirées.
    """
    garde = observe.abs() > seuil
    ecart_relatif = (prevision[garde] - observe[garde]).abs() / observe[garde].abs()
    return 100 * ecart_relatif.mean(), int((~garde).sum())


def calculer_scores(resultats, seuil_mape=SEUIL_MAPE):
    """MAE, RMSE, MAPE et n pour chaque ville, modèle et horizon.

    `resultats` vient de la validation : une ligne par prévision, avec les colonnes
    ville, modele, horizon, prevision, observe et evaluee.
    n est le nombre de couples utilisés ; n_exclus_mape le nombre retiré de la MAPE seulement.
    """
    evalues = resultats[resultats["evaluee"]]          # mêmes couples pour tous les modèles
    lignes = []
    for (ville, modele, horizon), groupe in evalues.groupby(["ville", "modele", "horizon"]):
        erreur = groupe["prevision"] - groupe["observe"]
        valeur_mape, nb_exclus = mape(groupe["prevision"], groupe["observe"], seuil_mape)
        lignes.append({"ville": ville, "modele": modele, "horizon": horizon,
                       "mae": mae(erreur), "rmse": rmse(erreur), "mape": valeur_mape,
                       "n": len(groupe), "n_exclus_mape": nb_exclus})
    if not lignes:
        villes = ", ".join(sorted(resultats["ville"].unique()))
        periode = f"{resultats['date_cible'].min().date()} au {resultats['date_cible'].max().date()}"
        raise ValueError(f"aucun couple évalué pour {villes} (cibles du {periode}) : "
                         "aucune cible mesurée avec une prévision de chaque modèle")
    scores = pd.DataFrame(lignes)

    # Message qui signale toujours les observations retirées de la MAPE, même s'il n'y en a aucune.
    total = scores["n_exclus_mape"].sum()
    print(f"MAPE : {total} observation(s) <= {seuil_mape} µg/m³ retirée(s) (comptées une fois par modèle et par horizon).")
    if total > 0:
        print(scores.loc[scores["n_exclus_mape"] > 0, ["ville", "modele", "horizon", "n_exclus_mape"]].to_string(index=False))
    return scores
