"""Lissages : moyenne mobile, lissage exponentiel simple, Holt et Holt-Winters (tâche D5).

Auto-test, depuis la racine du dépôt : python -m src.series.lissage

Les lissages exponentiels sont appliqués au log des moyennes mensuelles :
sur le log, le modèle additif correspond au modèle multiplicatif retenu en partie 2.
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .tendance import moyennes_mensuelles


def moyenne_mobile(serie, fenetre):
    """Moyenne mobile centrée sur `fenetre` jours.

    Calculée seulement si la fenêtre tient entièrement dans la série et si au moins
    80 % de ses jours sont mesurés : une fenêtre tronquée au bord serait biaisée par la saison.
    La fenêtre doit être impaire pour être exactement centrée.
    """
    if fenetre % 2 == 0:
        raise ValueError("la fenêtre doit être impaire pour être centrée")
    moyenne = serie.rolling(fenetre, center=True, min_periods=int(np.ceil(0.8 * fenetre))).mean()
    moitie = fenetre // 2
    moyenne.iloc[:moitie] = np.nan
    moyenne.iloc[len(moyenne) - moitie:] = np.nan
    return moyenne


def serie_mensuelle(serie, min_jours=10):
    """Moyennes mensuelles sans trou, du premier au dernier mois assez mesuré.

    Les lissages exponentiels ont besoin d'une série complète : on vérifie qu'aucun mois
    ne manque à l'intérieur de la période.
    """
    mensuel = moyennes_mensuelles(serie, min_jours)
    mensuel = mensuel[mensuel.first_valid_index():mensuel.last_valid_index()]
    if mensuel.isna().any():
        raise ValueError(f"mois manquants : {list(mensuel.index[mensuel.isna()].date)}")
    return mensuel.asfreq("MS")


def ajuster_lissage(log_mensuel, methode):
    """Ajuste un lissage exponentiel sur le log des moyennes mensuelles.

    methode : "SES" (niveau seul), "Holt" (niveau + tendance) ou "Holt-Winters"
    (niveau + tendance + saison de 12 mois).
    """
    reglages = {"SES": {}, "Holt": {"trend": "add"},
                "Holt-Winters": {"trend": "add", "seasonal": "add", "seasonal_periods": 12}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        modele = ExponentialSmoothing(log_mensuel, initialization_method="estimated", **reglages[methode]).fit()
    if not modele.mle_retvals.success:
        warnings.warn(f"{methode} : l'optimisation n'a pas convergé ({modele.mle_retvals.message})")
    return modele


def verifier_mensuelle(serie):
    """Une série mensuelle utilisable par les lissages : fréquence mensuelle (début de mois) et aucun mois vide."""
    if serie.index.freqstr != "MS":
        raise ValueError("la série doit être mensuelle, indexée au début du mois (utiliser serie_mensuelle)")
    if serie.isna().any():
        raise ValueError(f"mois manquants : {list(serie.index[serie.isna()].date)} (utiliser serie_mensuelle)")


def holt_winters(serie_mensuelle_pm25, horizon=12):
    """Prévision Holt-Winters des moyennes mensuelles de PM2.5, en µg/m³.

    Ajuste le modèle sur le log de la série puis repasse à l'exponentielle. La valeur
    obtenue est une médiane : elle sous-estime un peu la moyenne attendue.
    La série doit venir de serie_mensuelle : mensuelle et sans mois manquant.
    Renvoie le modèle ajusté et la prévision.
    """
    verifier_mensuelle(serie_mensuelle_pm25)
    modele = ajuster_lissage(np.log(serie_mensuelle_pm25), "Holt-Winters")
    return modele, np.exp(modele.forecast(horizon))


def evaluer(mensuel, annee_test, methodes=("SES", "Holt", "Holt-Winters")):
    """Apprend sur les années avant annee_test, prévoit les 12 mois de annee_test.

    Ajoute la prévision naïve saisonnière (chaque mois = le même mois de l'année précédente).
    Renvoie les prévisions (µg/m³) et un tableau RMSE / MAE.
    """
    verifier_mensuelle(mensuel)
    apprentissage = np.log(mensuel[:f"{annee_test - 1}-12-01"])
    reel = mensuel[f"{annee_test}-01-01":f"{annee_test}-12-01"]
    annee_avant = mensuel[f"{annee_test - 1}-01-01":f"{annee_test - 1}-12-01"]
    for annee, valeurs in [(annee_test, reel), (annee_test - 1, annee_avant)]:
        if len(valeurs) != 12:
            raise ValueError(f"{annee} n'a que {len(valeurs)} mois mesurés sur 12")
    previsions = {m: np.exp(ajuster_lissage(apprentissage, m).forecast(12)) for m in methodes}
    previsions["naïf saisonnier"] = pd.Series(annee_avant.values, index=reel.index)
    erreurs = pd.DataFrame({
        m: {"RMSE": np.sqrt(np.mean((p.values - reel.values) ** 2)), "MAE": np.mean(np.abs(p.values - reel.values))}
        for m, p in previsions.items()
    }).T
    return previsions, erreurs


if __name__ == "__main__":
    # série fictive avec tendance et saison : Holt-Winters doit battre le lissage simple
    rng = np.random.default_rng(0)
    dates = pd.date_range("2015-01-01", "2019-12-01", freq="MS")
    t = np.arange(len(dates))
    serie = pd.Series(np.exp(4 - 0.01 * t + 0.5 * np.cos(2 * np.pi * t / 12) + rng.normal(0, 0.05, len(t))), index=dates)
    _, erreurs = evaluer(serie, 2019)
    assert erreurs.loc["Holt-Winters", "RMSE"] < erreurs.loc["SES", "RMSE"], erreurs
    # holt_winters redonne la prévision de evaluer
    _, prevision = holt_winters(serie[:"2018-12-01"])
    previsions, _ = evaluer(serie, 2019)
    assert np.allclose(prevision.values, previsions["Holt-Winters"].values)
    # une série avec un mois vide, ou une année précédente incomplète, est refusée avec un message clair
    for mauvaise, annee in [(serie.where(serie.index != "2017-06-01"), 2019), (serie["2015-04-01":], 2016)]:
        try:
            evaluer(mauvaise, annee)
            raise AssertionError("série incorrecte acceptée")
        except ValueError:
            pass
    # un mois manquant à l'intérieur de la période doit être signalé
    jours = pd.Series(1.0, index=pd.date_range("2015-01-01", "2015-06-30"))
    jours["2015-03"] = np.nan
    try:
        serie_mensuelle(jours)
        raise AssertionError("mois manquant non détecté")
    except ValueError:
        pass
    print("ok")
