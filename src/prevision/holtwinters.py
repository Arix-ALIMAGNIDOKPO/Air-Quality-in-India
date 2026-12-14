"""Lissage de Holt-Winters journalier pour la prévision du PM2.5 (tâche F4).

La partie D (src/series/lissage.py) applique Holt-Winters aux moyennes mensuelles, avec une
saison de 12 mois : il prévoit des mois, pas des jours. Ici, version quotidienne :
- sur le log du PM2.5 (modèle multiplicatif, comme l'ARIMA et la partie D) ;
- niveau + tendance additive amortie + saison hebdomadaire de 7 jours. L'amortissement fait
  tendre la pente vers 0 : on ne prolonge pas une hausse ou une baisse indéfiniment ;
- paramètres estimés le lundi sur les données jusqu'à ce lundi, puis fixés pour la semaine ;
- jours manquants comblés avec le seul passé de l'historique (le lissage n'accepte pas de trou) ;
- prévision en µg/m³ par l'exponentielle (médiane prévue), sans intervalle : bornes vides.

Auto-test sur des séries inventées, depuis la racine du dépôt :
    py -m src.prevision.holtwinters
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .arima import date_ajustement, log_pm25
from .naifs import HORIZON, dates_cibles, verifier_historique

VILLES = ("Delhi", "Chennai")
PERIODE = 7                     # saison hebdomadaire, en jours
REGLAGES = {"trend": "add", "damped_trend": True, "seasonal": "add", "seasonal_periods": PERIODE}
LISSAGES = ["smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend"]   # α, β, γ, φ
MIN_JOURS = 4 * PERIODE         # en dessous de 4 semaines, on refuse d'estimer la saison


def remplir(log_serie):
    """Comble les jours manquants en n'utilisant que les valeurs de la série reçue.

    - au début : les jours vides avant la première mesure sont retirés ;
    - à l'intérieur : interpolation linéaire entre les deux mesures qui encadrent le trou ;
    - à la fin : la dernière valeur mesurée est reportée.
    La série reçue s'arrête à l'origine (ou au lundi d'ajustement) : les deux mesures qui
    encadrent un trou sont donc toujours dans le passé.
    """
    premier = log_serie.first_valid_index()
    if premier is None:
        raise ValueError("aucune valeur mesurée")
    return log_serie[premier:].interpolate(method="linear", limit_area="inside").ffill()


def ajuster(log_serie):
    """Estime les paramètres (α, β, γ, φ et les états de départ) sur le log, trous compris.

    On compte les jours réellement mesurés AVANT de combler les trous (comme l'ARIMA) :
    deux mesures à 30 jours d'écart ne font pas 30 jours de données.
    Renvoie le résultat de statsmodels ; la convergence se lit dans resultat.mle_retvals.
    """
    nb_mesures = int(log_serie.notna().sum())
    if nb_mesures < MIN_JOURS:
        raise ValueError(f"{nb_mesures} jour(s) mesuré(s), il en faut au moins {MIN_JOURS} : "
                         "paramètres de Holt-Winters non estimables")
    log_rempli = remplir(log_serie)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        modele = ExponentialSmoothing(log_rempli.to_numpy(), initialization_method="estimated", **REGLAGES)
        return modele.fit()


def appliquer(log_rempli, parametres):
    """Refait le lissage sur une série sans trou avec des paramètres déjà estimés, sans rien réestimer.

    Les états de départ (niveau, pente, 7 valeurs de saison) correspondent au premier jour
    mesuré, le même pour l'historique du lundi et pour celui de l'origine.
    """
    modele = ExponentialSmoothing(log_rempli.to_numpy(), initialization_method="known",
                                  initial_level=parametres["initial_level"],
                                  initial_trend=parametres["initial_trend"],
                                  initial_seasonal=parametres["initial_seasons"], **REGLAGES)
    return modele.fit(**{nom: parametres[nom] for nom in LISSAGES}, optimized=False)


class ModeleHoltWinters:
    """Holt-Winters journalier sur le log du PM2.5, réajusté une fois par semaine (le lundi).

    S'utilise comme les modèles naïfs : modele(historique, horizon) renvoie les prévisions.
    """

    def __init__(self, ville=None):
        self.ville = ville            # seulement pour nommer la ville dans les avertissements
        self.memoire = {}             # (lundi, empreinte des données) -> paramètres estimés ce lundi-là
        self.non_convergences = []    # lundis où l'optimisation n'a pas convergé

    def __repr__(self):
        return "Holt-Winters (tendance amortie, saison de 7 jours)"

    def parametres(self, log_historique, lundi):
        """Les paramètres estimés sur les données jusqu'au lundi (inclus), gardés pour la semaine.

        Les trous sont comblés sur la série coupée au lundi : un trou qui chevauche le lundi
        est fini par report de la dernière valeur, jamais par une mesure des jours suivants.
        L'empreinte des données empêche de réutiliser des paramètres d'une autre série.
        """
        donnees = log_historique[:lundi]
        cle = (lundi, int(pd.util.hash_pandas_object(donnees).sum()))
        if cle not in self.memoire:
            resultat = ajuster(donnees)                # compte les mesures, puis comble les trous
            if not getattr(resultat.mle_retvals, "success", True):
                self.non_convergences.append(lundi)
                warnings.warn(f"Holt-Winters {self.ville or ''} : l'optimisation n'a pas convergé le lundi "
                              f"{lundi.date()} ; ces paramètres servent quand même pour toute la semaine",
                              stacklevel=2)
            self.memoire[cle] = resultat.params
        return self.memoire[cle]

    def __call__(self, historique, horizon=HORIZON):
        """Prévisions de J+1 à J+horizon, en µg/m³, sans intervalle.

        1. paramètres du lundi de la semaine (estimés sur les données jusqu'à ce lundi) ;
        2. lissage de tout l'historique, comblé avec son seul passé, avec ces paramètres fixés ;
        3. prévision du log, puis passage à l'exponentielle.
        """
        verifier_historique(historique)
        # Les valeurs <= 0 deviennent NaN (puis sont comblées) ; l'avertissement est laissé à l'ARIMA.
        log_historique = log_pm25(historique, self.ville, avertir=False)
        parametres = self.parametres(log_historique, date_ajustement(historique.index[-1]))
        lissage = appliquer(remplir(log_historique), parametres)
        return pd.Series(np.exp(lissage.forecast(horizon)), index=dates_cibles(historique, horizon),
                         name="holt_winters")


def modeles_par_ville(villes=VILLES):
    """Un ModeleHoltWinters par ville : à mettre dans MODELES de validation.py."""
    return {ville: ModeleHoltWinters(ville) for ville in villes}


if __name__ == "__main__":
    from .naifs import naif_saisonnier, persistance
    from .validation import COLONNES_PREVISIONS, evaluer, tables_finales

    # Période de test inventée : cibles de février 2019 ; l'historique commence le 1er octobre 2018.
    debut, fin = pd.Timestamp("2019-02-01"), pd.Timestamp("2019-02-28")
    dates = pd.date_range("2018-10-01", "2019-03-31", freq="D")

    # Contrôle 1 : remplir. Début vide retiré, trou intérieur interpolé, fin reportée.
    print("--- Contrôle 1 : comblement des jours manquants")
    petite = pd.Series([np.nan, 1.0, np.nan, 3.0, np.nan, np.nan], index=dates[:6])
    rempli = remplir(petite)
    assert rempli.index[0] == dates[1] and rempli.tolist() == [1.0, 2.0, 3.0, 3.0, 3.0]

    # Contrôle 2 : série constante. La prévision vaut la constante, sans erreur.
    print("--- Contrôle 2 : série constante")
    constante = pd.Series(50.0, index=dates)
    _, scores = evaluer({"Constante": constante}, debut, fin, {"holt_winters": {"Constante": ModeleHoltWinters()}})
    assert (scores["mae"] < 1e-6).all()

    # Contrôle 3 : saison hebdomadaire exacte (log = log(50) + motif de 7 jours).
    # Holt-Winters retrouve le motif et fait beaucoup mieux que la persistance de J+1 à J+6
    # (à J+7, la persistance est exacte elle aussi sur une série de période 7).
    print("--- Contrôle 3 : série de période 7")
    motif = np.resize([0.0, 0.2, 0.3, 0.2, 0.0, -0.3, -0.4], len(dates))
    hebdo = pd.Series(np.exp(np.log(50) + motif), index=dates)
    _, scores = evaluer({"Hebdo": hebdo}, debut, fin,
                        {"persistance": persistance, "holt_winters": {"Hebdo": ModeleHoltWinters()}})
    mae = scores.pivot(index="horizon", columns="modele", values="mae")
    print(mae.round(2))
    assert (mae["holt_winters"] < 0.5).all()
    assert (mae.loc[1:6, "holt_winters"] < mae.loc[1:6, "persistance"] / 10).all()

    # Série plus réaliste pour la suite : niveau qui dérive lentement + motif hebdomadaire + bruit.
    rng = np.random.default_rng(0)
    log_bruite = (np.log(80) + 0.1 * motif + np.cumsum(rng.normal(0, 0.03, len(dates)))
                  + rng.normal(0, 0.2, len(dates)))
    serie = pd.Series(np.exp(log_bruite), index=dates)

    # Contrôle 4 : un seul ajustement par semaine. Les origines vont du vendredi 25 janvier
    # au mercredi 27 février : 6 lundis (21 et 28 janvier, 4, 11, 18 et 25 février).
    print("--- Contrôle 4 : réajustement le lundi")
    modele = ModeleHoltWinters()
    evaluer({"Test": serie}, debut, fin, {"holt_winters": {"Test": modele}})
    assert len(modele.memoire) == 6

    # Contrôle 5 : anti-fuite, à travers toute la validation et avec le MÊME modèle (sa mémoire
    # est le seul endroit où le futur pourrait passer). Tout ce qui suit le mardi 12 février est
    # remplacé par 9999 : les prévisions faites jusqu'au 12 ne bougent pas, les suivantes si.
    print("--- Contrôle 5 : modification des valeurs futures")
    coupure = pd.Timestamp("2019-02-12")
    modifiee = serie.copy()
    modifiee[modifiee.index > coupure] = 9999.0
    meme_modele = {"holt_winters": {"Test": ModeleHoltWinters()}}
    avant, _ = evaluer({"Test": serie}, debut, fin, meme_modele)
    apres, _ = evaluer({"Test": modifiee}, debut, fin, meme_modele)
    jusqu_a_coupure = avant["date_origine"] <= coupure
    assert avant.loc[jusqu_a_coupure, "prevision"].equals(apres.loc[jusqu_a_coupure, "prevision"])
    assert not avant.loc[~jusqu_a_coupure, "prevision"].equals(apres.loc[~jusqu_a_coupure, "prevision"])

    # Contrôle 6 : jours manquants.
    # a) Origine non mesurée : la prévision existe quand même (dernière valeur reportée).
    print("--- Contrôle 6 : jours manquants")
    origine = pd.Timestamp("2019-02-13")            # un mercredi
    avec_trou = serie[:origine].copy()
    avec_trou.iloc[-1] = np.nan
    assert ModeleHoltWinters()(avec_trou).notna().all()
    # b) Trou du samedi 9 au lundi 11 février, mesure le mardi 12. Les paramètres du lundi 11
    #    ne doivent pas dépendre de la valeur du mardi (le trou est fini par report, pas par
    #    interpolation avec le mardi). On compare deux séries qui ne diffèrent que le mardi.
    trou = serie.copy()
    trou["2019-02-09":"2019-02-11"] = np.nan
    autre_mardi = trou.copy()
    autre_mardi[pd.Timestamp("2019-02-12")] *= 3
    m1, m2 = ModeleHoltWinters(), ModeleHoltWinters()
    p1, p2 = m1(trou[:origine]), m2(autre_mardi[:origine])
    params1, params2 = list(m1.memoire.values())[0], list(m2.memoire.values())[0]
    for nom in LISSAGES + ["initial_level", "initial_trend", "initial_seasons"]:
        assert np.array_equal(params1[nom], params2[nom]), nom
    assert not p1.equals(p2)     # le mardi est bien utilisé pour la prévision du mercredi

    # Contrôle 7 : branché dans la validation avec les naïfs. Bornes vides pour Holt-Winters,
    # même nombre de couples évalués pour tous les modèles, colonnes du contrat.
    print("--- Contrôle 7 : validation avec les naïfs")
    serie_trous = serie.copy()
    serie_trous[["2019-02-05", "2019-02-20"]] = np.nan
    modeles = {"persistance": persistance, "naif_saisonnier": naif_saisonnier,
               "holt_winters": {"Test": ModeleHoltWinters()}}
    resultats, scores = evaluer({"Test": serie_trous}, debut, fin, modeles)
    previsions, _, _ = tables_finales(resultats, scores)
    assert list(previsions.columns) == COLONNES_PREVISIONS
    assert previsions.loc[previsions["modele"] == "holt_winters", ["borne_inf", "borne_sup"]].isna().all().all()
    assert previsions.loc[previsions["modele"] == "holt_winters", "prevision"].notna().all()   # jamais vide, même avec des trous
    assert scores.groupby("horizon")["n"].nunique().eq(1).all()
    print(scores.pivot(index="horizon", columns="modele", values="mae").round(1))

    # Contrôle 8 : seuil minimal compté en jours MESURÉS, pas en jours comblés.
    # a) Deux mesures à 30 jours d'écart (30 jours une fois comblés) : refusé.
    print("--- Contrôle 8 : nombre minimal de jours mesurés")
    deux_mesures = pd.Series(np.nan, index=dates[:30])
    deux_mesures.iloc[[0, 29]] = [50.0, 60.0]
    try:
        ajuster(log_pm25(deux_mesures))
        raise AssertionError("deux mesures auraient dû être refusées")
    except ValueError as erreur:
        print(erreur)
        assert f"2 jour(s) mesuré(s), il en faut au moins {MIN_JOURS}" in str(erreur)
    # b) 35 jours avec 5 petits trous : 30 jours mesurés >= 28, accepté.
    petits_trous = serie[:35].copy()
    petits_trous.iloc[[3, 10, 11, 20, 27]] = np.nan
    assert petits_trous.notna().sum() == 30
    ajuster(log_pm25(petits_trous))

    print("\nLes 8 contrôles sont passés.")
