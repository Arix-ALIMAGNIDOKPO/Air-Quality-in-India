"""Modèle ARIMA pour la prévision du PM2.5 journalier (tâche F3).

Choix, d'après la partie D (notebooks/03_series.ipynb, section 4) :
- on modélise le log du PM2.5, car le modèle est multiplicatif (partie D, 2.1) ;
- on ne retire ni la tendance ni les saisons de la décomposition MSTL : elles sont
  estimées avec des fenêtres centrées sur toute la série, donc avec des jours futurs.
  On différencie une fois (d = 1), ce qui suit les changements lents de niveau (partie D, 3.3) ;
- ordres de départ : ARIMA(1, 1, 1) à Delhi et ARIMA(1, 1, 2) à Chennai, les meilleurs
  modèles avec d = 1 de la partie D (4.1), confirmés ou corrigés par l'AIC et le BIC sur
  les données jusqu'au 25/12/2018 (première origine) ;
- ordres retenus (voir ORDRES) : ARIMA(1, 1, 2) dans les deux villes.

Retour aux µg/m³ : on prévoit le log, puis on prend l'exponentielle.
- exp(prévision du log) est la médiane prévue du PM2.5 (pas sa moyenne) ;
- exp(bornes du log) donne un intervalle à 95 % en µg/m³, plus large au-dessus qu'en dessous.

Réajustement hebdomadaire : les coefficients sont estimés le lundi, sur les données jusqu'à
ce lundi. Les jours suivants, on garde ces coefficients mais on lit toutes les mesures
jusqu'à l'origine. Dans les deux cas, seul le passé est utilisé.

Auto-test sur des séries inventées, depuis la racine du dépôt :
    py -m src.prevision.arima
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

from src.series.autocorrelation import ljung_box

from .naifs import HORIZON, dates_cibles, verifier_historique

# Ordres retenus sur le log, données jusqu'au 25/12/2018 (première origine de la validation).
# Règle : un ordre plus compliqué n'est retenu que si l'AIC ET le BIC le préfèrent tous les deux.
# - Delhi : (1, 1, 2) bat l'ordre de D, (1, 1, 1), selon les deux critères (AIC 358,1 contre 375,7 ;
#   BIC 379,2 contre 391,5). Son voisin (2, 1, 2) a un meilleur AIC (354,9) mais un moins bon
#   BIC (381,3) : les critères ne sont pas d'accord, on garde (1, 1, 2) ;
# - Chennai : on garde l'ordre de D, (1, 1, 2). Le SARIMA hebdomadaire a un meilleur AIC
#   (601,4 contre 603,8) mais un moins bon BIC (627,5 contre 624,7).
ORDRES = {"Delhi": (1, 1, 2), "Chennai": (1, 1, 2)}
SANS_SAISON = (0, 0, 0, 0)       # pas de partie saisonnière : ARIMA simple
NIVEAU = 0.95                    # niveau des intervalles de prévision
JOURS_IGNORES = 10               # premiers résidus, faussés par le démarrage du filtre (comme en partie D)
MIN_JOURS_MESURES = 60           # en dessous, on refuse d'estimer les coefficients


def log_pm25(serie, ville=None, avertir=True):
    """Log de la série. Les jours non mesurés restent vides (NaN).

    Le log n'existe que pour des valeurs strictement positives : les valeurs <= 0 sont
    traitées comme manquantes (NaN), et un avertissement dit combien il y en a.
    """
    non_positives = serie <= 0                       # False pour les NaN
    nb = int(non_positives.sum())
    if nb > 0 and avertir:
        warnings.warn(f"{ville or 'série'} : {nb} valeur(s) <= 0 traitée(s) comme manquante(s) (NaN) "
                      "avant le log", stacklevel=2)
    return np.log(serie.where(~non_positives))


def nom_modele(ordre, ordre_saisonnier=SANS_SAISON):
    """Nom lisible : ARIMA(1, 1, 1), ou SARIMA(1, 1, 1)(1, 0, 0)7 avec une partie saisonnière."""
    if ordre_saisonnier == SANS_SAISON:
        return f"ARIMA{ordre}"
    return f"SARIMA{ordre}{ordre_saisonnier[:3]}{ordre_saisonnier[3]}"


def creer_modele(log_serie, ordre, ordre_saisonnier=SANS_SAISON):
    """Modèle ARIMA (pas encore ajusté) sur les valeurs du log.

    Sans constante si d >= 1, avec constante si d = 0, comme en partie D.
    Les jours manquants restent NaN : le filtre de Kalman les traite comme non observés.
    """
    tendance = "n" if ordre[1] >= 1 else "c"
    return ARIMA(log_serie.to_numpy(), order=ordre, seasonal_order=ordre_saisonnier, trend=tendance)


def ajuster(log_serie, ordre, ordre_saisonnier=SANS_SAISON):
    """Estime les coefficients par maximum de vraisemblance et renvoie le résultat de statsmodels.

    Les avertissements de l'optimisation sont masqués ici ; la convergence est vérifiée
    ensuite avec a_converge.
    """
    if log_serie.notna().sum() < MIN_JOURS_MESURES:
        raise ValueError(f"moins de {MIN_JOURS_MESURES} jours mesurés : coefficients non estimables")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.filterwarnings("ignore", message="Non-(stationary|invertible) starting")
        return creer_modele(log_serie, ordre, ordre_saisonnier).fit(method_kwargs={"maxiter": 500})


def a_converge(resultat):
    """True si l'optimisation des coefficients a convergé."""
    return bool(resultat.mle_retvals["converged"])


def date_ajustement(origine):
    """Le lundi de la semaine de l'origine (l'origine elle-même si c'est un lundi).

    Ce lundi n'est jamais après l'origine : les coefficients n'utilisent que le passé.
    """
    return origine - pd.Timedelta(days=origine.day_of_week)   # day_of_week : 0 = lundi, 6 = dimanche


class ModeleARIMA:
    """Modèle ARIMA sur le log du PM2.5, réajusté une fois par semaine.

    S'utilise comme les modèles naïfs : modele(historique, horizon) renvoie les prévisions.
    La différence : il renvoie aussi les bornes de l'intervalle à 95 %.
    """

    def __init__(self, ordre, ordre_saisonnier=SANS_SAISON, niveau=NIVEAU, ville=None):
        self.ordre = ordre
        self.ordre_saisonnier = ordre_saisonnier
        self.niveau = niveau
        self.ville = ville            # seulement pour nommer la ville dans les avertissements
        self.memoire = {}             # (lundi, empreinte des données) -> coefficients estimés ce lundi-là
        self.non_convergences = []    # lundis où l'optimisation n'a pas convergé
        self.nb_non_positives = 0     # valeurs <= 0 déjà signalées (pour ne pas répéter l'avertissement à chaque origine)

    def __repr__(self):
        return nom_modele(self.ordre, self.ordre_saisonnier)

    def coefficients(self, log_historique, lundi):
        """Les coefficients estimés sur les données jusqu'au lundi (inclus).

        Ils sont gardés en mémoire : les autres jours de la semaine les réutilisent sans
        réestimer. L'empreinte des données garantit qu'on ne réutilise jamais des
        coefficients estimés sur une autre série (autre ville, série modifiée...).
        """
        donnees = log_historique[:lundi]
        cle = (lundi, int(pd.util.hash_pandas_object(donnees).sum()))
        if cle not in self.memoire:
            resultat = ajuster(donnees, self.ordre, self.ordre_saisonnier)
            if not a_converge(resultat):
                self.non_convergences.append(lundi)
                warnings.warn(f"{self} {self.ville or ''} : l'optimisation n'a pas convergé le lundi "
                              f"{lundi.date()} ; ces coefficients servent quand même pour toute la semaine",
                              stacklevel=2)
            self.memoire[cle] = resultat.params
        return self.memoire[cle]

    def __call__(self, historique, horizon=HORIZON):
        """Prévisions de J+1 à J+horizon, en µg/m³, avec l'intervalle à 95 %.

        1. coefficients estimés le lundi de la semaine (sur les données jusqu'à ce lundi) ;
        2. filtre de Kalman sur tout l'historique avec ces coefficients fixés, sans réestimer ;
        3. prévision du log et de son intervalle, puis passage à l'exponentielle.
        """
        verifier_historique(historique)
        # On n'avertit que si le nombre de valeurs <= 0 a changé depuis la dernière origine.
        nb = int((historique <= 0).sum())
        log_historique = log_pm25(historique, self.ville, avertir=nb != self.nb_non_positives)
        self.nb_non_positives = nb
        coefficients = self.coefficients(log_historique, date_ajustement(historique.index[-1]))
        filtre = creer_modele(log_historique, self.ordre, self.ordre_saisonnier).filter(coefficients)
        prevision = filtre.get_forecast(horizon)
        bornes = prevision.conf_int(alpha=1 - self.niveau)    # tableau : colonne 0 = bas, colonne 1 = haut
        return pd.DataFrame({"prevision": np.exp(prevision.predicted_mean),
                             "borne_inf": np.exp(bornes[:, 0]),
                             "borne_sup": np.exp(bornes[:, 1])},
                            index=dates_cibles(historique, horizon))


def modeles_par_ville(ordres=ORDRES):
    """Un ModeleARIMA par ville, chacun avec son ordre : à mettre dans MODELES de validation.py."""
    return {ville: ModeleARIMA(ordre, ville=ville) for ville, ordre in ordres.items()}


def voisins(ordre):
    """Ordres voisins : p ou q changé de 1 (jamais négatif), d inchangé.

    On garde le même d, car l'AIC ne se compare qu'entre modèles ajustés sur les mêmes données.
    On ajoute la version avec une saison hebdomadaire (SARIMA, AR saisonnier d'ordre 1, période 7),
    piste proposée par la partie D (4.3).
    """
    p, d, q = ordre
    ordres = {(p, d, q)}
    for dp, dq in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        if p + dp >= 0 and q + dq >= 0:
            ordres.add((p + dp, d, q + dq))
    candidats = [(o, SANS_SAISON) for o in sorted(ordres)]
    candidats.append((ordre, (1, 0, 0, 7)))
    return candidats


def diagnostic(log_serie, ordre, ordre_saisonnier=SANS_SAISON, retards=(7, 14, 28)):
    """AIC, BIC, test de Ljung-Box sur les résidus et convergence d'un modèle.

    Ljung-Box : l'hypothèse de départ est que les résidus ne sont pas autocorrélés.
    Une p-valeur > 0,05 veut dire que le modèle a capté l'essentiel de la dépendance entre les jours.
    Les degrés de liberté sont diminués du nombre de coefficients ARMA (fonction de la partie D).
    """
    resultat = ajuster(log_serie, ordre, ordre_saisonnier)
    residus = pd.Series(resultat.resid).iloc[JOURS_IGNORES:]       # NaN les jours non mesurés
    nb_coefficients = ordre[0] + ordre[2] + ordre_saisonnier[0] + ordre_saisonnier[2]
    p_valeurs = ljung_box(residus, retards, nb_coefficients)
    return {"modele": nom_modele(ordre, ordre_saisonnier), "AIC": resultat.aic, "BIC": resultat.bic,
            **{f"Ljung-Box {r} j (p)": v for r, v in zip(retards, p_valeurs)},
            "converge": a_converge(resultat)}


def comparer_ordres(serie, fin_apprentissage, candidats):
    """Compare des modèles candidats par l'AIC, sur la série jusqu'à `fin_apprentissage` seulement.

    `fin_apprentissage` doit être au plus tard la première origine de la validation :
    le choix de l'ordre n'utilise alors aucune donnée de la période de test.
    Plus l'AIC est petit, meilleur est le modèle ; un écart de moins de 2 est négligeable.
    """
    log_serie = log_pm25(serie[:fin_apprentissage])
    table = pd.DataFrame([diagnostic(log_serie, o, s) for o, s in candidats]).sort_values("AIC")
    table.insert(2, "ecart_AIC", table["AIC"] - table["AIC"].min())
    return table.reset_index(drop=True)


if __name__ == "__main__":
    from .naifs import naif_saisonnier, persistance
    from .validation import COLONNES_PREVISIONS, evaluer, tables_finales

    # Série inventée : le log suit exactement un ARIMA(1, 1, 1) (AR = 0,6 ; MA = -0,8),
    # recentré autour de log(100), avec quelques jours manquants. On repasse à l'exponentielle
    # pour avoir des valeurs positives, de l'ordre de grandeur du PM2.5.
    rng = np.random.default_rng(1)
    n = 1500
    bruit = rng.normal(0, 0.1, n)
    variation = np.zeros(n)
    for t in range(1, n):
        variation[t] = 0.6 * variation[t - 1] + bruit[t] - 0.8 * bruit[t - 1]
    niveau = np.cumsum(variation)                   # d = 1 : le log est la somme des variations
    dates = pd.date_range("2015-01-01", periods=n, freq="D")
    serie = pd.Series(np.exp(np.log(100) + niveau - niveau.mean()), index=dates)
    serie.iloc[[200, 700, 701, 1300]] = np.nan

    # Contrôle 1 : sur cette série, l'ajustement retrouve les vrais coefficients.
    print("--- Contrôle 1 : coefficients retrouvés")
    resultat = ajuster(log_pm25(serie), (1, 1, 1))
    print(resultat.params.round(3))
    assert a_converge(resultat)
    assert abs(resultat.params[0] - 0.6) < 0.1 and abs(resultat.params[1] + 0.8) < 0.1

    # Contrôle 2 : forme de la sortie. 7 lignes aux bonnes dates, bornes autour de la prévision,
    # tout est positif, et l'intervalle s'élargit avec l'horizon.
    print("--- Contrôle 2 : prévision et intervalle")
    modele = ModeleARIMA((1, 1, 1))
    origine = pd.Timestamp("2018-06-13")       # un mercredi
    prevision = modele(serie[:origine])
    print(prevision.round(1))
    assert list(prevision.columns) == ["prevision", "borne_inf", "borne_sup"]
    assert prevision.index.equals(dates_cibles(serie[:origine]))
    assert (prevision["borne_inf"] < prevision["prevision"]).all()
    assert (prevision["prevision"] < prevision["borne_sup"]).all() and (prevision > 0).all().all()
    largeur = prevision["borne_sup"] / prevision["borne_inf"]
    assert (np.diff(largeur) > 0).all()

    # Contrôle 3 : un seul ajustement par semaine. Du mercredi 13 au mardi 26 juin, il y a
    # deux nouveaux lundis (18 et 25) : 3 ajustements en tout, dont celui du lundi 11.
    print("--- Contrôle 3 : réajustement le lundi")
    for jour in pd.date_range("2018-06-14", "2018-06-26"):
        modele(serie[:jour])
    assert len(modele.memoire) == 3
    assert {cle[0] for cle in modele.memoire} == {pd.Timestamp(j) for j in ["2018-06-11", "2018-06-18", "2018-06-25"]}

    # Contrôle 4 : anti-fuite, à travers toute la validation. Le seul endroit où l'ARIMA pourrait
    # utiliser le futur est sa mémoire de coefficients : on passe donc deux fois par la validation
    # avec le MÊME modèle, d'abord sur la vraie série, puis sur une série où tout ce qui suit
    # le mardi 15 janvier 2019 est remplacé par 9999. Les prévisions (et les bornes) faites
    # depuis une origine <= 15 janvier ne doivent pas bouger ; les suivantes, si.
    print("--- Contrôle 4 : modification des valeurs futures")
    coupure = pd.Timestamp("2019-01-15")
    modifiee = serie.copy()
    modifiee[modifiee.index > coupure] = 9999.0
    meme_modele = {"arima": {"Test": ModeleARIMA((1, 1, 1))}}
    avant, _ = evaluer({"Test": serie}, "2019-01-01", "2019-01-31", meme_modele)
    apres, _ = evaluer({"Test": modifiee}, "2019-01-01", "2019-01-31", meme_modele)
    jusqu_a_coupure = avant["date_origine"] <= coupure
    colonnes = ["prevision", "borne_inf", "borne_sup"]
    assert avant.loc[jusqu_a_coupure, colonnes].equals(apres.loc[jusqu_a_coupure, colonnes])
    assert not avant.loc[~jusqu_a_coupure, "prevision"].equals(apres.loc[~jusqu_a_coupure, "prevision"])

    # Contrôle 5 : jour d'origine non mesuré. La prévision existe quand même (le filtre
    # repart du dernier jour mesuré) et l'intervalle est plus large qu'avec la mesure.
    print("--- Contrôle 5 : jour manquant à l'origine")
    avec_trou = serie[:origine].copy()
    avec_trou.iloc[-1] = np.nan
    prevision_trou = modele(avec_trou)
    assert prevision_trou.notna().all().all()
    assert (prevision_trou["borne_sup"] / prevision_trou["borne_inf"]
            > prevision["borne_sup"] / prevision["borne_inf"]).all()

    # Contrôle 6 : couverture. Quand le modèle est le bon, l'intervalle à 95 % doit contenir
    # la valeur observée environ 95 fois sur 100 (ici à J+1, sur 140 origines).
    print("--- Contrôle 6 : couverture de l'intervalle à 95 %")
    dedans = []
    for jour in pd.date_range("2018-07-01", periods=140):
        p = modele(serie[:jour]).iloc[0]
        observe = serie.get(jour + pd.Timedelta(days=1))
        if pd.notna(observe):
            dedans.append(p["borne_inf"] <= observe <= p["borne_sup"])
    print(f"couverture à J+1 : {np.mean(dedans):.0%} sur {len(dedans)} jours")
    assert 0.88 <= np.mean(dedans) <= 1.0

    # Contrôle 7 : comparaison des voisins par AIC et diagnostic des résidus.
    # Le vrai modèle (1, 1, 1) doit être parmi les meilleurs (écart d'AIC < 2) et ses
    # résidus ne doivent plus être autocorrélés.
    print("--- Contrôle 7 : comparaison par AIC et Ljung-Box")
    table = comparer_ordres(serie, pd.Timestamp("2018-12-31"), voisins((1, 1, 1)))
    print(table.round(3).to_string(index=False))
    vrai = table[table["modele"] == "ARIMA(1, 1, 1)"].iloc[0]
    assert vrai["ecart_AIC"] < 2 and vrai["Ljung-Box 14 j (p)"] > 0.05

    # Contrôle 8 : branché dans la validation, avec les naïfs. L'ARIMA remplit les bornes,
    # les naïfs les laissent vides, et les colonnes restent celles du contrat.
    print("--- Contrôle 8 : validation avec les trois modèles")
    modeles = {"persistance": persistance, "naif_saisonnier": naif_saisonnier,
               "arima": {"Test": ModeleARIMA((1, 1, 1))}}
    resultats, scores = evaluer({"Test": serie}, "2019-01-01", "2019-01-31", modeles)
    previsions, _, _ = tables_finales(resultats, scores)
    assert list(previsions.columns) == COLONNES_PREVISIONS
    est_arima = previsions["modele"] == "arima"
    assert previsions.loc[est_arima, ["borne_inf", "borne_sup"]].notna().all().all()
    assert previsions.loc[~est_arima, ["borne_inf", "borne_sup"]].isna().all().all()
    print(scores.pivot(index="horizon", columns="modele", values="mae").round(1))

    # Contrôle 9 : valeurs <= 0. Elles sont traitées comme manquantes, la prévision existe,
    # et un seul avertissement (avec le nombre et la ville) est émis tant que ce nombre ne change pas.
    print("--- Contrôle 9 : valeurs <= 0")
    avec_zeros = serie.copy()
    avec_zeros[[pd.Timestamp("2018-05-02"), pd.Timestamp("2018-05-20")]] = [0.0, -3.0]
    modele_zeros = ModeleARIMA((1, 1, 1), ville="Test")
    with warnings.catch_warnings(record=True) as recus:
        warnings.simplefilter("always")
        p1 = modele_zeros(avec_zeros[:origine])
        modele_zeros(avec_zeros[:origine + pd.Timedelta(days=1)])    # même nombre : pas de nouvel avertissement
    messages = [str(w.message) for w in recus]
    print(messages)
    assert len(messages) == 1 and "Test : 2 valeur(s) <= 0" in messages[0]
    assert p1.notna().all().all()

    # Contrôle 10 : non-convergence. On simule un optimiseur qui ne converge pas :
    # un avertissement nomme le lundi, et ce lundi est noté dans non_convergences.
    print("--- Contrôle 10 : non-convergence signalée")
    from unittest import mock
    modele_nc = ModeleARIMA((1, 1, 1), ville="Test")
    with mock.patch(f"{__name__}.a_converge", return_value=False), \
            warnings.catch_warnings(record=True) as recus:
        warnings.simplefilter("always")
        modele_nc(serie[:origine])
    messages = [str(w.message) for w in recus if "pas convergé" in str(w.message)]
    print(messages)
    assert len(messages) == 1 and "2018-06-11" in messages[0]
    assert modele_nc.non_convergences == [pd.Timestamp("2018-06-11")]

    print("\nLes 10 contrôles sont passés.")
