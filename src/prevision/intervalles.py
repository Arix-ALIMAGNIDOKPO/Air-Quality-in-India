"""Couverture des intervalles de prévision à 95 % de l'ARIMA, et élargissement calibré (tâche F6).

1. Couverture : part des valeurs observées comprises entre borne_inf et borne_sup, par ville,
   fenêtre et horizon. Un intervalle à 95 % bien réglé contient l'observation 95 fois sur 100.
2. Élargissement : l'intervalle de l'ARIMA est symétrique en log autour de log(prévision) :
       log(borne) = log(prévision) ± d      (d : demi-largeur en log)
   On le multiplie par un facteur k, propre à chaque ville et horizon :
       borne élargie = prévision x exp(± k x d)
   k est le quantile à 95 % de |log(observé / prévision)| / d, calculé sur la fenêtre de
   calibration seule (cibles du 2018-01-01 au 2018-12-25, toutes connues à l'origine
   2018-12-25, première origine de 2019). Aucune donnée de 2019 ou 2020 ne sert à fixer k.
3. On évalue ensuite les bornes élargies hors échantillon : 2019, « 2020 avant » et
   « 2020 confinement » (fenêtres reprises de confinement.py).

Auto-test sur des séries inventées, depuis la racine du dépôt :
    py -m src.prevision.intervalles
Étude sur les vraies données (rien n'est écrit sur le disque) :
    py -m src.prevision.intervalles --donnees-reelles
"""

import sys

import numpy as np
import pandas as pd

from . import arima
from .confinement import fenetres, scores_par_fenetre

NIVEAU = 0.95
CALIBRATION = "2018 (calibration)"
DEBUT_CALIBRATION, FIN_CALIBRATION = pd.Timestamp("2018-01-01"), pd.Timestamp("2018-12-25")
FENETRES_TEST = ("2019", "2020 avant", "2020 confinement")


def fenetres_intervalles(serie):
    """Fenêtres de dates cibles : la calibration 2018, puis 2019 et les deux fenêtres 2020.

    Les trois dernières viennent de confinement.fenetres(), sans modification ;
    « 2019 même période » n'est pas utilisée ici.
    """
    toutes = fenetres(serie)
    return {CALIBRATION: (DEBUT_CALIBRATION, FIN_CALIBRATION),
            **{nom: toutes[nom] for nom in FENETRES_TEST}}


def previsions_arima(series, modeles_arima=None, fenetres_de=fenetres_intervalles):
    """Prévisions de l'ARIMA (avec bornes à 95 %) ligne par ligne, pour chaque ville et fenêtre.

    Réutilise scores_par_fenetre() de confinement.py, avec l'ARIMA seul. Chaque origine garde
    son passé réel ; les coefficients sont réestimés chaque lundi, comme en F3.
    """
    if modeles_arima is None:
        modeles_arima = arima.modeles_par_ville(arima.ORDRES)
    _, resultats = scores_par_fenetre(series, {"arima": modeles_arima}, fenetres_de)
    return resultats


def valeurs_utilisables(resultats):
    """Garde les lignes où l'observé est > 0 et où prévision et bornes existent.

    Une observation vide (jour non mesuré ou exclu) ou <= 0 (log impossible) est écartée.
    Choix assumé : un PM2.5 <= 0 est une mesure invalide, traitée comme manquante (comme dans
    log_pm25), donc écartée du calibrage ET de la couverture, et comptée dans `ecartees` pour
    être signalée ; les vraies séries de Delhi et Chennai n'ont d'ailleurs aucune valeur <= 0.
    Renvoie (lignes gardées, comptage des lignes écartées par ville et fenêtre).
    """
    vide = resultats["observe"].isna()
    non_positif = resultats["observe"] <= 0                          # False pour les NaN
    sans_bornes = resultats[["prevision", "borne_inf", "borne_sup"]].isna().any(axis=1)
    ecartees = (pd.DataFrame({"ville": resultats["ville"], "fenetre": resultats["fenetre"],
                              "observe_vide": vide, "observe_negatif_ou_nul": non_positif,
                              "sans_bornes": sans_bornes & ~vide & ~non_positif})
                .groupby(["ville", "fenetre"], sort=False).sum().reset_index())
    gardees = resultats[~vide & ~non_positif & ~sans_bornes].copy()
    return gardees, ecartees


def demi_largeur_log(lignes, inf="borne_inf", sup="borne_sup"):
    """Demi-largeur de l'intervalle en log : d = (log(borne_sup) - log(borne_inf)) / 2.

    Vérifie au passage que l'intervalle est bien symétrique en log autour de log(prévision),
    condition pour que l'élargissement « prévision x exp(± k x d) » ait un sens.
    """
    centre, bas, haut = np.log(lignes["prevision"]), np.log(lignes[inf]), np.log(lignes[sup])
    if not np.allclose(centre - bas, haut - centre, rtol=1e-6, atol=1e-9):
        raise ValueError("intervalle non symétrique en log autour de la prévision")
    return (haut - bas) / 2


def couverture(lignes, inf="borne_inf", sup="borne_sup"):
    """Couverture (en %), nombre de cas et largeur médiane (en µg/m³) par ville, fenêtre et horizon."""
    dedans = (lignes["observe"] >= lignes[inf]) & (lignes["observe"] <= lignes[sup])
    largeur = lignes[sup] - lignes[inf]
    cles = [lignes["ville"], lignes["fenetre"], lignes["horizon"]]
    return pd.DataFrame({"couverture_pct": 100 * dedans.groupby(cles, sort=False).mean(),
                         "n": dedans.groupby(cles, sort=False).size(),
                         "largeur_mediane": largeur.groupby(cles, sort=False).median()}).reset_index()


def calibrer_k(lignes, fenetre=CALIBRATION, niveau=NIVEAU):
    """Facteur k par ville et horizon, calculé sur la seule fenêtre de calibration.

    Pour chaque prévision : rapport = |log(observé / prévision)| / d.
    Si rapport <= 1, l'observé est dans l'intervalle d'origine. k est le quantile à 95 % de
    ces rapports : avec k x d comme demi-largeur, 95 % des cas de calibration sont couverts.
    """
    calibration = lignes[lignes["fenetre"] == fenetre]
    if calibration.empty:
        raise ValueError(f"aucune ligne dans la fenêtre de calibration « {fenetre} »")
    rapport = np.abs(np.log(calibration["observe"] / calibration["prevision"])) / demi_largeur_log(calibration)
    return rapport.groupby([calibration["ville"], calibration["horizon"]]).quantile(niveau).rename("k").reset_index()


def elargir(lignes, k):
    """Ajoute les bornes élargies : prévision x exp(± k x d), avec le k de la ville et de l'horizon."""
    avec_k = lignes.merge(k, on=["ville", "horizon"], how="left")
    if avec_k["k"].isna().any():
        raise ValueError("pas de k pour certaines villes ou horizons")
    d = demi_largeur_log(avec_k)
    avec_k["borne_inf_k"] = avec_k["prevision"] * np.exp(-avec_k["k"] * d)
    avec_k["borne_sup_k"] = avec_k["prevision"] * np.exp(avec_k["k"] * d)
    return avec_k


def comparer(lignes, k):
    """Couverture et largeur médiane avant et après élargissement, par ville, fenêtre et horizon."""
    elargies = elargir(lignes, k)
    avant = couverture(elargies)
    apres = couverture(elargies, "borne_inf_k", "borne_sup_k")
    table = avant.merge(apres, on=["ville", "fenetre", "horizon", "n"], suffixes=("_avant", "_apres"))
    return table.merge(k, on=["ville", "horizon"])


def signaler(ecartees):
    """Affiche le nombre d'observations écartées (vides ou <= 0) par ville et fenêtre."""
    for _, ligne in ecartees.iterrows():
        total = ligne["observe_vide"] + ligne["observe_negatif_ou_nul"] + ligne["sans_bornes"]
        if total > 0:
            print(f"Écartées : {ligne['ville']}, {ligne['fenetre']} : {ligne['observe_vide']} observé(s) vide(s), "
                  f"{ligne['observe_negatif_ou_nul']} observé(s) <= 0, {ligne['sans_bornes']} sans bornes "
                  "(lignes prévision x horizon)")


def etudier(series, modeles_arima=None, fenetres_de=fenetres_intervalles):
    """Chaîne complète : prévisions, tri des valeurs utilisables, k sur la calibration, comparaison."""
    resultats = previsions_arima(series, modeles_arima, fenetres_de)
    lignes, ecartees = valeurs_utilisables(resultats)
    signaler(ecartees)
    k = calibrer_k(lignes)
    return {"lignes": lignes, "ecartees": ecartees, "k": k, "comparaison": comparer(lignes, k)}


if __name__ == "__main__" and "--donnees-reelles" in sys.argv:
    from src.series.preparation import charger_mesures, serie_journaliere

    pd.set_option("display.width", 250)
    mesures = charger_mesures("data/processed/mesures.csv")
    etude = etudier({ville: serie_journaliere(mesures, ville) for ville in ("Delhi", "Chennai")})
    print("\n=== Lignes écartées\n", etude["ecartees"].to_string(index=False))
    print("\n=== k (calibration 2018)\n", etude["k"].pivot(index="horizon", columns="ville", values="k").round(3))
    print("\n=== Couverture et largeur médiane, avant et après élargissement\n",
          etude["comparaison"].round(1).to_string(index=False))

elif __name__ == "__main__":
    rng = np.random.default_rng(0)

    def table_inventee(n, sigma, facteur_bornes, fenetre=CALIBRATION, ville="Test"):
        """Prévisions inventées : log(observé) = log(prévision) + bruit normal d'écart-type sigma,
        et bornes à ± facteur_bornes x 1,96 x sigma en log (facteur 1 : bornes exactes)."""
        prevision = rng.uniform(20, 200, n)
        observe = prevision * np.exp(rng.normal(0, sigma, n))
        d = facteur_bornes * 1.959964 * sigma
        return pd.DataFrame({"ville": ville, "fenetre": fenetre, "horizon": np.resize(np.arange(1, 8), n),
                             "prevision": prevision, "borne_inf": prevision * np.exp(-d),
                             "borne_sup": prevision * np.exp(d), "observe": observe})

    # Contrôle 1 : bruit normal connu, bornes exactes : couverture proche de 95 % à chaque horizon.
    print("--- Contrôle 1 : couverture sur un bruit normal connu")
    exacte = table_inventee(70000, 0.3, 1.0)
    cov = couverture(exacte)
    print(cov.round(2).to_string(index=False))
    assert cov["couverture_pct"].between(94, 96).all()

    # Contrôle 2 : bornes exactes -> k vaut 1 ; bornes deux fois trop étroites -> k vaut 2,
    # et une fois élargies elles couvrent de nouveau 95 % (sur un autre tirage que la calibration).
    print("--- Contrôle 2 : k = 1 si les bornes sont exactes")
    k_exact = calibrer_k(exacte)
    print(k_exact.round(3).to_string(index=False))
    assert np.allclose(k_exact["k"], 1, atol=0.03)
    etroites = table_inventee(70000, 0.3, 0.5)
    k_etroit = calibrer_k(etroites)
    assert np.allclose(k_etroit["k"], 2, atol=0.06)
    test = table_inventee(70000, 0.3, 0.5, fenetre="2019")
    assert couverture(test)["couverture_pct"].lt(70).all()                       # trop étroites avant
    apres = couverture(elargir(test, k_etroit), "borne_inf_k", "borne_sup_k")
    assert apres["couverture_pct"].between(94, 96).all()                        # ~95 % après

    # Contrôle 3 : valeurs écartées. Un observé vide et un observé nul sont retirés et comptés.
    print("--- Contrôle 3 : observés vides ou <= 0")
    petite = table_inventee(20, 0.3, 1.0)
    petite.loc[3, "observe"] = np.nan
    petite.loc[5, "observe"] = 0.0
    gardees, ecartees = valeurs_utilisables(petite)
    assert len(gardees) == 18
    assert ecartees[["observe_vide", "observe_negatif_ou_nul", "sans_bornes"]].iloc[0].tolist() == [1, 1, 0]
    signaler(ecartees)

    # Contrôle 4 : aucune donnée postérieure à la calibration ne sert à fixer k. Chaîne complète
    # avec un vrai ModeleARIMA sur une série inventée ; on remplace tout ce qui suit la fin de la
    # calibration par d'autres valeurs : k ne change pas (au bit près), les couvertures de 2019, si.
    print("--- Contrôle 4 : modifier 2019 ne change pas k")
    dates = pd.date_range("2016-01-01", "2019-03-31", freq="D")
    bruit = rng.normal(0, 0.1, len(dates))
    variation = np.zeros(len(dates))
    for t in range(1, len(dates)):
        variation[t] = 0.6 * variation[t - 1] + bruit[t] - 0.8 * bruit[t - 1]
    niveau = np.cumsum(variation)
    serie = pd.Series(np.exp(np.log(80) + niveau - niveau.mean()), index=dates)
    modifiee = serie.copy()
    modifiee[modifiee.index > FIN_CALIBRATION] *= np.exp(rng.normal(0, 1, (modifiee.index > FIN_CALIBRATION).sum()))

    def fenetres_courtes(s):
        return {CALIBRATION: (pd.Timestamp("2018-10-01"), FIN_CALIBRATION),
                "2019": (pd.Timestamp("2019-01-01"), pd.Timestamp("2019-03-31"))}

    etude_a = etudier({"Test": serie}, {"Test": arima.ModeleARIMA((1, 1, 1))}, fenetres_courtes)
    etude_b = etudier({"Test": modifiee}, {"Test": arima.ModeleARIMA((1, 1, 1))}, fenetres_courtes)
    assert etude_a["k"].equals(etude_b["k"])
    cov_a = etude_a["comparaison"].set_index(["fenetre", "horizon"])
    cov_b = etude_b["comparaison"].set_index(["fenetre", "horizon"])
    assert not cov_a.loc["2019", "couverture_pct_avant"].equals(cov_b.loc["2019", "couverture_pct_avant"])
    # sur cette série, le vrai modèle est un ARIMA(1, 1, 1) : les bornes sont presque justes, k proche de 1
    print(etude_a["k"].round(3).to_string(index=False))
    assert etude_a["k"]["k"].between(0.7, 1.4).all()

    print("\nLes 4 contrôles sont passés.")
