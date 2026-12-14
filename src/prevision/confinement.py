"""Impact du confinement de 2020 sur la qualité des prévisions (tâche F5).

On compare les erreurs des modèles sur quatre fenêtres de dates cibles :
- « 2019 » : du 2019-01-01 au 2019-12-31 (référence, déjà étudiée en F2 à F4) ;
- « 2019 même période » : les dates calendaires de « 2020 confinement », un an plus tôt
  (du 2019-03-25 au 2019-07-01 à Delhi, au 2019-06-30 à Chennai), pour comparer des saisons
  identiques ;
- « 2020 avant » : du 2020-01-01 au 2020-03-24 ;
- « 2020 confinement » : du 2020-03-25 (début du confinement national) à la dernière
  date mesurée de la ville (Delhi : 2020-07-01, Chennai : 2020-06-30).

Rien n'est exclu ni remplacé : chaque origine garde tout son passé réel. Les premières
origines d'une fenêtre se trouvent donc dans la fenêtre précédente (jusqu'à 7 jours avant),
comme le ferait un prévisionniste qui travaille au jour le jour.

On réutilise evaluer() de validation.py, appelée ville par ville : chaque ville a ainsi sa
propre date de fin, sans modifier validation.py.

Auto-test sur des séries inventées, depuis la racine du dépôt :
    py -m src.prevision.confinement
Étude sur les vraies données (rien n'est écrit sur le disque) :
    py -m src.prevision.confinement --donnees-reelles
"""

import sys

import numpy as np
import pandas as pd

from .validation import MODELES, evaluer

DEBUT_CONFINEMENT = pd.Timestamp("2020-03-25")
HORIZONS_ECARTS = (1, 4, 7)
COLONNES = ["ville", "fenetre", "modele", "horizon", "mae", "rmse", "mape", "n"]

# Valeurs déjà obtenues sur 2019 (F3 et F4) : la fenêtre « 2019 » doit les redonner.
MAE_2019 = {("Delhi", "arima", 1): 27.9, ("Delhi", "arima", 7): 43.9,
            ("Delhi", "holt_winters", 1): 28.1, ("Delhi", "holt_winters", 7): 50.8,
            ("Chennai", "arima", 1): 12.3, ("Chennai", "arima", 7): 15.4,
            ("Chennai", "holt_winters", 1): 13.1, ("Chennai", "holt_winters", 7): 18.7}
N_2019 = {"Delhi": 365, "Chennai": 323}


def fenetres(serie):
    """Les quatre fenêtres de dates cibles d'une ville : {nom: (début, fin)}.

    « 2020 confinement » s'arrête à la dernière date de la série de la ville ;
    « 2019 même période » couvre les mêmes dates calendaires, un an plus tôt.
    """
    un_an = pd.DateOffset(years=1)
    fin = serie.index[-1]
    return {"2019": (pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31")),
            "2019 même période": (DEBUT_CONFINEMENT - un_an, fin - un_an),
            "2020 avant": (pd.Timestamp("2020-01-01"), DEBUT_CONFINEMENT - pd.Timedelta(days=1)),
            "2020 confinement": (DEBUT_CONFINEMENT, fin)}


def verifier_fenetres(series, fenetres_de=fenetres):
    """Vérifie, avant tout calcul, que chaque fenêtre de chaque ville a son début avant sa fin.

    C'est le cas, par exemple, d'une ville dont la série s'arrête avant le début du
    confinement : « 2020 confinement » irait du 25/03/2020 à une date antérieure.
    On échoue clairement, sans sauter de fenêtre.
    """
    for ville, serie in series.items():
        inversees = [f"{nom} (du {debut.date()} au {fin.date()})"
                     for nom, (debut, fin) in fenetres_de(serie).items() if debut > fin]
        if inversees:
            raise ValueError(f"{ville} : la série s'arrête le {serie.index[-1].date()} ; "
                             f"fenêtre(s) dont le début est après la fin : {', '.join(inversees)}")


def scores_par_fenetre(series, modeles=MODELES, fenetres_de=fenetres):
    """MAE, RMSE, MAPE et n par ville, fenêtre, modèle et horizon.

    evaluer() est appelée pour chaque ville et chaque fenêtre séparément : les modèles sont
    jugés sur les mêmes couples (origine, horizon) à l'intérieur de chaque ville et fenêtre.
    Renvoie (scores, resultats) : les scores et les prévisions ligne par ligne.
    """
    verifier_fenetres(series, fenetres_de)     # toutes les villes, avant le moindre calcul
    morceaux_scores, morceaux_resultats = [], []
    for ville, serie in series.items():
        for nom, (debut, fin) in fenetres_de(serie).items():
            print(f"{ville}, fenêtre {nom} : cibles du {debut.date()} au {fin.date()}")
            resultats, scores = evaluer({ville: serie}, debut, fin, modeles)
            morceaux_scores.append(scores.assign(fenetre=nom))
            morceaux_resultats.append(resultats.assign(fenetre=nom))
    scores = pd.concat(morceaux_scores, ignore_index=True)[COLONNES]
    return scores, pd.concat(morceaux_resultats, ignore_index=True)


def ecarts_a_la_persistance(scores, horizons=HORIZONS_ECARTS):
    """Écart relatif de la MAE de chaque modèle à celle de la persistance, en %.

    ecart = (MAE du modèle - MAE de la persistance) / MAE de la persistance x 100,
    calculé dans la même ville, la même fenêtre et au même horizon.
    Négatif : le modèle fait mieux que la persistance ; positif : moins bien.
    On ajoute la MAPE de la persistance, pour comparer des erreurs relatives entre fenêtres
    dont les niveaux de PM2.5 diffèrent.
    """
    choisis = scores[scores["horizon"].isin(horizons)]
    persistance = (choisis[choisis["modele"] == "persistance"].set_index(["ville", "fenetre", "horizon"])
                   [["mae", "mape"]].rename(columns={"mae": "mae_persistance", "mape": "mape_persistance"}))
    ecarts = choisis.join(persistance, on=["ville", "fenetre", "horizon"])
    ecarts["ecart_pct"] = 100 * (ecarts["mae"] - ecarts["mae_persistance"]) / ecarts["mae_persistance"]
    return ecarts[["ville", "fenetre", "modele", "horizon", "mae", "mae_persistance", "ecart_pct", "mape_persistance"]]


def qualite_des_donnees(mesures, series, fenetres_de=fenetres, polluant="PM2.5"):
    """Nombre de jours manquants, imputés et exclus dans chaque fenêtre (sur les dates cibles).

    - sans_mesure : pas de valeur du tout dans mesures.csv ;
    - imputees : valeur reconstituée au prétraitement (serie_journaliere la retire) ;
    - exclues : valeur jugée fausse au prétraitement (serie_journaliere la retire) ;
    - vides : jours vides dans la série réellement utilisée par les modèles.
    Une cible vide n'est pas évaluée. Dans l'historique, un jour vide est sauté par la
    persistance, laissé non observé par l'ARIMA et comblé avec le passé par Holt-Winters.
    """
    lignes = []
    for ville, serie in series.items():
        brut = mesures[(mesures["ville"] == ville) & (mesures["polluant"] == polluant)].set_index("date")
        for nom, (debut, fin) in fenetres_de(serie).items():
            fenetre = brut[debut:fin]
            lignes.append({"ville": ville, "fenetre": nom, "jours": len(serie[debut:fin]),
                           "sans_mesure": int(fenetre["valeur"].isna().sum()),
                           "imputees": int(fenetre["imputee"].sum()),
                           "exclues": int(fenetre["exclue"].sum()),
                           "vides": int(serie[debut:fin].isna().sum())})
    return pd.DataFrame(lignes)


def signaler(qualite, fenetres_signalees=("2020 avant", "2020 confinement")):
    """Affiche un message pour chaque fenêtre 2020 qui contient des jours vides, imputés ou exclus.

    Les fenêtres de 2019 ne sont pas signalées. Renvoie la liste des messages affichés.
    """
    messages = []
    a_signaler = qualite[qualite["fenetre"].isin(fenetres_signalees)]
    for _, ligne in a_signaler.iterrows():
        if ligne[["sans_mesure", "imputees", "exclues", "vides"]].sum() > 0:
            messages.append(f"Attention : {ligne['ville']}, fenêtre {ligne['fenetre']} : {ligne['vides']} jour(s) "
                            f"vide(s) sur {ligne['jours']} ({ligne['sans_mesure']} sans mesure, "
                            f"{ligne['imputees']} imputé(s), {ligne['exclues']} exclu(s) au prétraitement)")
            print(messages[-1])
    return messages


def verifier_2019(scores, mae_attendues=MAE_2019, n_attendus=N_2019):
    """Contrôle : la fenêtre 2019 redonne les MAE (à 0,1 près) et les n déjà obtenus en F3 et F4.

    Seuls les modèles et villes présents dans `scores` sont vérifiés.
    """
    s2019 = scores[scores["fenetre"] == "2019"].set_index(["ville", "modele", "horizon"]).sort_index()
    for cle, attendue in mae_attendues.items():
        if cle in s2019.index:
            obtenue = round(s2019.loc[cle, "mae"], 1)
            assert obtenue == attendue, f"2019 {cle} : MAE {obtenue} au lieu de {attendue}"
    for ville, n in n_attendus.items():
        if ville in s2019.index.get_level_values("ville"):
            assert (s2019.loc[ville, "n"] == n).all(), f"2019 {ville} : n différent de {n}"


def verifier_somme_n(series, scores, modeles=MODELES, fenetres_de=fenetres):
    """Contrôle : n(2020 avant) + n(2020 confinement) = n de 2020 évalué en un seul bloc.

    Les deux fenêtres découpent les dates cibles de 2020 sans trou ni chevauchement, et la
    prévision d'une origine ne dépend pas de la fenêtre : les couples évalués doivent donc
    se répartir exactement entre les deux fenêtres. Renvoie le tableau de comparaison.
    """
    en_2020 = scores[scores["fenetre"].isin(["2020 avant", "2020 confinement"])]
    somme = en_2020.groupby(["ville", "modele", "horizon"])["n"].sum()
    blocs = []
    for ville, serie in series.items():
        # le bloc va du début de « 2020 avant » à la fin de « 2020 confinement »
        debut, fin = fenetres_de(serie)["2020 avant"][0], fenetres_de(serie)["2020 confinement"][1]
        print(f"{ville}, 2020 en un seul bloc : cibles du {debut.date()} au {fin.date()}")
        _, scores_bloc = evaluer({ville: serie}, debut, fin, modeles)
        blocs.append(scores_bloc)
    bloc = pd.concat(blocs).set_index(["ville", "modele", "horizon"])["n"]
    comparaison = pd.DataFrame({"n_deux_fenetres": somme, "n_un_bloc": bloc})
    assert (comparaison["n_deux_fenetres"] == comparaison["n_un_bloc"]).all(), comparaison
    return comparaison


def etude_reelle(chemin_mesures="data/processed/mesures.csv", villes=("Delhi", "Chennai"), modeles=MODELES):
    """Étude complète sur les vraies données, en mémoire : rien n'est écrit sur le disque."""
    from src.series.preparation import charger_mesures, serie_journaliere

    mesures = charger_mesures(chemin_mesures)
    series = {ville: serie_journaliere(mesures, ville) for ville in villes}

    qualite = qualite_des_donnees(mesures, series)
    signaler(qualite)
    scores, _ = scores_par_fenetre(series, modeles)
    verifier_2019(scores)
    comparaison = verifier_somme_n(series, scores, modeles)
    return {"qualite": qualite, "scores": scores, "ecarts": ecarts_a_la_persistance(scores),
            "somme_n": comparaison}


if __name__ == "__main__" and "--donnees-reelles" in sys.argv:
    pd.set_option("display.width", 250)
    etude = etude_reelle()
    print("\n=== Qualité des données (dates cibles)\n", etude["qualite"].to_string(index=False))
    print("\n=== Scores\n", etude["scores"].round(2).to_string(index=False))
    print("\n=== Écart à la persistance (%)\n", etude["ecarts"].round(1).to_string(index=False))
    print("\nContrôles passés : fenêtre 2019 identique aux résultats précédents, somme des n de 2020 juste.")

elif __name__ == "__main__":
    from .naifs import naif_saisonnier, persistance
    from .holtwinters import ModeleHoltWinters

    # Séries inventées de deux villes qui ne finissent pas le même jour, comme Delhi et Chennai.
    # Fenêtres raccourcies pour aller vite : février, mars avant le 25, puis jusqu'à la fin.
    rng = np.random.default_rng(0)
    dates = pd.date_range("2018-10-01", "2019-04-20", freq="D")
    a = pd.Series(np.exp(np.log(80) + np.cumsum(rng.normal(0, 0.05, len(dates)))), index=dates)
    b = pd.Series(np.exp(np.log(40) + np.cumsum(rng.normal(0, 0.05, len(dates)))), index=dates)[:"2019-04-19"]
    b[["2019-02-10", "2019-03-30"]] = np.nan
    series = {"A": a, "B": b}

    # « 2019 même période » est ici une sous-fenêtre de « 2019 » (comme sur les vraies données),
    # qui contient le jour manquant du 10 février de la ville B.
    MEME_PERIODE = (pd.Timestamp("2019-02-04"), pd.Timestamp("2019-02-20"))

    def fenetres_test(serie):
        return {"2019": (pd.Timestamp("2019-02-01"), pd.Timestamp("2019-02-28")),
                "2019 même période": MEME_PERIODE,
                "2020 avant": (pd.Timestamp("2019-03-01"), pd.Timestamp("2019-03-24")),
                "2020 confinement": (pd.Timestamp("2019-03-25"), serie.index[-1])}

    modeles = {"persistance": persistance, "naif_saisonnier": naif_saisonnier,
               "holt_winters": {"A": ModeleHoltWinters(), "B": ModeleHoltWinters()}}

    # Contrôle 1 : chaque ville a ses 4 fenêtres et garde sa propre fin ; les colonnes sont
    # celles attendues ; une fenêtre incluse dans une autre (« 2019 même période » dans « 2019 »)
    # redonne exactement les mêmes n et MAE que les jours correspondants de la grande fenêtre.
    print("--- Contrôle 1 : fenêtres et fin propre à chaque ville")
    scores, resultats = scores_par_fenetre(series, modeles, fenetres_test)
    assert list(scores.columns) == COLONNES
    assert (scores.groupby("ville")["fenetre"].nunique() == 4).all()
    derniere_cible = resultats.groupby("ville")["date_cible"].max()
    assert derniere_cible["A"] == pd.Timestamp("2019-04-20") and derniere_cible["B"] == pd.Timestamp("2019-04-19")
    cles = ["ville", "modele", "horizon"]
    sous = resultats[(resultats["fenetre"] == "2019") & resultats["evaluee"]
                     & resultats["date_cible"].between(*MEME_PERIODE)]
    recalcul = (sous.assign(erreur=(sous["prevision"] - sous["observe"]).abs())
                .groupby(cles).agg(n=("erreur", "size"), mae=("erreur", "mean")))
    direct = scores[scores["fenetre"] == "2019 même période"].set_index(cles)[["n", "mae"]].loc[recalcul.index]
    assert (recalcul["n"] == direct["n"]).all() and np.allclose(recalcul["mae"], direct["mae"])

    # Contrôle 2 : les premières origines d'une fenêtre sont dans la fenêtre précédente
    # (7 jours avant son début), avec tout leur passé réel.
    print("--- Contrôle 2 : origines dans la fenêtre précédente")
    confinement = resultats[resultats["fenetre"] == "2020 confinement"]
    assert confinement["date_origine"].min() == pd.Timestamp("2019-03-18")
    assert (confinement["date_cible"] >= pd.Timestamp("2019-03-25")).all()

    # Contrôle 3 : somme des n des deux dernières fenêtres = n du bloc entier.
    print("--- Contrôle 3 : somme des n")
    comparaison = verifier_somme_n(series, scores, modeles, fenetres_test)
    print(comparaison.head(4))

    # Contrôle 4 : écarts à la persistance. Celui de la persistance vaut 0 ; un calcul à la main
    # redonne celui d'un autre modèle.
    print("--- Contrôle 4 : écarts à la persistance")
    ecarts = ecarts_a_la_persistance(scores)
    assert (ecarts.loc[ecarts["modele"] == "persistance", "ecart_pct"] == 0).all()
    ligne = ecarts[(ecarts["ville"] == "A") & (ecarts["fenetre"] == "2019")
                   & (ecarts["modele"] == "holt_winters") & (ecarts["horizon"] == 4)].iloc[0]
    s = scores.set_index(["ville", "fenetre", "modele", "horizon"])["mae"]
    attendu = 100 * (s["A", "2019", "holt_winters", 4] - s["A", "2019", "persistance", 4]) / s["A", "2019", "persistance", 4]
    assert np.isclose(ligne["ecart_pct"], attendu)
    assert set(ecarts["horizon"]) == set(HORIZONS_ECARTS)

    # Contrôle 5 : comptage des jours vides, imputés et exclus, avec une table au format de mesures.csv.
    print("--- Contrôle 5 : qualité des données")
    mesures = pd.DataFrame({"ville": "B", "polluant": "PM2.5", "date": b.index, "valeur": b.values,
                            "imputee": False, "exclue": False})
    mesures.loc[mesures["date"] == pd.Timestamp("2019-03-30"), ["valeur", "exclue"]] = [12.0, True]
    mesures.loc[mesures["date"] == pd.Timestamp("2019-03-05"), "imputee"] = True
    qualite = qualite_des_donnees(mesures, {"B": b}, fenetres_test).set_index("fenetre")
    assert qualite.loc["2019", ["sans_mesure", "vides"]].tolist() == [1, 1]
    assert qualite.loc["2019 même période", ["sans_mesure", "vides"]].tolist() == [1, 1]
    assert qualite.loc["2020 avant", "imputees"] == 1
    assert qualite.loc["2020 confinement", ["exclues", "vides", "sans_mesure"]].tolist() == [1, 1, 0]
    # Seules les fenêtres 2020 sont signalées : pas « 2019 » ni « 2019 même période », malgré leur trou.
    messages = signaler(qualite.reset_index())
    assert len(messages) == 2 and all("2020" in m and "2019" not in m for m in messages)

    # Contrôle 6 : verifier_2019 sait échouer. On renomme la ville A en « Delhi » et on attend
    # exprès de mauvaises valeurs : une MAE fausse, puis un n faux, doivent être détectés.
    print("--- Contrôle 6 : le contrôle 2019 sait échouer")
    faux = scores.assign(ville=scores["ville"].replace({"A": "Delhi"}))
    vraie_mae = round(faux.set_index(["ville", "fenetre", "modele", "horizon"]).loc[("Delhi", "2019", "persistance", 1), "mae"], 1)
    verifier_2019(faux, mae_attendues={("Delhi", "persistance", 1): vraie_mae}, n_attendus={})   # bonnes valeurs : passe
    for mae_attendues, n_attendus, message in [({("Delhi", "persistance", 1): vraie_mae + 1}, {}, "MAE"),
                                               ({}, {"Delhi": 1}, "n différent")]:
        try:
            verifier_2019(faux, mae_attendues, n_attendus)
            echec_detecte = False
        except AssertionError as erreur:
            echec_detecte = message in str(erreur)
        assert echec_detecte, f"verifier_2019 n'a pas détecté : {message}"

    # Contrôle 7 : une ville dont la série s'arrête avant le début du confinement (ici le
    # 25/03/2019 des fenêtres de test) est refusée avant le moindre calcul, avec son nom
    # et sa dernière date dans le message.
    print("--- Contrôle 7 : série qui s'arrête avant le confinement")
    appels = []
    def persistance_comptee(historique, horizon=7):
        appels.append(historique.index[-1])
        return persistance(historique, horizon)
    courte = a[:"2019-03-10"]
    try:
        scores_par_fenetre({"A": a, "Courte": courte}, {"persistance": persistance_comptee}, fenetres_test)
        raise AssertionError("la ville Courte aurait dû être refusée")
    except ValueError as erreur:
        print(erreur)
        assert "Courte" in str(erreur) and "2019-03-10" in str(erreur) and "2020 confinement" in str(erreur)
    assert appels == []      # rien n'a été calculé, même pour la ville A

    print("\nLes 7 contrôles sont passés.")
