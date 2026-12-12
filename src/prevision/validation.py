"""Validation à origine glissante des modèles de prévision (tâche F2).

Principe : on se place à une date d'origine t. Le modèle ne reçoit que la série
jusqu'à t (incluse), il prévoit t+1 à t+7, et on compare ensuite aux valeurs observées.
On recommence en avançant l'origine d'un jour. La fenêtre d'apprentissage commence
toujours au début de la série et s'allonge à chaque origine.

Auto-test sur des séries inventées, depuis la racine du dépôt :
    py -m src.prevision.validation
"""

import numpy as np
import pandas as pd

from .naifs import HORIZON, naif_saisonnier, persistance
from .scores import COLONNES_SCORES, calculer_scores

# Les modèles comparés : un nom (colonne `modele` des tables) et la fonction qui prévoit.
MODELES = {"persistance": persistance, "naif_saisonnier": naif_saisonnier}

# Colonnes exactes des tables exportées (contrat de l'équipe pour previsions.csv).
COLONNES_PREVISIONS = ["ville", "modele", "date_origine", "date_cible", "horizon",
                       "prevision", "borne_inf", "borne_sup"]
COLONNES_DETAIL = ["ville", "modele", "date_origine", "date_cible", "horizon", "observe", "evaluee", "n"]


def origines(debut_cibles, fin_cibles, horizon=HORIZON):
    """Les dates d'origine nécessaires pour prévoir chaque jour de [debut, fin] à tous les horizons.

    Le premier jour est prévu à J+7 depuis l'origine debut - 7 jours ;
    le dernier jour est prévu à J+1 depuis l'origine fin - 1 jour.
    """
    return pd.date_range(debut_cibles - pd.Timedelta(days=horizon), fin_cibles - pd.Timedelta(days=1), freq="D")


def verifier_couverture(series, debut_cibles, fin_cibles, horizon=HORIZON):
    """Vérifie, avant tout calcul, que la série de chaque ville contient toutes les origines.

    Il faut la série de debut - horizon (première origine) à fin - 1 (dernière origine).
    On échoue clairement plutôt que de laisser une ville de côté sans rien dire.
    """
    debut, fin = pd.Timestamp(debut_cibles), pd.Timestamp(fin_cibles)
    premiere, derniere = debut - pd.Timedelta(days=horizon), fin - pd.Timedelta(days=1)
    for ville, serie in series.items():
        if serie.empty:
            raise ValueError(f"{ville} : la série est vide")
        if serie.index[0] > premiere or serie.index[-1] < derniere:
            raise ValueError(
                f"{ville} : la série va du {serie.index[0].date()} au {serie.index[-1].date()}, "
                f"mais les cibles du {debut.date()} au {fin.date()} demandent une série "
                f"du {premiere.date()} au {derniere.date()} au moins")


def origine_glissante(serie, ville, debut_cibles, fin_cibles, modeles=MODELES, horizon=HORIZON):
    """Prévisions de tous les modèles, origine par origine, pour les cibles de [debut, fin].

    Renvoie une ligne par (modèle, origine, horizon) dont la date cible est dans la période,
    avec la prévision et la valeur observée (NaN si la cible n'a pas été mesurée).
    """
    debut, fin = pd.Timestamp(debut_cibles), pd.Timestamp(fin_cibles)
    lignes = []
    for origine in origines(debut, fin, horizon):
        historique = serie[:origine]                       # tout jusqu'à l'origine incluse, rien après
        if historique.empty or historique.index[-1] != origine:
            raise ValueError(f"{ville} : l'origine {origine.date()} n'est pas dans la série")
        for nom, modele in modeles.items():
            prevision = modele(historique, horizon=horizon)
            for h, (date_cible, valeur) in enumerate(prevision.items(), start=1):
                if debut <= date_cible <= fin:             # on ne garde que les cibles de la période de test
                    lignes.append({"ville": ville, "modele": nom, "date_origine": origine,
                                   "date_cible": date_cible, "horizon": h, "prevision": valeur})
    resultats = pd.DataFrame(lignes)
    # Les valeurs observées ne sont ajoutées qu'ici, une fois toutes les prévisions faites.
    resultats["observe"] = serie.reindex(resultats["date_cible"]).to_numpy()
    return resultats


def marquer_couples_communs(resultats):
    """Ajoute la colonne `evaluee` : True si le couple (origine, horizon) est utilisable pour tous les modèles.

    Un couple est utilisable si la cible est mesurée et si chaque modèle a donné une prévision.
    Ainsi, tous les modèles sont jugés sur exactement les mêmes jours.
    """
    resultats = resultats.copy()
    complet = resultats["prevision"].notna() & resultats["observe"].notna()
    cles = [resultats["ville"], resultats["date_origine"], resultats["horizon"]]
    nb_complets = complet.groupby(cles).transform("sum")   # combien de modèles sont complets pour ce couple
    resultats["evaluee"] = complet & (nb_complets == resultats["modele"].nunique())
    return resultats


def evaluer(series, debut_cibles, fin_cibles, modeles=MODELES, horizon=HORIZON):
    """Validation complète pour plusieurs villes : prévisions, couples communs, puis scores.

    `series` est un dictionnaire {ville: série journalière}. Renvoie (resultats, scores).
    """
    verifier_couverture(series, debut_cibles, fin_cibles, horizon)   # toutes les villes, avant de commencer
    morceaux = [origine_glissante(serie, ville, debut_cibles, fin_cibles, modeles, horizon)
                for ville, serie in series.items()]
    resultats = marquer_couples_communs(pd.concat(morceaux, ignore_index=True))
    return resultats, calculer_scores(resultats)


def tables_finales(resultats, scores):
    """Les trois tables à exporter, avec leurs colonnes exactes.

    previsions : contrat de l'équipe ; borne_inf et borne_sup vides pour l'instant.
    scores : contrat de l'équipe.
    detail : observé, couple évalué ou non, et n (répété sur chaque ligne de la même ville, du même modèle et du même horizon).
    """
    previsions = resultats.assign(borne_inf=np.nan, borne_sup=np.nan)[COLONNES_PREVISIONS]
    detail = resultats.merge(scores[["ville", "modele", "horizon", "n"]],
                             on=["ville", "modele", "horizon"], how="left")[COLONNES_DETAIL]
    detail["n"] = detail["n"].fillna(0).astype(int)   # 0 si le groupe n'a aucun couple évalué
    return previsions, scores[COLONNES_SCORES], detail


def exporter(previsions, scores, detail, dossier="data/processed"):
    """Écrit previsions.csv, scores.csv et previsions_detail.csv (dates au format AAAA-MM-JJ)."""
    for nom, table in [("previsions", previsions), ("scores", scores), ("previsions_detail", detail)]:
        table.to_csv(f"{dossier}/{nom}.csv", index=False, date_format="%Y-%m-%d")


if __name__ == "__main__":
    # Période de test inventée : on prévoit les jours de février 2019 ;
    # la série commence le 1er janvier pour qu'il y ait un historique avant la première origine.
    debut, fin = pd.Timestamp("2019-02-01"), pd.Timestamp("2019-02-28")
    dates = pd.date_range("2019-01-01", "2019-03-31", freq="D")
    nb_lignes = 28 * HORIZON * len(MODELES)          # 28 cibles x 7 horizons x 2 modèles

    # Contrôle 1 : série constante. Les deux modèles ne font aucune erreur.
    print("--- Contrôle 1 : série constante")
    resultats, scores = evaluer({"Constante": pd.Series(50.0, index=dates)}, debut, fin)
    assert len(resultats) == nb_lignes
    assert (scores[["mae", "rmse", "mape"]] == 0).all().all()

    # Contrôle 2 : série de période 7. Le naïf saisonnier ne se trompe jamais.
    # La persistance se trompe de J+1 à J+6, mais pas à J+7 : y(t+7) = y(t) sur une série de période 7.
    print("--- Contrôle 2 : série de période 7")
    periodique = pd.Series(np.resize([10.0, 20, 30, 40, 50, 60, 70], len(dates)), index=dates)
    resultats, scores = evaluer({"Periodique": periodique}, debut, fin)
    saisonnier = scores[scores["modele"] == "naif_saisonnier"]
    assert (saisonnier[["mae", "rmse", "mape"]] == 0).all().all()
    mae_persistance = scores[scores["modele"] == "persistance"].set_index("horizon")["mae"]
    assert (mae_persistance.loc[1:6] > 0).all() and mae_persistance.loc[7] == 0
    print(scores.pivot(index="horizon", columns="modele", values="mae").round(1))

    # Contrôle 3 : anti-fuite. On remplace tout ce qui suit le 14 février par 9999.
    # Les prévisions faites depuis une origine <= 14 février ne doivent pas bouger.
    print("--- Contrôle 3 : modification des valeurs futures")
    aleatoire = pd.Series(np.random.default_rng(0).uniform(20, 200, len(dates)), index=dates)
    coupure = pd.Timestamp("2019-02-14")
    modifiee = aleatoire.copy()
    modifiee[modifiee.index > coupure] = 9999.0
    avant, _ = evaluer({"Test": aleatoire}, debut, fin)
    apres, _ = evaluer({"Test": modifiee}, debut, fin)
    jusqu_a_coupure = avant["date_origine"] <= coupure
    assert avant.loc[jusqu_a_coupure, "prevision"].equals(apres.loc[jusqu_a_coupure, "prevision"])
    assert not avant["prevision"].equals(apres["prevision"])   # le test sait bien voir un changement

    # Contrôle 4 : jour manquant le 10 février.
    # - la cible du 10 n'est évaluée pour aucun modèle ;
    # - la cible du 17 non plus, car le naïf saisonnier n'a pas de valeur source (le 10) ;
    # - les deux modèles gardent le même nombre de couples : 28 - 2 = 26 par horizon.
    print("--- Contrôle 4 : jour manquant")
    avec_trou = aleatoire.copy()
    avec_trou[pd.Timestamp("2019-02-10")] = np.nan
    resultats, scores = evaluer({"Trou": avec_trou}, debut, fin)
    for jour in ["2019-02-10", "2019-02-17"]:
        assert not resultats.loc[resultats["date_cible"] == pd.Timestamp(jour), "evaluee"].any()
    assert (scores["n"] == 26).all()
    # Depuis l'origine du 10 (non mesurée), la persistance repart de la valeur du 9.
    depuis_10 = resultats[(resultats["modele"] == "persistance")
                          & (resultats["date_origine"] == pd.Timestamp("2019-02-10"))]
    assert (depuis_10["prevision"] == avec_trou[pd.Timestamp("2019-02-09")]).all()

    # Contrôle 5 : observation nulle le 20 février, retirée de la MAPE seulement
    # (7 horizons x 2 modèles = 14 retraits ; la MAE et la RMSE la gardent).
    print("--- Contrôle 5 : observation nulle")
    avec_zero = aleatoire.copy()
    avec_zero[pd.Timestamp("2019-02-20")] = 0.0
    resultats, scores = evaluer({"Zero": avec_zero}, debut, fin)
    assert scores["n_exclus_mape"].sum() == 14
    assert (scores["n"] == 28).all() and scores["mape"].notna().all()

    # Contrôle 6 : les tables exportées ont exactement les colonnes du contrat (rien n'est écrit ici).
    previsions, scores_contrat, detail = tables_finales(resultats, scores)
    assert list(previsions.columns) == COLONNES_PREVISIONS
    assert list(scores_contrat.columns) == COLONNES_SCORES
    assert list(detail.columns) == COLONNES_DETAIL
    assert previsions[["borne_inf", "borne_sup"]].isna().all().all()
    assert len(previsions) == len(detail) == nb_lignes

    print("\nLes 6 contrôles sont passés.")
