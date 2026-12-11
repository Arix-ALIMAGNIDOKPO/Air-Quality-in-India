"""Évaluation de la détection des anomalies face aux événements de référence (tâche E3).

Auto-test, depuis la racine du dépôt : python -m src.anomalies.evaluation
"""

import pandas as pd

from .evenements import jours_evenements, villes_concernees


def evaluer(alertes, testables, evenements):
    """Résume la détection sur plusieurs villes.

    alertes et testables : dictionnaires ville -> série booléenne journalière
    (alerte ce jour-là ; jour où la méthode a pu être calculée).
    Seuls les événements « Diwali » comptent pour le rappel. Un Diwali est retrouvé si au moins une alerte tombe dans sa fenêtre ; il n'est
    compté que si la méthode a pu être calculée au moins un jour de la fenêtre.
    Une alerte est « hors événement » si elle ne tombe ni pendant Diwali, ni
    pendant les brûlis pour les villes concernées.
    """
    villes = list(alertes)
    jours = jours_evenements(evenements, villes)
    diwali = evenements[evenements["evenement"].str.startswith("Diwali")]
    total = {"Diwali testés": 0, "Diwali retrouvés": 0, "alertes": 0, "hors événement": 0,
             "pendant le confinement": 0, "jours testés": 0}
    for ville in villes:
        a, t = alertes[ville] & testables[ville], testables[ville]
        for d in diwali.itertuples():
            if ville in villes_concernees(d.villes, villes) and t[d.date_debut:d.date_fin].any():
                total["Diwali testés"] += 1
                total["Diwali retrouvés"] += int(a[d.date_debut:d.date_fin].any())
        du_lieu = jours[jours["ville"] == ville]
        hausse = pd.DatetimeIndex(du_lieu.loc[du_lieu["effet_attendu"] == "hausse", "date"])
        confinement = pd.DatetimeIndex(du_lieu.loc[du_lieu["type"] == "confinement", "date"])
        dates = a.index[a]
        total["alertes"] += len(dates)
        total["hors événement"] += int((~dates.isin(hausse)).sum())
        total["pendant le confinement"] += int(dates.isin(confinement).sum())
        total["jours testés"] += int(t.sum())
    return {
        "Diwali retrouvés": f"{total['Diwali retrouvés']}/{total['Diwali testés']}",
        "rappel Diwali (%)": round(100 * total["Diwali retrouvés"] / total["Diwali testés"]) if total["Diwali testés"] else None,
        "alertes par an et par ville": round(365.25 * total["alertes"] / total["jours testés"], 1) if total["jours testés"] else None,
        "alertes hors événement (%)": round(100 * total["hors événement"] / total["alertes"]) if total["alertes"] else None,
        "alertes pendant le confinement": total["pendant le confinement"],
    }


def rappel_hasard(alertes, testables, evenements, duree=4):
    """Part des Diwali qu'on « retrouverait » par hasard, en %.

    On prend toutes les fenêtres de `duree` jours qui commencent entre le
    15 octobre et le 15 novembre, la période où tombe Diwali, sans toucher une
    fenêtre de Diwali, et on compte celles qui contiennent au moins une alerte.
    """
    villes = list(alertes)
    fetes = jours_evenements(evenements[evenements["type"] == "fete"], villes)
    dans_fenetre = lambda x: x.astype(int).rolling(duree).max().shift(1 - duree) == 1
    gardees = []
    for ville in villes:
        jours = alertes[ville].index
        automne = ((jours.month == 10) & (jours.day >= 15)) | ((jours.month == 11) & (jours.day <= 15))
        fete = pd.Series(jours.isin(fetes.loc[fetes["ville"] == ville, "date"]), index=jours)
        garde = automne & dans_fenetre(testables[ville]) & ~dans_fenetre(fete)
        gardees.append(dans_fenetre(alertes[ville] & testables[ville])[garde])
    gardees = pd.concat(gardees)
    return round(100 * gardees.mean()) if len(gardees) else None


if __name__ == "__main__":
    jours = pd.date_range("2019-10-01", "2020-04-30")
    evenements = pd.DataFrame({
        "evenement": ["Diwali 2019", "Brûlis 2019", "Confinement 2020"],
        "type": ["fete", "brulis", "confinement"],
        "date_debut": pd.to_datetime(["2019-10-26", "2019-10-15", "2020-03-25"]),
        "date_fin": pd.to_datetime(["2019-10-29", "2019-11-30", "2020-04-30"]),
        "villes": ["toutes", "Delhi", "toutes"], "effet_attendu": ["hausse", "hausse", "baisse"],
    })
    a = pd.Series(False, index=jours)
    a[["2019-10-27", "2019-11-10", "2020-01-05", "2020-04-01"]] = True
    t = pd.Series(True, index=jours)
    r = evaluer({"Delhi": a, "Chennai": a}, {"Delhi": t, "Chennai": t}, evenements)
    # Delhi : 2 alertes hors événement sur 4 ; Chennai (pas de brûlis) : 3 sur 4
    assert r["Diwali retrouvés"] == "2/2" and r["alertes hors événement (%)"] == round(100 * 5 / 8)
    assert r["alertes pendant le confinement"] == 2
    # un Diwali non calculable n'est pas compté
    t2 = t.copy()
    t2["2019-10-26":"2019-10-29"] = False
    assert evaluer({"Delhi": a}, {"Delhi": t2}, evenements)["Diwali retrouvés"] == "0/0"
    # une fête réservée à une ville n'est pas comptée ailleurs ; aucune alerte : taux vide, pas 0 %
    fete_locale = evenements.assign(villes=["Delhi", "Delhi", "toutes"])
    assert evaluer({"Chennai": a}, {"Chennai": t}, fete_locale)["Diwali retrouvés"] == "0/0"
    assert evaluer({"Delhi": a & False}, {"Delhi": t}, evenements)["alertes hors événement (%)"] is None
    # hasard : alertes tous les jours -> 100 % ; alertes seulement pendant Diwali -> 0 %
    toujours = pd.Series(True, index=jours)
    assert rappel_hasard({"Delhi": toujours}, {"Delhi": t}, evenements) == 100
    seulement_diwali = pd.Series(jours.isin(pd.date_range("2019-10-26", "2019-10-29")), index=jours)
    assert rappel_hasard({"Delhi": seulement_diwali}, {"Delhi": t}, evenements) == 0
    assert rappel_hasard({"Delhi": toujours}, {"Delhi": t & False}, evenements) is None
    print("ok")
