"""Événements de référence pour évaluer la détection des anomalies (tâche E2).

Auto-test, depuis la racine du dépôt : python -m src.anomalies.evenements
"""

import pandas as pd


def charger_evenements(chemin):
    return pd.read_csv(chemin, parse_dates=["date_debut", "date_fin"])


def villes_concernees(valeur, villes):
    """Villes de la liste `villes` visées par une cellule de la colonne villes (« toutes » ou noms séparés par ;)."""
    noms = [v.strip() for v in str(valeur).split(";")]
    return list(villes) if [n.lower() for n in noms] == ["toutes"] else [v for v in noms if v in villes]


def jours_evenements(evenements, villes):
    """Une ligne par ville et par jour couvert par un événement.

    « toutes » dans la colonne villes vaut pour toutes les villes données.
    Quand deux événements se chevauchent (Diwali pendant les brûlis), on garde
    le plus court, donc le plus précis : le jour est attribué à Diwali.
    """
    lignes = []
    for e in evenements.itertuples():
        concernees = villes_concernees(e.villes, villes)
        duree = (e.date_fin - e.date_debut).days
        for jour in pd.date_range(e.date_debut, e.date_fin):
            lignes += [(v, jour, e.evenement, e.type, e.effet_attendu, duree) for v in concernees]
    table = pd.DataFrame(lignes, columns=["ville", "date", "evenement", "type", "effet_attendu", "duree"])
    table = table.sort_values("duree", kind="stable").drop_duplicates(["ville", "date"])
    return table.drop(columns="duree").sort_values(["ville", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    test = pd.DataFrame({
        "evenement": ["Fête", "Saison"], "type": ["fete", "brulis"],
        "date_debut": pd.to_datetime(["2019-10-27", "2019-10-15"]),
        "date_fin": pd.to_datetime(["2019-10-28", "2019-10-31"]),
        "villes": ["toutes", "Delhi; Inconnue"], "effet_attendu": ["hausse", "hausse"],
    })
    jours = jours_evenements(test, ["Delhi", "Chennai"])
    # Chennai : 2 jours de fête ; Delhi : 17 jours de saison, dont 2 attribués à la fête
    assert len(jours) == 2 + 17
    assert set(jours.loc[jours.ville == "Chennai", "evenement"]) == {"Fête"}
    delhi = jours[jours.ville == "Delhi"].set_index("date")["evenement"]
    assert delhi["2019-10-27"] == "Fête" and delhi["2019-10-26"] == "Saison"
    print("ok")
