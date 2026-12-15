"""Modèles naïfs de prévision du PM2.5 journalier (tâche F1).

Deux méthodes de référence, sans aucun paramètre à estimer :
- persistance : la prévision pour J+h est la dernière valeur mesurée (demain = aujourd'hui) ;
- naïf saisonnier (m = 7) : la prévision pour J+h est la valeur du même jour
  de la semaine précédente.

Un modèle plus élaboré (ARIMA, SARIMA) n'est utile que s'il fait mieux qu'elles.

Chaque fonction ne reçoit que l'historique, arrêté à la date d'origine :
elle ne peut donc pas utiliser de données futures.

Auto-test sur une série inventée, depuis la racine du dépôt :
    py -m src.prevision.naifs
"""

import numpy as np
import pandas as pd

HORIZON = 7   # on prévoit de J+1 à J+7


def verifier_historique(historique):
    """Vérifie que l'historique est un calendrier journalier continu, non vide.

    Les dates doivent être à minuit et se suivre de un jour exactement : pas de
    doublon, pas de désordre, pas de jour supprimé (un jour non mesuré reste
    présent avec la valeur NaN, comme dans serie_journaliere).
    """
    if not isinstance(historique.index, pd.DatetimeIndex):
        raise TypeError("l'historique doit être indexé par des dates")
    if historique.empty:
        raise ValueError("l'historique est vide")
    dates = historique.index
    if not dates.equals(dates.normalize()):
        raise ValueError("les dates de l'historique doivent être à minuit (00:00)")
    # Un seul test pour l'unicité, l'ordre et l'absence de trou :
    # un doublon donne un écart de 0 jour, un désordre un écart négatif, un trou un écart de 2 jours ou plus.
    if not (dates[1:] - dates[:-1] == pd.Timedelta(days=1)).all():
        raise ValueError("les dates de l'historique doivent se suivre de un jour exactement "
                         "(pas de doublon, pas de désordre, pas de jour supprimé)")


def dates_cibles(historique, horizon=HORIZON):
    """Les dates à prévoir : les `horizon` jours qui suivent la date d'origine.

    La date d'origine est la dernière date de l'historique.
    """
    origine = historique.index[-1]
    return pd.date_range(origine + pd.Timedelta(days=1), periods=horizon, freq="D", name="date_cible")


def persistance(historique, horizon=HORIZON):
    """Persistance : la prévision pour J+1, ..., J+horizon est la dernière valeur mesurée.

    Si le jour d'origine n'est pas mesuré (NaN), on prend la dernière valeur
    mesurée avant lui : elle est toujours dans le passé.
    """
    verifier_historique(historique)
    mesures = historique.dropna()                     # on retire les jours non mesurés
    if mesures.empty:
        raise ValueError("aucune valeur mesurée dans l'historique")
    derniere_valeur = mesures.iloc[-1]                # dernière valeur réellement mesurée
    return pd.Series(derniere_valeur, index=dates_cibles(historique, horizon), name="persistance")


def naif_saisonnier(historique, m=7, horizon=HORIZON):
    """Naïf saisonnier : la prévision pour la date d est la valeur observée à la date d - m.

    Avec m = 7, on prévoit chaque jour par le même jour de la semaine précédente.
    Il faut horizon <= m : sinon la date d - m serait après l'origine, donc dans le futur.
    Si la valeur de la date d - m n'a pas été mesurée, la prévision est vide (NaN).
    """
    verifier_historique(historique)
    if horizon > m:
        raise ValueError(f"horizon ({horizon}) > m ({m}) : la prévision utiliserait le futur")
    cibles = dates_cibles(historique, horizon)
    sources = cibles - pd.Timedelta(days=m)           # même jour, m jours plus tôt
    valeurs = historique.reindex(sources).to_numpy()  # NaN si la date source n'est pas mesurée
    return pd.Series(valeurs, index=cibles, name="naif_saisonnier")


if __name__ == "__main__":
    # Série inventée : trois semaines, du lundi 7 au dimanche 27 janvier 2019,
    # avec un motif hebdomadaire exact : 10 le lundi, 20 le mardi, ..., 70 le dimanche.
    dates = pd.date_range("2019-01-07", periods=21, freq="D")
    serie = pd.Series([10, 20, 30, 40, 50, 60, 70] * 3, index=dates, dtype=float)

    # Origine : dimanche 20 janvier. Les modèles ne voient que les jours jusqu'à cette date ;
    # la semaine suivante (21 au 27 janvier) sert seulement à vérifier les prévisions.
    origine = pd.Timestamp("2019-01-20")
    historique = serie[:origine]
    observe = serie[origine + pd.Timedelta(days=1):]

    p = persistance(historique)
    s = naif_saisonnier(historique)
    tableau = pd.DataFrame({"horizon": range(1, HORIZON + 1), "observe": observe.to_numpy(),
                            "persistance": p.to_numpy(), "naif_saisonnier": s.to_numpy()}, index=p.index)
    print(f"Origine : {origine.date()} ({origine.day_name()})")
    print(tableau)

    # Contrôle 1 : la persistance répète la valeur du dimanche 20 (70) sur les 7 jours.
    assert (p == 70).all()

    # Contrôle 2 : sur une série de période 7, le naïf saisonnier ne se trompe jamais.
    assert p.index.equals(observe.index) and s.index.equals(observe.index)
    assert np.array_equal(s.to_numpy(), observe.to_numpy())

    # Contrôle 3 : si le jour d'origine manque, la persistance prend la veille (samedi 19 : 60).
    avec_trou = historique.copy()
    avec_trou.iloc[-1] = np.nan
    assert (persistance(avec_trou) == 60).all()

    # Contrôle 4 : si le mercredi 16 manque, seule la prévision du mercredi 23 est vide.
    avec_trou = historique.copy()
    avec_trou[pd.Timestamp("2019-01-16")] = np.nan
    s2 = naif_saisonnier(avec_trou)
    assert np.isnan(s2[pd.Timestamp("2019-01-23")])
    assert s2.drop(pd.Timestamp("2019-01-23")).notna().all()

    # Contrôle 5 : un horizon plus long que la saison est refusé (il faudrait le futur).
    try:
        naif_saisonnier(historique, m=7, horizon=8)
        raise AssertionError("horizon 8 aurait dû être refusé")
    except ValueError:
        pass

    # Contrôles 6 à 8 : un historique qui n'est pas un calendrier journalier continu est refusé.
    doublon = pd.concat([historique, historique[[pd.Timestamp("2019-01-16")]]]).sort_index()
    jour_supprime = historique.drop(pd.Timestamp("2019-01-16"))
    heure_non_nulle = historique.copy()
    heure_non_nulle.index = heure_non_nulle.index + pd.Timedelta(minutes=30)
    for nom, mauvais in [("doublon", doublon), ("jour supprimé", jour_supprime),
                         ("heure non nulle", heure_non_nulle)]:
        for modele in (persistance, naif_saisonnier):
            try:
                modele(mauvais)
                raise AssertionError(f"{modele.__name__} aurait dû refuser l'historique ({nom})")
            except ValueError:
                pass

    print("\nLes 8 contrôles sont passés.")
