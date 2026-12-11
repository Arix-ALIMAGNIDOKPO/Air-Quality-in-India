"""Détection des pics de PM2.5 par z-score glissant (tâche E1) et sa version robuste (tâche E4).

Auto-test, depuis la racine du dépôt : python -m src.anomalies.detection
"""

import numpy as np
import pandas as pd


def zscore_glissant(serie, fenetre=30):
    """Écart de chaque jour à la moyenne des `fenetre` jours précédents, en écarts-types.

    La série doit être journalière (une ligne par jour, NaN si non mesuré).
    Le décalage d'un jour garantit que seul le passé est utilisé : le jour testé
    n'entre pas dans sa propre référence. Vide si moins des deux tiers des jours
    de la fenêtre sont mesurés, ou si leur écart-type est nul.
    """
    passe = serie.shift(1).rolling(fenetre, min_periods=int(np.ceil(2 * fenetre / 3)))
    return (serie - passe.mean()) / passe.std().replace(0, np.nan)


def zscore_robuste(serie, fenetre=30):
    """Comme zscore_glissant, avec la médiane et l'écart absolu médian (MAD) des jours précédents.

    Le MAD est multiplié par 1,4826 pour valoir l'écart-type si les données
    suivent une loi normale. Un pic passé pèse peu sur la médiane et le MAD :
    il masque moins les pics suivants. Si plus de la moitié des jours de la
    fenêtre ont la même valeur, le MAD est nul et le jour n'est pas testé.
    """
    passe = serie.shift(1).rolling(fenetre, min_periods=int(np.ceil(2 * fenetre / 3)))
    mediane = passe.median()
    mad = passe.apply(lambda x: np.nanmedian(np.abs(x - np.nanmedian(x))), raw=True)
    return (serie - mediane) / (1.4826 * mad).replace(0, np.nan)


def alertes(z, seuil=2.5):
    """Alerte à la hausse seulement : le jour dépasse la normale de plus de `seuil` écarts-types."""
    return z > seuil


if __name__ == "__main__":
    jours = pd.date_range("2019-01-01", periods=120, freq="D")
    rng = np.random.default_rng(0)
    serie = pd.Series(50 + rng.normal(0, 5, len(jours)), index=jours)
    serie.iloc[60] = 120
    z = zscore_glissant(serie)
    assert z.iloc[60] > 5 and alertes(z).iloc[60]
    assert z.iloc[:20].isna().all()  # pas assez de passé
    assert zscore_glissant(serie, fenetre=7).notna().sum() > 100  # fenêtre courte
    # aucune fuite : changer l'avenir ne change pas le z-score du jour 60
    futur = serie.copy()
    futur.iloc[61:] = 500
    assert zscore_glissant(futur).iloc[60] == z.iloc[60]
    # un jour bas ne déclenche jamais d'alerte
    serie.iloc[90] = 0
    assert not alertes(zscore_glissant(serie)).iloc[90]
    # robuste : proche du z-score classique sur des données normales, sans fuite,
    # et un pic passé masque moins un second pic
    r = zscore_robuste(serie)
    sans_pic = pd.Series(50 + rng.normal(0, 5, 2000), index=pd.date_range("2015-01-01", periods=2000))
    rapport = zscore_robuste(sans_pic).std() / zscore_glissant(sans_pic).std()
    assert 0.85 < rapport < 1.15  # le facteur 1,4826 rend les deux scores comparables
    assert r.iloc[60] > 5 and zscore_robuste(futur).iloc[60] == r.iloc[60]
    deux_pics = serie.copy()
    deux_pics.iloc[65] = 120
    assert zscore_robuste(deux_pics).iloc[65] > 1.5 * zscore_glissant(deux_pics).iloc[65]
    print("ok")
