"""Détection des pics de PM2.5 par z-score glissant (tâche E1).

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
    print("ok")
