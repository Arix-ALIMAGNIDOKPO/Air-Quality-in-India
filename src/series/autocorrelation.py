"""ACF, PACF et choix des ordres ARIMA candidats (tâche D4).

Les jours manquants restent vides (NaN) : l'ACF les ignore paire par paire et
l'ARIMA de statsmodels (filtre de Kalman) les traite comme non observés. On ne
modélise donc pas les jours comblés par interpolation.
"""

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, levinson_durbin


def series_a_modeliser(serie, composantes):
    """Log désaisonnalisé et résidu de la décomposition, avec les jours manquants laissés vides."""
    saisons = composantes["saison_annuelle"] + composantes["saison_hebdo"]
    return {"log désaisonnalisé": np.log(serie) - saisons, "résidu": composantes["residu"]}


def acf_pacf(x, retards=30):
    """ACF calculée sur les paires de jours disponibles, et PACF déduite de cette ACF (Levinson-Durbin)."""
    correlations = acf(x, nlags=retards, missing="conservative")
    partielles = levinson_durbin(correlations, nlags=retards, isacov=True)[2]
    return correlations[1:], partielles[1:]


def tracer_acf_pacf(axes, x, titre, retards=30):
    """ACF et PACF côte à côte, avec la bande de non-significativité à 5 % (±1,96 / racine de n)."""
    correlations, partielles = acf_pacf(x, retards)
    if np.any(np.abs(partielles) > 1):
        warnings.warn(f"{titre} : PACF hors de [-1, 1], valeurs coupées sur le graphique")
    seuil = 1.96 / np.sqrt(x.notna().sum())
    for ax, valeurs, nom in [(axes[0], correlations, "ACF"), (axes[1], partielles, "PACF")]:
        ax.vlines(range(1, retards + 1), 0, valeurs)
        ax.plot(range(1, retards + 1), valeurs, "o", markersize=4)
        ax.axhspan(-seuil, seuil, alpha=0.2)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylim(-1, 1)
        ax.set_title(f"{nom} : {titre}")


def ljung_box(residus, retards=(7, 14, 28), nb_parametres=0):
    """Test de Ljung-Box sur des résidus pouvant contenir des NaN.

    Les degrés de liberté sont diminués du nombre de paramètres ARMA estimés (p + q).
    Pour un retard inférieur ou égal à p + q, le test n'a pas de sens : p-valeur vide.
    """
    n = residus.notna().sum()
    correlations = acf(residus, nlags=max(retards), missing="conservative")[1:]
    p_valeurs = []
    for h in retards:
        q = n * (n + 2) * np.sum(correlations[:h] ** 2 / (n - np.arange(1, h + 1)))
        ddl = h - nb_parametres
        p_valeurs.append(chi2.sf(q, ddl) if ddl > 0 else np.nan)
    return np.array(p_valeurs)


def ajuster_arima(x, ordre):
    """ARIMA(p, d, q), avec constante si d = 0 et sans dérive si d = 1. Avertit si l'optimisation n'a pas convergé."""
    tendance = "c" if ordre[1] == 0 else "n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        # avertissements sur les valeurs de départ de l'optimisation, sans effet sur le résultat
        warnings.filterwarnings("ignore", message="Non-(stationary|invertible) starting")
        modele = ARIMA(x, order=ordre, trend=tendance).fit(method_kwargs={"maxiter": 500})
    if not modele.mle_retvals["converged"]:
        warnings.warn(f"ARIMA{ordre} : l'optimisation n'a pas convergé")
    return modele


def residus_utiles(modele):
    """Résidus sans les 10 premiers jours, influencés par l'initialisation du filtre."""
    return modele.resid.iloc[10:]


def grille_arima(x, p_max=3, q_max=3, d_valeurs=(0, 1)):
    """Ajuste tous les ARIMA(p, d, q) avec p <= p_max et q <= q_max : AIC, BIC, Ljung-Box à 14 jours, convergence."""
    lignes = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # la convergence est notée dans le tableau
        for d, p, q in itertools.product(d_valeurs, range(p_max + 1), range(q_max + 1)):
            modele = ajuster_arima(x, (p, d, q))
            lignes.append({"p": p, "d": d, "q": q, "AIC": modele.aic, "BIC": modele.bic,
                           "Ljung-Box 14 j (p)": ljung_box(residus_utiles(modele), (14,), p + q)[0],
                           "convergé": modele.mle_retvals["converged"]})
    return pd.DataFrame(lignes)


def meilleurs(grille, n=3):
    """Les n meilleurs modèles au BIC parmi ceux qui ont convergé."""
    return grille[grille["convergé"]].nsmallest(n, "BIC")


def ordre(ligne):
    return int(ligne["p"]), int(ligne["d"]), int(ligne["q"])


def resume_coefficients(modele):
    """Indicateurs de forme : racine AR inverse la plus grande et somme des coefficients MA.

    Une racine AR inverse proche de 1 signale un niveau qui varie lentement.
    Une somme des coefficients MA proche de -1 signale une sur-différenciation.
    """
    racine_ar = np.max(1 / np.abs(modele.arroots)) if len(modele.arroots) else np.nan
    somme_ma = modele.maparams.sum() if len(modele.maparams) else np.nan
    return {"racine AR max (inverse)": racine_ar, "somme des MA": somme_ma}


def diagnostic_residus(modele, retards=(7, 14, 28)):
    """Ljung-Box corrigé à plusieurs retards et plus forte autocorrélation restante (retards 1 à 28)."""
    p, _, q = modele.model.order
    residus = residus_utiles(modele)
    correlations = acf(residus, nlags=28, missing="conservative")[1:]
    retard_max = int(np.argmax(np.abs(correlations))) + 1
    resultat = {f"Ljung-Box {r} j (p)": v for r, v in zip(retards, ljung_box(residus, retards, p + q))}
    resultat["plus forte autocorrélation restante"] = correlations[retard_max - 1]
    resultat["à quel retard (jours)"] = retard_max
    resultat["convergé"] = modele.mle_retvals["converged"]
    return resultat


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    dates = pd.date_range("2015-01-01", periods=3000)
    # AR(2) simulé, avec des trous : les coefficients sont retrouvés et la PACF s'annule après le retard 2
    y = np.zeros(3000)
    for t in range(2, 3000):
        y[t] = 0.5 * y[t - 1] + 0.2 * y[t - 2] + rng.normal()
    serie = pd.Series(y, index=dates)
    serie.iloc[rng.choice(3000, 150, replace=False)] = np.nan
    modele = ajuster_arima(serie, (2, 0, 0))
    assert np.allclose(modele.arparams, [0.5, 0.2], atol=0.05), modele.arparams
    _, partielles = acf_pacf(serie, 5)
    assert abs(partielles[2]) < 0.05 < partielles[1], partielles
    # bruit blanc : Ljung-Box ne rejette pas ; retard <= p + q : p-valeur vide
    bruit = pd.Series(rng.normal(size=3000), index=dates)
    p_valeurs = ljung_box(bruit, (2, 14), nb_parametres=2)
    assert np.isnan(p_valeurs[0]) and p_valeurs[1] > 0.05, p_valeurs
    print("ok")
