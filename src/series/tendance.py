"""Test de tendance de Mann-Kendall saisonnier et pente de Sen (tâche D2).

Le test est fait sur les moyennes mensuelles. Chaque mois de l'année est
comparé à lui-même d'une année sur l'autre (janvier avec janvier, etc.),
ce qui neutralise la saisonnalité (Hirsch et al., 1982).
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm


def moyennes_mensuelles(serie, min_jours=20):
    """Moyenne de chaque mois, vide si le mois a moins de min_jours jours mesurés."""
    par_mois = serie.resample("MS")
    moyennes = par_mois.mean()
    return moyennes.where(par_mois.count() >= min_jours)


def kendall_saisonnier(mensuel):
    """Mann-Kendall saisonnier et pente de Sen saisonnière.

    mensuel : série de moyennes mensuelles indexée par date.
    Renvoie S, la pente de Sen (unité de la série par an) et deux p-valeurs bilatérales :
    - p_valeur : les 12 mois sont supposés indépendants entre eux (Hirsch et al., 1982) ;
    - p_valeur_corrigee : la variance tient compte de la corrélation entre mois
      (Hirsch et Slack, 1984). Les mois manquants comptent comme des comparaisons nulles.
    Pas de correction des ex aequo : les valeurs sont continues, ils sont quasi absents.
    """
    # tableau années x mois, vide pour les mois manquants
    tableau = mensuel.groupby([mensuel.index.year, mensuel.index.month]).mean().unstack()
    # une ligne par année, même vide, pour que l'écart entre lignes soit un nombre d'années
    x = tableau.reindex(range(tableau.index.min(), tableau.index.max() + 1)).values
    n = x.shape[0]
    # signes[i, j, g] = signe de x[j, g] - x[i, g], 0 si un des deux mois manque
    signes = np.nan_to_num(np.sign(x[None, :, :] - x[:, None, :]))
    paires = np.triu(np.ones((n, n), dtype=bool), k=1)[:, :, None]   # i < j
    s_mois = (signes * paires).sum(axis=(0, 1))
    n_mois = (~np.isnan(x)).sum(axis=0)
    if (n_mois >= 2).sum() == 0:
        raise ValueError("aucun mois n'a au moins deux années de données")

    variance = (n_mois * (n_mois - 1) * (2 * n_mois + 5) / 18).sum()
    # covariances entre mois (Hirsch et Slack, 1984)
    haut = (signes * paires).reshape(n * n, -1)
    k = haut.T @ haut
    rangs = (n + 1 + signes.sum(axis=0)) / 2
    covariances = (k + 4 * rangs.T @ rangs - n * (n + 1) ** 2) / 3
    variance_corrigee = covariances.sum()
    if variance_corrigee <= 0:
        warnings.warn("variance de Hirsch et Slack négative ou nulle (trop peu d'années) : p-valeur corrigée vide")

    s_total = s_mois.sum()
    pentes = [(x[j, g] - x[i, g]) / (j - i)
              for g in range(x.shape[1]) for i in range(n) for j in range(i + 1, n)
              if not np.isnan(x[i, g]) and not np.isnan(x[j, g])]

    def p_valeur(var):
        # correction de continuité : on rapproche S de 0 d'une unité
        z = (s_total - np.sign(s_total)) / np.sqrt(var)
        return 2 * norm.sf(abs(z))

    return {"S": int(s_total), "pente_sen": np.median(pentes),
            "p_valeur": p_valeur(variance), "p_valeur_corrigee": p_valeur(variance_corrigee)}


if __name__ == "__main__":
    dates = pd.date_range("2015-01-01", "2020-12-01", freq="MS")
    rng = np.random.default_rng(0)
    annees = dates.year + (dates.month - 1) / 12
    # baisse de 3 par an + saison + bruit : pente retrouvée, tendance significative
    serie = pd.Series(100 - 3 * (annees - 2015) + 20 * np.cos(2 * np.pi * dates.month / 12)
                      + rng.normal(0, 2, len(dates)), index=dates)
    res = kendall_saisonnier(serie)
    assert abs(res["pente_sen"] + 3) < 0.5 and res["p_valeur"] < 0.001, res
    # bruit pur : pas de pente
    res = kendall_saisonnier(pd.Series(rng.normal(0, 1, len(dates)), index=dates))
    assert abs(res["pente_sen"]) < 0.5, res
    # un niveau commun à tous les mois d'une même année corrèle les mois : la p-valeur corrigée est plus grande
    commun = np.repeat(rng.normal(0, 3, 6), 12)
    res = kendall_saisonnier(pd.Series(commun + rng.normal(0, 1, len(dates)), index=dates))
    assert res["p_valeur_corrigee"] > res["p_valeur"], res
    print("ok")
