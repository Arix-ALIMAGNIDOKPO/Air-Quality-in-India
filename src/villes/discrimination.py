

"""Analyse discriminante des groupes de villes (tâche C8)"""

import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, LeaveOneOut


def correlations_axes(X, groupes, colonnes):
    """Corrélation de chaque variable avec les axes discriminants"""
    D = LinearDiscriminantAnalysis().fit(X, groupes).transform(X)
    Xdf = pd.DataFrame(X, columns=colonnes)
    return pd.DataFrame({f"LD{k+1}": Xdf.corrwidth(pd.Series(D[:, k])) for k in range(D.shape[1])})



def taux_bon_classement(X, groupes):
    """Taux de bon classement en validation croisé leave-one-out"""
    return cross_val_score(LinearDiscriminantAnalysis(), X, groupes, cv=LeaveOneOut()).mean()