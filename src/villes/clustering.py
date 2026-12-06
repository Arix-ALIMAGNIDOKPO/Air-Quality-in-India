"""Regroupement des villes par profil de pollution (Tâches C6 et C7)"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster


def standardiser(profils):
    """Met chaque colonne des profils à moyenne 0 et écart-type 1"""
    return StandardScaler().fit_transform(profils)


def choix_k(X, k_max=8):
    """Inertie et silhouette du K-means pour k=2 à k_max"""
    lignes = []
    for k in range(2, k_max +1):
        km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
        lignes.append({"k": k, "inertie": km.inertia_, "silhouette": silhouette_score(X, km.labels)})
    return pd.DataFrame(lignes)


def kmeans(X, k, villes):
    """Groupe de chaque ville selon le K-means (meilleur de 5O initialisations)"""
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
    return pd.Series(km.labels_, index=villes, name="groupe")

def cah(X, k, villes):
    """Groupe de chaque ville selon la classification hiérarchique de Ward"""
    Z = linkage(X, "ward")
    return pd.Series(fcluster(Z, k, "maxclust"), index=villes, name="groupe")

def comparer(groupes_a, groupes_b):
    """Indice de Rand ajusté entre deux partitions(1= identiques)"""
    return adjusted_rand_score(groupes_a, groupes_b)
