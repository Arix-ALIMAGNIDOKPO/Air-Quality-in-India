# Contrat des tables

Ce document fixe le format des six tables partagées de `data/processed/`. Chaque table doit le respecter, pour que les autres parties du projet et le dashboard puissent la lire sans adaptation. Toute modification d'une colonne est annoncée au groupe et reportée ici.

## Règles communes

- **Format** : CSV, encodage UTF-8, séparateur virgule, point comme séparateur décimal, noms de colonnes sur la première ligne.
- **Noms de colonnes** : en minuscules, sans accent ni espace.
- **Dates** : format `AAAA-MM-JJ` (par exemple `2019-11-03`).
- **Booléens** : `True` ou `False`.
- **Valeur manquante** : cellule vide.
- **Clé de jointure** : `ville`, écrite exactement comme dans `data/raw/city_day.csv`. Les 26 villes sont : Ahmedabad, Aizawl, Amaravati, Amritsar, Bengaluru, Bhopal, Brajrajnagar, Chandigarh, Chennai, Coimbatore, Delhi, Ernakulam, Gurugram, Guwahati, Hyderabad, Jaipur, Jorapokhar, Kochi, Kolkata, Lucknow, Mumbai, Patna, Shillong, Talcher, Thiruvananthapuram, Visakhapatnam.
- **Unités** : CO en mg/m³ ; autres polluants en µg/m³ ; AQI sans unité.
- **Polluant** : `decomposition.csv`, `anomalies.csv`, `previsions.csv` et `scores.csv` portent sur un seul polluant et n'ont pas de colonne `polluant`. Les deux premières concernent le PM2.5. Une table qui couvre plusieurs polluants ajoute une colonne `polluant` juste après `ville`.

## Vue d'ensemble

| Table | Une ligne correspond à | Produite par | Utilisée par |
|---|---|---|---|
| `mesures.csv` | une ville, un jour, une variable | prétraitement | villes, séries, anomalies, prévision, dashboard |
| `villes.csv` | une ville | comparaison des villes | dashboard |
| `decomposition.csv` | une ville, un jour | séries temporelles | dashboard |
| `anomalies.csv` | une ville, un jour mesuré | anomalies | dashboard |
| `previsions.csv` | une ville, un modèle, une date d'origine, un horizon | prévision | dashboard |
| `scores.csv` | une ville, un modèle, un horizon | prévision | rapport |

## mesures.csv

Mesures journalières nettoyées, au format long.

- **Clé** : `ville`, `date`, `polluant`.
- **Contenu** : 26 villes, 13 variables, du 2015-01-01 au 2020-07-01. Seules les séries ville × variable réellement suivies sont présentes (moins de 90 % de valeurs manquantes). Chaque série garde un calendrier continu : un jour sans mesure a une ligne avec `valeur` vide.

| Colonne | Type | Description |
|---|---|---|
| `ville` | texte | nom de la ville |
| `date` | date | jour de mesure |
| `polluant` | texte | `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene` ou `AQI` |
| `valeur` | décimal, 2 décimales | concentration moyenne du jour dans l'unité du polluant ; AQI plafonné à 500 ; vide si la valeur manque |
| `valeur_normalisee` | décimal, 4 décimales | log(1 + valeur), puis standardisation par polluant (moyenne 0, écart-type 1) ; vide si la valeur manque ou est exclue |
| `imputee` | booléen | `True` si la valeur a été reconstituée par interpolation linéaire (trou de 1 à 3 jours) |
| `exclue` | booléen | `True` si la valeur est jugée fausse : CO et AQI d'Ahmedabad les jours où le CO est une copie du NO, PM2.5 et PM10 les jours où le PM2.5 dépasse le PM10. La valeur est conservée pour la traçabilité mais ne doit pas être utilisée |

Pour les analyses : garder les lignes où `exclue` vaut `False` et où `valeur` n'est pas vide.

La colonne `exclue` ne figurait pas dans la première version du contrat. Elle a été ajoutée pour marquer les valeurs exclues, comme le demande la version finale de la table.

## villes.csv

Caractéristiques et résultats de la comparaison des villes.

- **Clé** : `ville`.
- **Contenu** : une ligne pour chacune des 26 villes.

| Colonne | Type | Description |
|---|---|---|
| `ville` | texte | nom de la ville |
| `latitude` | décimal | latitude en degrés décimaux |
| `longitude` | décimal | longitude en degrés décimaux |
| `cluster` | entier | numéro du groupe de villes obtenu par le clustering ; vide si la ville n'entre pas dans l'analyse |
| `axe1` | décimal | coordonnée de la ville sur le premier axe de l'ACP ; vide si la ville n'entre pas dans l'analyse |
| `axe2` | décimal | coordonnée de la ville sur le deuxième axe de l'ACP ; vide si la ville n'entre pas dans l'analyse |

## decomposition.csv

Décomposition de la série journalière du PM2.5 en tendance, saison et résidu.

- **Clé** : `ville`, `date`.
- **Contenu** : PM2.5, une ligne par ville et par jour, calendrier continu.
- **Modèle** : multiplicatif, `observe = tendance × saison × residu`.

| Colonne | Type | Description |
|---|---|---|
| `ville` | texte | nom de la ville |
| `date` | date | jour |
| `observe` | décimal | PM2.5 mesuré, en µg/m³ ; vide les jours comblés pour permettre la décomposition |
| `tendance` | décimal | niveau de fond, en µg/m³ |
| `saison` | décimal | facteur saisonnier, annuel et hebdomadaire réunis (1,3 = 30 % au-dessus de la tendance) |
| `residu` | décimal | facteur restant après tendance et saison (1 = aucun écart) ; vide les jours comblés |

## anomalies.csv

Détection des pics anormaux de PM2.5.

- **Clé** : `ville`, `date`.
- **Contenu** : PM2.5, une ligne par ville et par jour mesuré.

| Colonne | Type | Description |
|---|---|---|
| `ville` | texte | nom de la ville |
| `date` | date | jour |
| `valeur` | décimal, 2 décimales | PM2.5 du jour, en µg/m³ |
| `z_score` | décimal, 2 décimales | score robuste du jour, calculé à partir de la médiane et de l'écart absolu médian (MAD) des 30 jours précédents ; vide si moins de 20 de ces jours sont mesurés ou si le MAD est nul |
| `anomalie` | booléen | `True` si `z_score` dépasse 3 (alerte à la hausse uniquement) |
| `evenement` | texte | événement de référence en cours ce jour-là dans la ville (Diwali, brûlis agricoles, confinement), tiré de `data/external/evenements.csv` ; vide sinon |

## previsions.csv

Prévisions à court terme, avec leur intervalle.

- **Clé** : `ville`, `modele`, `date_origine`, `horizon`.

| Colonne | Type | Description |
|---|---|---|
| `ville` | texte | nom de la ville |
| `modele` | texte | nom du modèle de prévision |
| `date_origine` | date | dernier jour connu au moment de la prévision |
| `date_cible` | date | jour prévu, égal à `date_origine` + `horizon` jours |
| `horizon` | entier | nombre de jours entre l'origine et la cible, de 1 à 7 |
| `prevision` | décimal | valeur prévue, dans l'unité du polluant |
| `borne_inf` | décimal | borne basse de l'intervalle de prévision à 95 % |
| `borne_sup` | décimal | borne haute de l'intervalle de prévision à 95 % |

## scores.csv

Erreurs de prévision mesurées par validation à origine glissante.

- **Clé** : `ville`, `modele`, `horizon`.

| Colonne | Type | Description |
|---|---|---|
| `ville` | texte | nom de la ville |
| `modele` | texte | nom du modèle, identique à celui de `previsions.csv` |
| `horizon` | entier | horizon de prévision, de 1 à 7 jours |
| `mae` | décimal | erreur absolue moyenne, dans l'unité du polluant |
| `rmse` | décimal | racine de l'erreur quadratique moyenne, dans l'unité du polluant |
| `mape` | décimal | erreur absolue moyenne en pourcentage de la valeur réelle, en % |
