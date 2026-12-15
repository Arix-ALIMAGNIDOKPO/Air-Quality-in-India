# Air-Quality-in-India

Suivi et prévision de la qualité de l’air dans les grandes villes indiennes.

Le projet part des mesures journalières publiées par le Central Pollution Control Board (jeu de données Kaggle *Air Quality Data in India*, 26 villes, 2015 à mi-2020). Il répond à quatre questions :

1. **Où agir ?** Quelles villes sont les plus polluées et à quel profil de pollution elles appartiennent.
2. **Quand agir ?** À quels moments de l’année les seuils nationaux sont dépassés.
3. **Quels pics surveiller ?** Quels épisodes de pollution sortent de l’ordinaire et à quoi ils sont liés.
4. **Peut-on anticiper ?** Avec quelle avance et quelle précision on peut prévoir le PM2.5.

## Arborescence

| Dossier | Contenu |
|---|---|
| `data/raw/` | données Kaggle d’origine (fichiers journaliers) |
| `data/external/` | données ajoutées : coordonnées des villes, dates des événements connus (Diwali, brûlis agricoles, confinement) |
| `data/processed/` | tables produites par les notebooks et lues par le dashboard ; leur contenu est décrit dans `docs/tables.md` |
| `notebooks/` | analyses, à exécuter dans l’ordre de leur numéro |
| `src/` | fonctions utilisées par les notebooks, rangées par partie |
| `figures/` | figures enregistrées par les notebooks |
| `dashboard/` | dashboard Power BI au format projet (PBIP) |
| `rapport/` | rapport final du projet (PDF) |
| `soutenance/` | slides de la soutenance (PDF) |
| `docs/` | contrat des tables partagées |

## Installation

Python 3.10 à 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS, Linux
pip install -r requirements.txt
```

## Reproduire les tables

Pour tout exécuter d’un coup, lancer depuis la racine du dépôt, une fois les dépendances installées :

```bash
python run_all.py
```

Le script exécute les cinq notebooks dans l’ordre et vérifie que chacun a bien réécrit ses tables dans `data/processed/`. Il s’arrête à la première erreur. Les notebooks eux-mêmes ne sont pas modifiés.

Les notebooks peuvent aussi s’exécuter un par un, dans cet ordre, depuis le dossier `notebooks/` :

| Notebook | Produit |
|---|---|
| `01_pretraitement.ipynb` | `mesures.csv` |
| `02_villes.ipynb` | `villes.csv` |
| `03_series.ipynb` | `decomposition.csv` |
| `04_prevision.ipynb` | `previsions.csv`, `scores.csv` |
| `05_anomalies.ipynb` | `anomalies.csv` |

Le prétraitement doit passer en premier ; les autres notebooks ne dépendent que de `mesures.csv` et des fichiers de `data/external/`.

## Dashboard

Le dashboard se trouve dans `dashboard/qualite_air_inde.pbip`. Il compte quatre pages, une par question : *Où agir*, *Quand agir*, *Quels pics surveiller* et *Anticiper*.

### Ouvrir le dashboard

1. Installer Power BI Desktop (version de 2025 ou plus récente, depuis le Microsoft Store ou le site de Microsoft).
2. Ouvrir `dashboard/qualite_air_inde.pbip`.
3. Indiquer le dossier des données : *Accueil* > *Transformer les données* > *Modifier les paramètres*, puis saisir le chemin complet du dossier `data/processed` du dépôt sur votre ordinateur, terminé par une barre oblique inverse (par exemple `C:\Users\nom\Documents\GitHub\Air-Quality-in-India\data\processed\`).
4. Cliquer sur *Actualiser*. Les données ne sont pas enregistrées dans le projet : il faut actualiser après chaque ouverture et après chaque nouvelle exécution des notebooks.

### Carte

La carte de la page *Où agir* utilise Azure Maps. Elle ne s’affiche qu’une fois connecté à un compte Power BI (*Se connecter*, en haut à droite de Power BI Desktop). Le reste du dashboard fonctionne sans connexion.

### Si Power BI Desktop reste bloqué sur « Travail en cours »

Sur certains ordinateurs, l’affichage du rapport bloque à l’ouverture à cause de l’accélération graphique. Il suffit de fermer Power BI Desktop, puis de le relancer depuis une fenêtre PowerShell avec l’accélération désactivée :

```powershell
$env:WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS = "--disable-gpu"
Start-Process "$env:LOCALAPPDATA\Microsoft\WindowsApps\PBIDesktopStore.exe" '"C:\chemin\vers\dashboard\qualite_air_inde.pbip"'
```

La commande ci-dessus correspond à la version Microsoft Store. Pour la version installée depuis le site de Microsoft, remplacer le chemin de l’exécutable par `C:\Program Files\Microsoft Power BI Desktop\bin\PBIDesktop.exe`.

### Contenu du projet Power BI

| Élément | Contenu |
|---|---|
| `qualite_air_inde.SemanticModel/` | modèle de données au format TMDL : tables, relations et mesures, chacune avec sa description |
| `qualite_air_inde.Report/` | pages, visuels et thème du rapport au format PBIR |

Les seuils utilisés sont les normes nationales indiennes de qualité de l’air (NAAQS, CPCB, 2009). Les polluants sans norme journalière comparable (CO, O3, NO, NOx, toluène, xylène) n’ont pas de seuil dans le dashboard.
