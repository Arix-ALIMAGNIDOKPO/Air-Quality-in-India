"""Exécute tout le projet de bout en bout et régénère data/processed/.

Les notebooks sont exécutés dans l'ordre de leur numéro, depuis le dossier
notebooks/, comme on le ferait à la main. Chacun écrit sa table dans
data/processed/ et ses figures dans figures/. Les notebooks eux-mêmes ne sont
pas modifiés.

Utilisation, depuis la racine du dépôt, une fois les dépendances installées :

    python run_all.py
"""

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

RACINE = Path(__file__).resolve().parent
DOSSIER_NOTEBOOKS = RACINE / "notebooks"
DOSSIER_SORTIE = RACINE / "data" / "processed"
DONNEES_BRUTES = RACINE / "data" / "raw" / "city_day.csv"

# Chaque étape : le notebook et les tables qu'il doit écrire dans data/processed/.
# Le prétraitement passe en premier : les autres notebooks lisent mesures.csv.
ETAPES = [
    ("01_pretraitement.ipynb", ["mesures.csv"]),
    ("02_villes.ipynb", ["villes.csv"]),
    ("03_series.ipynb", ["decomposition.csv"]),
    ("04_prevision.ipynb", ["previsions.csv", "scores.csv"]),
    ("05_anomalies.ipynb", ["anomalies.csv"]),
]


def duree(secondes):
    minutes, secondes = divmod(round(secondes), 60)
    return f"{minutes} min {secondes:02d} s" if minutes else f"{secondes} s"


def executer(notebook):
    """Exécute un notebook depuis le dossier notebooks/, sans l'enregistrer."""
    contenu = nbformat.read(notebook, as_version=4)
    client = NotebookClient(
        contenu,
        timeout=None,  # aucune limite : la validation glissante de la prévision est longue
        kernel_name="python3",
        resources={"metadata": {"path": str(DOSSIER_NOTEBOOKS)}},
    )
    # stderr du noyau masqué : il n'y écrit que des avertissements techniques ;
    # une erreur dans une cellule est, elle, toujours signalée
    client.execute(stderr=subprocess.DEVNULL)


def main():
    # Sous Windows, le noyau Jupyter communique mieux avec cette boucle d'événements.
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    manquants = [nom for nom, _ in ETAPES if not (DOSSIER_NOTEBOOKS / nom).exists()]
    if manquants:
        sys.exit("Notebook introuvable dans notebooks/ : " + ", ".join(manquants))
    if not DONNEES_BRUTES.exists():
        sys.exit(f"Données brutes introuvables : {DONNEES_BRUTES.relative_to(RACINE)}")

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    debut_total = time.time()

    for numero, (nom, tables) in enumerate(ETAPES, start=1):
        print(f"[{numero}/{len(ETAPES)}] {nom} ...", flush=True)
        debut = time.time()
        try:
            executer(DOSSIER_NOTEBOOKS / nom)
        except CellExecutionError as erreur:
            print(erreur)
            sys.exit(f"Échec dans {nom} : l'exécution est arrêtée.")

        # chaque table attendue doit avoir été réécrite pendant l'étape
        non_ecrites = [t for t in tables
                       if not (DOSSIER_SORTIE / t).exists() or (DOSSIER_SORTIE / t).stat().st_mtime < debut]
        if non_ecrites:
            sys.exit(f"{nom} s'est exécuté sans écrire : " + ", ".join(non_ecrites))

        print(f"      terminé en {duree(time.time() - debut)} : {', '.join(tables)}", flush=True)

    print(f"\nToutes les tables de data/processed/ sont à jour ({duree(time.time() - debut_total)}).")


if __name__ == "__main__":
    main()
