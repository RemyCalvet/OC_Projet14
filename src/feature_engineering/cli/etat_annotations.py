"""Afficher l'avancement par corpus et fichier, sans modifier les données."""

import argparse
from pathlib import Path

from .annoter_triage import ANNOTATION_ROOT
from ..annotations.annotation_progress import AnnotationProgress
from ..annotations.annotation_repository import AnnotationRepository
from ..annotations.annotation_sources import AnnotationSources
from ..base.datasets.base.dataset_loader import SOURCE_ROOT


def main(argv=None):
    """Lire les sources et les annotations puis afficher un instantané sans modifier les données."""

    # Définir les paramètres que l’utilisateur peut fournir en ligne de commande.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--annotations", type=Path, default=ANNOTATION_ROOT / "annotations.jsonl")

    # Lire les paramètres donnés au lancement du programme.
    args = parser.parse_args(argv)
    print("Lecture des annotations et comptage des sources en cours...", flush=True)

    # Ouvrir le référentiel des annotations existantes.
    progress = AnnotationProgress(AnnotationSources.triage(args.source_root),
                                  AnnotationRepository(args.annotations), args.annotations.parent / "lots")
    report = progress.build()

    # Afficher les résultats dans le notebook.
    AnnotationProgress.display(report)

    return report


if __name__ == "__main__":
    main()
