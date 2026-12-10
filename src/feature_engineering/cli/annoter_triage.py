"""CLI du référentiel FRENCH séparé : aucune annotation ni lecture de corpus implicite."""

import argparse
import json
from pathlib import Path

from ..annotations.annotation_repository import AnnotationRepository
from ..annotations.annotation_sources import AnnotationSources
from ..annotations.annotation_workflow import AnnotationWorkflow
from ..annotations.source_identity_audit import SourceIdentityAudit
from ..base.datasets.base.dataset_loader import PROJECT_ROOT, SOURCE_ROOT
from ..base.datasets.dataset_writer import DatasetWriter
from ..base.processing.annotation_joiner import AnnotationJoiner
from ..configuration.annotation_settings import configured_batch_size

ANNOTATION_ROOT = PROJECT_ROOT / "data/processed_annotations"


class AnnoterTriageCli:
    """Audit explicite, lots pour l'IA, import contrôlé et jointure de feature engineering."""

    @staticmethod
    def main(argv=None):
        """Traduire la commande demandée vers l'audit, le lot, la revue ou la jointure."""

        # Définir les paramètres que l’utilisateur peut fournir en ligne de commande.
        parser = argparse.ArgumentParser(description=__doc__)
        commands = parser.add_subparsers(dest="command", required=True)
        audit = commands.add_parser("audit", help="Contrôler tous les identifiants avant de commencer")
        audit.add_argument("--output", type=Path, default=ANNOTATION_ROOT / "audit_sources.json")
        prepare = commands.add_parser("prepare", help="Préparer les lignes encore absentes du référentiel")
        prepare.add_argument("--output", type=Path, required=True)
        prepare.add_argument("--limit", type=int, help="Taille du lot ; sinon ANNOTATION_BATCH_SIZE du .env")
        prepare.add_argument("--seed", type=int, help="Graine pour reproduire le tirage équilibré entre corpus")
        import_ai = commands.add_parser("import-ai", help="Importer les réponses IA d'un lot")
        import_ai.add_argument("--batch", type=Path, required=True)
        import_ai.add_argument("--responses", type=Path, required=True)
        review = commands.add_parser("review", help="Enregistrer une annotation corrigée avec statut ok")
        review.add_argument("--input", type=Path, required=True)
        join = commands.add_parser("join", help="Joindre les qualifications aux sources, sans créer de cibles SFT")
        join.add_argument("--output", type=Path, required=True)
        join.add_argument("--include-ai", action="store_true", help="Autoriser explicitement les propositions ia")

        for command in (audit, prepare, import_ai, review, join):
            command.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
            command.add_argument("--annotations", type=Path, default=ANNOTATION_ROOT / "annotations.jsonl")
            command.add_argument("--audit", type=Path, default=ANNOTATION_ROOT / "audit_sources.json")
            command.add_argument("--grid", type=Path, default=PROJECT_ROOT / "documents/grille_french_1_2.pdf")

        # Lire les paramètres donnés au lancement du programme.
        args = parser.parse_args(argv)

        if args.command == "prepare" and args.limit is None:
            try:
                args.limit = configured_batch_size(PROJECT_ROOT / ".env")
            except ValueError as error:
                parser.error(str(error))

        # Retrouver les corpus sources utilisés pour préparer les annotations.
        datasets = AnnotationSources.create(args.source_root)

        # Préparer le contrôle de l’identité et du contenu des fichiers sources.
        sources = SourceIdentityAudit(datasets)

        if args.command == "audit":
            if args.output.resolve() in {args.annotations.resolve(), args.grid.resolve()}:
                raise ValueError("L'audit ne doit pas remplacer le référentiel ni la grille.")

            result = sources.run(args.output)
        else:
            # Ouvrir le référentiel des annotations existantes.
            repository = AnnotationRepository(args.annotations)

            # Vérifier que la sortie ne risque pas d’écraser un fichier source.
            sources.require_external(repository.path)

            if args.command == "review":
                # Transformer le texte JSON en données utilisables par le programme.
                repository.save_review(json.loads(args.input.read_text(encoding="utf-8")))
                result = {"statut": "ok"}
            elif args.command == "join":
                sources.verify(args.audit)

                # Vérifier que la sortie ne risque pas d’écraser un fichier source.
                sources.require_external(args.output)

                if args.output.exists():
                    raise FileExistsError("Choisir un nouveau fichier de jointure.")

                # Enregistrer les exemples au format JSONL : un exemple par ligne.
                count = DatasetWriter.write_converted_examples_to_jsonl(
                    AnnotationJoiner(repository, include_ai=args.include_ai).iterate_records(datasets), args.output)
                result = {"enregistrements_qualifies": count}
            else:
                workflow = AnnotationWorkflow(datasets, repository, args.audit, args.grid)

                if args.command == "prepare":
                    packet = workflow.prepare_batch(args.output, limit=args.limit, seed=args.seed)
                    result = {"nombre": packet["nombre"], "deja_examinees": packet["deja_examinees"],
                              "lot": str(args.output), "echantillonnage": packet["echantillonnage"]}
                else:
                    result = workflow.import_ai(args.batch, args.responses)

        # Convertir les données en texte JSON pour les conserver ou les transmettre.
        print(json.dumps(result, ensure_ascii=False, indent=2))

        return result


if __name__ == "__main__":
    AnnoterTriageCli.main()
