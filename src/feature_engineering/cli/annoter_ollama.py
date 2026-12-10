"""Annoter explicitement un lot avec Ollama, puis importer les propositions ia."""

import argparse
import json
import hashlib
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from pypdf import PdfReader

from .annoter_triage import ANNOTATION_ROOT
from ..annotations.annotation_identity import AnnotationIdentity
from ..annotations.annotation_record import AnnotationRecord
from ..annotations.annotation_repository import AnnotationRepository
from ..annotations.annotation_sources import AnnotationSources
from ..annotations.annotation_workflow import AnnotationWorkflow
from ..base.datasets.base.dataset_loader import PROJECT_ROOT, SOURCE_ROOT
from ..base.datasets.dataset_writer import DatasetWriter
from ..configuration.annotation_settings import configured_batch_size, configured_workers, configured_context
from ..ollama import OllamaClient, OllamaError, OllamaSettings
from ..annotations.annotation_run_journal import AnnotationRunJournal
from ..annotations.french_grid_context import FrenchGridContext
from ..annotations.annotation_prompt import AnnotationPrompt
from ...common.files.file_fingerprint import FileFingerprint
from ...common.files.process_file_lock import ProcessFileLock


def generate_one_annotation(job, client, system, schema):
    """Construire une proposition validée sans écrire sur disque."""

    if job["identite"]["dataset"] == "UltraMedical-Preference":
        raise ValueError("UltraMedical-Preference est réservé au DPO, sans annotation de triage.")

    # Convertir les données en texte JSON pour les conserver ou les transmettre.
    prompt = json.dumps(job["enregistrement"], ensure_ascii=False)
    answer = ask_annotation_json(client, prompt, system, schema)

    if set(answer) != {"niveau_french", "justification", "reference_grille"}:
        raise ValueError("Champs de réponse inattendus.")

    return AnnotationRecord.proposed(job["identite"], **answer)


def ask_annotation_json(client, prompt, system, schema):
    """Réessayer au plus trois fois les échecs récupérables, sans changer la politique."""

    attempts = 3

    for attempt in range(1, attempts + 1):
        try:
            return client.ask_json(prompt, system=system, schema=schema)
        except OllamaError as error:
            if not error.retryable:
                raise

            if attempt == attempts:
                raise OllamaError(f"Échec après {attempts} tentatives : {error}") from error

            print(f"Ollama : {error} Nouvel essai {attempt + 1}/{attempts}.", flush=True)

            # Attendre avant la prochaine tentative.
            time.sleep(attempt)


def migrate_legacy_batch(journal, generation, legacy_system, workflow, args, packet, *, automatic, remaining):
    """Clore un lot de l'ancien format sans perdre ses réponses ni changer sa provenance."""

    if not journal.provenance_path.exists():
        return False

    # Transformer le texte JSON en données utilisables par le programme.
    previous = json.loads(journal.provenance_path.read_text(encoding="utf-8")).get("generation", {})

    if previous == generation:
        return False

    # Calculer une empreinte pour identifier ce contenu.
    hashes = {hashlib.sha256(text.encode("utf-8")).hexdigest() for text in (
        legacy_system, legacy_system + "\n\n" + AnnotationPrompt.CONCISE_INSTRUCTION)}

    if previous.get("system_sha256") not in hashes:
        return False

    expected = generation | {"system_sha256": previous["system_sha256"],
                             "settings": generation["settings"] | {
                                 "context_length": previous.get("settings", {}).get("context_length")}}

    if previous != expected:
        return False

    if not automatic:
        raise ValueError(
            "Ce lot utilise l'ancienne représentation de grille. Relancer sans --batch pour importer ses réponses et préparer un nouveau lot.")

    if not args.responses.exists():
        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([], args.responses)

    result = workflow.import_ai(args.batch, args.responses)

    # Enregistrer les exemples au format JSONL : un exemple par ligne.
    DatasetWriter.write_converted_examples_to_jsonl([{
        "nombre": packet["nombre"], "import": result,
        "motif": "migration_representation_grille",
        "reponses_sauvegardees": len(journal.records),
        "reste_a_reselectionner": remaining,
    }], args.batch.parent / "termine.json")
    print(
        "Ancien lot clôturé : réponses importées avec leur provenance d'origine. Les lignes manquantes restent candidates pour les nouveaux lots à grille structurée.",
        flush=True)

    return True


def generate_annotations(
        jobs: Iterable[tuple[int, dict]], client: OllamaClient,
        system: str, schema: dict, *, workers: int,
) -> Iterator[tuple[int, dict]]:
    """Limiter les appels et restituer les succès en vol avant de propager un échec."""

    remaining = iter(jobs)
    first_error = None

    # Préparer les appels parallèles avec le nombre de tâches autorisé.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {}

        try:
            while True:
                while first_error is None and len(pending) < workers:
                    try:
                        index, job = next(remaining)
                    except StopIteration:
                        break

                    pending[executor.submit(generate_one_annotation, job, client, system, schema)] = index

                if not pending:
                    break

                done, _ = wait(pending, return_when=FIRST_COMPLETED)

                for future in done:
                    index = pending.pop(future)

                    try:
                        record = future.result()
                    except Exception as error:
                        # Arrêter les nouveaux envois, puis laisser le consommateur
                        # sauvegarder les autres réponses déjà en cours.
                        if first_error is None:
                            first_error = error
                    else:
                        yield index, record

            if first_error is not None:
                raise first_error
        finally:
            for future in pending:
                future.cancel()


def select_automatic_batch(
        workflow: AnnotationWorkflow, root: Path, *, limit: int = 100,
        seed: int | None = None,
) -> tuple[Path, Path]:
    """Reprendre le premier lot géré inachevé, sinon préparer un nouveau lot."""

    directory = root / "lots"

    for batch in sorted(directory.glob("*/lot.jsonl")):
        if not (batch.parent / "termine.json").exists():
            print(f"Reprise du lot : {batch.parent.name}", flush=True)

            return batch, batch.parent / "reponses.jsonl"

    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
    batch = directory / name / "lot.jsonl"
    workflow.prepare_batch(batch, limit=limit, seed=seed)
    print(f"Nouveau lot : {name}", flush=True)

    return batch, batch.parent / "reponses.jsonl"


def main(argv=None):
    """Lire les options, appliquer le .env puis verrouiller le parcours des lots."""

    # Définir les paramètres que l’utilisateur peut fournir en ligne de commande.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, help="Lot explicite, sinon gestion automatique")
    parser.add_argument("--responses", type=Path, help="Réponses du lot explicite (optionnel)")
    parser.add_argument("--limit", type=int,
                        help="Taille des nouveaux lots (sinon ANNOTATION_BATCH_SIZE du .env, puis 100)")
    parser.add_argument("--seed", type=int, help="Graine du tirage d'un nouveau lot automatique")
    parser.add_argument("--once", action="store_true", help="Traiter un seul lot puis arrêter")
    parser.add_argument("--model", default="qwen3.8:27b")
    parser.add_argument("--context", type=int, help="Contexte ; sinon ANNOTATION_CONTEXT_LENGTH du .env, puis 32768")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--workers", type=int,
                      help="Nombre maximal d'appels simultanés (sinon ANNOTATION_WORKERS du .env, puis 2)")
    mode.add_argument("--sequential", action="store_const", const=1, dest="workers",
                      help="Exécuter un seul appel à la fois")
    parser.set_defaults(workers=None)

    # Lire les paramètres donnés au lancement du programme.
    args = parser.parse_args(argv)

    if args.context is None:
        try:
            args.context = configured_context(PROJECT_ROOT / ".env")
        except ValueError as error:
            parser.error(str(error))

    if args.context <= 2048:
        parser.error("--context doit dépasser 2048 tokens pour laisser de la place à la réponse")

    if args.workers is None:
        try:
            args.workers = configured_workers(PROJECT_ROOT / ".env")
        except ValueError as error:
            parser.error(str(error))

    if args.limit is None:
        try:
            args.limit = configured_batch_size(PROJECT_ROOT / ".env")
        except ValueError as error:
            parser.error(str(error))

    if args.workers < 1:
        parser.error("--workers doit être supérieur ou égal à 1")

    if args.limit < 1:
        parser.error("--limit doit être supérieur ou égal à 1")

    if args.responses is not None and args.batch is None:
        parser.error("--responses nécessite --batch ; sinon les fichiers sont gérés automatiquement")

    # Empêcher deux processus de modifier ces fichiers en même temps.
    with ProcessFileLock(ANNOTATION_ROOT / ".annotation.lock"):
        run_batches(args)


def run_batches(args):
    """Enchaîner les lots automatiques jusqu'à épuisement, sans masquer les erreurs."""

    automatic = args.batch is None

    while True:
        # process_batch choisit ses chemins : garder les options initiales pour
        # que l'itération suivante sélectionne réellement un nouveau lot.
        current = argparse.Namespace(**vars(args))
        count = process_batch(current)

        if not automatic or args.once or count == 0:
            return

        print("Lot terminé. Recherche du prochain lot à annoter...", flush=True)


def _load_batch(args):
    """Résoudre les chemins du lot et construire les services de lecture."""

    # Ouvrir le référentiel des annotations existantes.
    repository = AnnotationRepository(ANNOTATION_ROOT / "annotations.jsonl")

    # Retrouver les corpus sources utilisés pour préparer les annotations.
    datasets = AnnotationSources.create(SOURCE_ROOT)

    if args.batch is None:
        workflow = AnnotationWorkflow(datasets, repository,
                                      ANNOTATION_ROOT / "audit_sources.json",
                                      ANNOTATION_ROOT.parent.parent / "documents/grille_french_1_2.pdf")
        args.batch, args.responses = select_automatic_batch(
            workflow, ANNOTATION_ROOT, limit=args.limit, seed=args.seed)
    elif args.responses is None:
        args.responses = args.batch.with_name(args.batch.stem + "_reponses.jsonl")

    # Transformer le texte JSON en données utilisables par le programme.
    packet = json.loads(args.batch.read_text(encoding="utf-8"))
    workflow = AnnotationWorkflow(datasets, repository,
                                  ANNOTATION_ROOT / "audit_sources.json", Path(packet["grille"]["chemin"]))

    return packet, repository, workflow


def _validate_batch_paths(args, workflow, repository):
    """Contrôler les destinations et l'intégrité avant toute réparation du journal."""

    # Vérifier que la sortie ne risque pas d’écraser un fichier source.
    workflow.audit.require_external(args.responses)
    protected = {args.batch.resolve(), workflow.grid_path.resolve(), repository.path,
                 workflow.audit_path.resolve()}

    if args.responses.resolve() in protected:
        raise ValueError("Le fichier de réponses doit être distinct des entrées.")

    # L'import vide valide le lot sans ajouter d'annotation au référentiel.
    with TemporaryDirectory() as temporary:
        empty = Path(temporary) / "empty.jsonl"

        # Enregistrer le texte dans le fichier de sortie.
        empty.write_text("", encoding="utf-8")
        workflow.import_ai(args.batch, empty)


def _pending_jobs(packet, repository, records):
    """Sélectionner les clés encore absentes du journal et du référentiel."""

    completed = {AnnotationIdentity.key(record) for record in records}
    jobs = []

    for index, job in enumerate(packet["enregistrements"], 1):
        key = AnnotationIdentity.key(job["identite"])

        if key in completed or repository.state(job["identite"]) in ("ia", "ok"):
            print(f"[{index}/{packet['nombre']}] déjà analysé", flush=True)
        else:
            jobs.append((index, job))

    return jobs


def _generation_metadata(settings, client, args, grid, system, schema):
    """Décrire les poids, les entrées et les paramètres sans stocker les textes."""

    return {"settings": {key: value for key, value in asdict(settings).items()
                         if key not in ("timeout", "keep_alive")},
            "model_digest": client.model_digest(),
            "batch_sha256": FileFingerprint.compute_sha256(args.batch),
            "grid_sha256": FileFingerprint.compute_sha256(grid),
            "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
            "response_schema_sha256": hashlib.sha256(
                json.dumps(schema, sort_keys=True).encode("utf-8")).hexdigest()}


def _finish_batch(workflow, args, packet, automatic):
    """Importer les réponses avant de publier le marqueur de fin du lot."""

    if not args.responses.exists():
        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([], args.responses)

    result = workflow.import_ai(args.batch, args.responses)

    if automatic:
        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl(
            [{"nombre": packet["nombre"], "import": result}], args.batch.parent / "termine.json")

    # Convertir les données en texte JSON pour les conserver ou les transmettre.
    print(json.dumps(result, ensure_ascii=False), flush=True)

    return packet["nombre"]


def process_batch(args):
    """Valider un lot, analyser ses lignes manquantes puis importer les propositions.

    Chaque réponse est sauvegardée avant de poursuivre. Une exception interrompt
    le lot sans publier de marqueur de fin ; le prochain lancement le reprendra.
    """

    automatic = args.batch is None
    packet, repository, workflow = _load_batch(args)
    _validate_batch_paths(args, workflow, repository)

    if not packet["enregistrements"]:
        print("Aucun candidat restant à annoter.", flush=True)

        return _finish_batch(workflow, args, packet, automatic)

    journal = AnnotationRunJournal(args.responses)
    jobs = _pending_jobs(packet, repository, journal.load())
    grid_context, legacy_grid = FrenchGridContext.from_pages(PdfReader(workflow.grid_path).pages)
    system = AnnotationPrompt.build(grid_context)
    schema = AnnotationPrompt.response_schema()
    settings = OllamaSettings(model=args.model, context_length=args.context,
                              max_new_tokens=2048, timeout=600, keep_alive="30m")
    client = OllamaClient(settings)

    # Créer le dossier de sortie s’il n’existe pas encore.
    args.responses.parent.mkdir(parents=True, exist_ok=True)

    if jobs:
        generation = _generation_metadata(settings, client, args, workflow.grid_path, system, schema)

        if migrate_legacy_batch(journal, generation, AnnotationPrompt.legacy(legacy_grid), workflow,
                                args, packet, automatic=automatic, remaining=len(jobs)):
            return packet["nombre"]

        journal.ensure_provenance(generation)

    if args.responses.exists():
        workflow.import_ai(args.batch, args.responses)

    print(f"{len(jobs)} lignes à analyser ; {args.workers} appels simultanés maximum.", flush=True)

    for index, record in generate_annotations(jobs, client, system, schema, workers=args.workers):
        journal.save(record)
        print(f"[{index}/{packet['nombre']}] sauvegardé : {record['niveau_french']}", flush=True)

    return _finish_batch(workflow, args, packet, automatic)


def run_cli():
    """Afficher une erreur exploitable et préserver la reprise des réponses sauvegardées."""

    try:
        main()
    except OllamaError as error:
        print(f"Annotation interrompue : {error}", file=sys.stderr, flush=True)
        print("Réponses sauvegardées conservées. Relancer annoter_lot_local.bat pour reprendre le lot.",
              file=sys.stderr, flush=True)

        return 1
    except KeyboardInterrupt:
        print("Annotation interrompue. Les réponses sauvegardées seront reprises au prochain lancement.",
              file=sys.stderr, flush=True)

        return 130

    return 0


if __name__ == "__main__":
    sys.exit(run_cli())
