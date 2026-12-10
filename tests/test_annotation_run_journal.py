"""Intégrité des réponses et attribution des générations, sans modèle."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.feature_engineering.annotations.annotation_record import AnnotationRecord
from src.feature_engineering.annotations.annotation_run_journal import AnnotationRunJournal


class AnnotationRunJournalTests(unittest.TestCase):
    def test_a_stale_writer_cannot_overwrite_another_journals_response(self):
        first = AnnotationRunJournal(self.path)
        second = AnnotationRunJournal(self.path)
        first.load()
        second.load()
        first.save(self.item)
        other = AnnotationRecord.proposed(
            AnnotationIdentity.from_record("MediQAl", "train.json", {"id": "2"}),
            niveau_french=None, justification="Autre fixture.")

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "autre exécution"):
            second.save(other)

        second.load()
        second.save(other)
        self.assertEqual(len(AnnotationRunJournal(self.path).load()), 2)

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "responses.jsonl"
        self.item = AnnotationRecord.proposed(
            AnnotationIdentity.from_record("MediQAl", "train.json", {"id": "1"}),
            niveau_french=None, justification="Pas de patient.")

    def test_recovers_only_an_unterminated_invalid_last_line_and_keeps_backup(self):
        raw = (json.dumps(self.item) + '\n{"niveau_french": "').encode("utf-8") + b"\xc3"
        self.path.write_bytes(raw)
        journal = AnnotationRunJournal(self.path)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(journal.load(), [self.item])
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), self.item)
        backups = list(self.path.parent.glob("*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), raw)
        second = AnnotationRecord.proposed(
            AnnotationIdentity.from_record("MediQAl", "train.json", {"id": "2"}),
            niveau_french=None, justification="Fixture après récupération.")
        journal.save(second)
        self.assertEqual(len(AnnotationRunJournal(self.path).load()), 2)

    def test_refuses_corrupt_complete_lines_and_semantically_invalid_records(self):
        for raw in ('{broken}\n' + json.dumps(self.item), '{broken}\n', '{}'):
            # Enregistrer le texte dans le fichier de sortie.
            self.path.write_text(raw, encoding="utf-8")

            with self.assertRaises(ValueError):
                AnnotationRunJournal(self.path).load()

            # Lire le contenu du fichier en mémoire.
            self.assertEqual(self.path.read_text(encoding="utf-8"), raw)

    def test_atomic_save_keeps_previous_response_on_replace_failure(self):
        journal = AnnotationRunJournal(self.path)
        journal.save(self.item)
        previous = self.path.read_bytes()

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.object(Path, "replace", side_effect=OSError("fixture failure")):
            with self.assertRaises(OSError):
                journal.save(self.item)

        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(journal.records, [self.item])

    def test_provenance_mismatch_refuses_model_prompt_or_parameter_changes(self):
        journal = AnnotationRunJournal(self.path)
        generation = {"model": "fixture", "digest": "one", "prompt_sha256": "two", "num_ctx": 8192}
        journal.ensure_provenance(generation)
        journal.ensure_provenance(generation)

        for key in generation:
            with self.assertRaisesRegex(ValueError, "configuration"):
                journal.ensure_provenance(generation | {key: "changed"})

    def test_legacy_prefix_is_explicitly_unknown_and_backed_up(self):
        self.path.write_text(json.dumps(self.item), encoding="utf-8")
        journal = AnnotationRunJournal(self.path)
        journal.load()
        journal.ensure_provenance({"model": "new"})
        metadata = json.loads(journal.provenance_path.read_text(encoding="utf-8"))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(metadata["legacy"]["nombre_prefixe"], 1)
        self.assertEqual(metadata["legacy"]["provenance"], "inconnue")
        self.assertEqual(json.loads((self.path.parent / metadata["legacy"]["fichier"]).read_text(encoding="utf-8")), self.item)
