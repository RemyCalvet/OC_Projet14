"""Avancement : occurrences, null, réponses en cours et obsolescence."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.feature_engineering.annotations.annotation_progress import AnnotationProgress
from src.feature_engineering.annotations.annotation_record import AnnotationRecord
from src.feature_engineering.annotations.annotation_repository import AnnotationRepository
from tests.fakes.progress_dataset import ProgressDataset


class AnnotationProgressTests(unittest.TestCase):
    def test_classification_counts_match_coverage_without_duplicate_or_obsolete(self):
        report = AnnotationProgress(self.datasets, self.repository, self.lots).build(include_classifications=True)
        classifications = report["classifications"]

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(sum(row["nombre"] for row in classifications),
                         sum(report["total"][state] for state in ("ia", "ok", "en_cours")))
        self.assertEqual(sum(row["nombre"] for row in classifications if row["statut"] == "en_cours"), 2)
        self.assertTrue(all(row["niveau_french"] is None for row in classifications))
        self.assertFalse(any(row["statut"] == "obsoletes" for row in classifications))

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "sources"
        self.datasets = {name: ProgressDataset(self.source, name) for name in ("MediQAl", "MedQuAD")}
        self.write_rows("MediQAl", "mcqm/test.jsonl", [
            {"id": "same", "clinical_case": "one"},
            {"id": "same", "clinical_case": "two"},
            {"id": "old", "clinical_case": "current"}])
        self.write_rows("MediQAl", "mcqu/train.jsonl", [{"id": "ok"}])
        self.write_rows("MedQuAD", "train.jsonl", [{"question_id": "q1"}, {"question_id": "q2"}])
        self.repository = AnnotationRepository(self.root / "annotations.jsonl")
        self.lots = self.root / "lots"
        first = self.proposal("MediQAl", "mcqm/test.jsonl", {"id": "same", "clinical_case": "one"})
        old = self.proposal("MediQAl", "mcqm/test.jsonl", {"id": "old", "clinical_case": "previous"})
        reviewed = self.proposal("MediQAl", "mcqu/train.jsonl", {"id": "ok"})
        self.repository.add_ai([first, old, reviewed])
        self.repository.save_review(reviewed | {"statut": "ok", "commentaire_revue": "Vérifié."})
        self.pending = self.proposal("MediQAl", "mcqm/test.jsonl", {"id": "same", "clinical_case": "two"}, occurrence=2)
        self.write_pending("a", [first, self.pending])
        self.write_pending("b", [self.pending])
        quad = self.proposal("MedQuAD", "train.jsonl", {"question_id": "q1"})
        self.write_pending("c", [quad], truncated=True)

    def write_rows(self, dataset, relative, rows):
        path = self.source / dataset / relative

        # Créer le dossier de sortie s’il n’existe pas encore.
        path.parent.mkdir(parents=True, exist_ok=True)

        # Enregistrer le texte dans le fichier de sortie.
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    @staticmethod
    def proposal(dataset, relative, row, *, occurrence=1):
        # Rattacher l’enregistrement à son identité dans le corpus source.
        return AnnotationRecord.proposed(AnnotationIdentity.from_record(
            dataset, relative, row, occurrence=occurrence), niveau_french=None,
            justification="Pas de situation classable.")

    def write_pending(self, name, rows, *, truncated=False):
        directory = self.lots / name

        # Créer le dossier de sortie s’il n’existe pas encore.
        directory.mkdir(parents=True)
        packet = {"enregistrements": [{"identite": item} for item in rows]}

        # Enregistrer le texte dans le fichier de sortie.
        (directory / "lot.jsonl").write_text(json.dumps(packet), encoding="utf-8")

        # Convertir les données en texte JSON pour les conserver ou les transmettre.
        text = "".join(json.dumps(item) + "\n" for item in rows)

        if truncated:
            text += '{"broken":'

        # Enregistrer le texte dans le fichier de sortie.
        (directory / "reponses.jsonl").write_text(text, encoding="utf-8")

    def test_counts_pending_once_and_excludes_stale_without_modifying_files(self):
        paths = [self.repository.path, self.lots / "c/reponses.jsonl"]
        before = [path.read_bytes() for path in paths]
        report = AnnotationProgress(self.datasets, self.repository, self.lots).build()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["total"], {"total": 6, "ia": 1, "ok": 1,
                                          "en_cours": 2, "obsoletes": 1, "absentes": 1})
        self.assertEqual(report["datasets"]["MediQAl"]["total"], 4)
        item = next(item for item in report["fichiers"] if item["arborescence"] == "mcqm/test.jsonl")
        self.assertIn("2 / 3 (66.7%)", AnnotationProgress.format_line("test", item))
        self.assertEqual(len(report["avertissements"]), 1)
        self.assertEqual([path.read_bytes() for path in paths], before)

    def test_completed_batches_do_not_count_as_pending(self):
        for directory in self.lots.iterdir():
            # Enregistrer le texte dans le fichier de sortie.
            (directory / "termine.json").write_text("{}", encoding="utf-8")

        report = AnnotationProgress(self.datasets, self.repository, self.lots).build()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["total"]["en_cours"], 0)
        self.assertEqual(report["total"]["absentes"], 3)

    def test_absent_dictionary_and_empty_files_are_supported(self):
        repository = AnnotationRepository(self.root / "absent.jsonl")
        self.write_rows("MediQAl", "mcqm/empty.jsonl", [])
        report = AnnotationProgress(self.datasets, repository, self.root / "absent_lots").build()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["total"]["absentes"], 6)
        empty = next(item for item in report["fichiers"] if item["arborescence"].endswith("empty.jsonl"))
        self.assertIn("0 / 0 (0.0%)", AnnotationProgress.format_line("empty", empty))

    def test_orphans_are_reported_and_foreign_pending_is_rejected(self):
        orphan = self.proposal("MedQuAD", "missing.jsonl", {"question_id": "missing"})
        self.repository.add_ai([orphan])
        progress = AnnotationProgress(self.datasets, self.repository, self.lots)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(progress.build()["hors_sources"], 1)
        responses = self.lots / "b/reponses.jsonl"
        responses.write_text(json.dumps(self.pending | {"source_id": "foreign"}), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "étrangère"):
            progress.build()
