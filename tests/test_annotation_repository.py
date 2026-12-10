"""Schéma, clés stables, reprise et protection des annotations humaines."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.feature_engineering.annotations.annotation_record import AnnotationRecord
from src.feature_engineering.annotations.annotation_repository import AnnotationRepository


class AnnotationRepositoryTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "annotations.jsonl"
        self.row = {"id": "23244", "clinical_case": "Patient décrit."}
        self.identity = AnnotationIdentity.from_record("MediQAl", "./mcqm/test.json", self.row)
        self.item = AnnotationRecord.proposed(self.identity, niveau_french="2",
            justification="Observations présentes.", reference_grille="FRENCH 1.2 — rubrique et critère.")

    def test_identity_and_content_hash_are_stable(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(self.identity["arborescence"], "mcqm/test.json")
        self.assertEqual(AnnotationIdentity.key(self.item), AnnotationIdentity.key(
            self.item | {"arborescence": ".\\mcqm\\test.json"}))
        self.assertEqual(AnnotationIdentity.fingerprint(self.row), AnnotationIdentity.fingerprint(
            {"clinical_case": "Patient décrit.", "id": "23244"}))
        self.assertNotEqual(AnnotationIdentity.key(self.item), AnnotationIdentity.key(
            self.item | {"arborescence": "mcqu/test.json"}))

        for path in ("../test.json", "/test.json", "C:\\test.json", ".", ""):
            with self.subTest(path=path), self.assertRaises(ValueError):
                AnnotationIdentity.normalize_path(path)

    def test_missing_and_invalid_ids_are_not_replaced_by_row_numbers(self):
        for row in ({}, {"id": None}, {"id": ""}, {"id": False}, {"id": 2.0}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                # Rattacher l’enregistrement à son identité dans le corpus source.
                AnnotationIdentity.from_record("MediQAl", "mcqm/test.json", row)

        self.assertEqual(AnnotationIdentity.from_record("MediQAl", "mcqm/test.json", {"id": 0})["source_id"], "0")

        for occurrence in (0, -1, False, "1", None):
            with self.assertRaises(ValueError):
                # Rattacher l’enregistrement à son identité dans le corpus source.
                AnnotationIdentity.from_record("MediQAl", "mcqm/test.json", {"id": "x"}, occurrence=occurrence)

    def test_schema_has_only_agreed_fields_and_accepts_null_with_reason(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(set(self.item), AnnotationRecord.FIELDS)

        for extra in ("annotable", "niveau_urgence"):
            with self.assertRaises(ValueError):
                # Vérifier que l’annotation contient les champs et les valeurs attendus.
                AnnotationRecord.validate(self.item | {extra: None})

        for level in (2, "3", "", "unknown", False, []):
            with self.subTest(level=level), self.assertRaises(ValueError):
                # Vérifier que l’annotation contient les champs et les valeurs attendus.
                AnnotationRecord.validate(self.item | {"niveau_french": level})

        self.assertIsNone(AnnotationRecord.validate(self.item | {
            "niveau_french": None, "reference_grille": "", "justification": "Question de connaissance."})["niveau_french"])

        with self.assertRaises(ValueError):
            # Vérifier que l’annotation contient les champs et les valeurs attendus.
            AnnotationRecord.validate(self.item | {"justification": ""})

    def test_ai_import_is_idempotent_and_cannot_replace_human_review(self):
        repository = AnnotationRepository(self.path)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(repository.state(self.identity), "absente")
        self.assertFalse(self.path.exists())
        self.assertEqual(repository.add_ai([self.item]), {"ajoutees": 1, "ignorees": 0})
        corrected = self.item | {"statut": "ok", "niveau_french": "3A", "commentaire_revue": "Corrigé."}
        repository.save_review(corrected)
        before = self.path.read_bytes()
        self.assertEqual(repository.add_ai([self.item]), {"ajoutees": 0, "ignorees": 1})
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(repository.lookup(self.identity), corrected)
        self.assertEqual(AnnotationRepository(self.path).state(self.identity), "ok")

    def test_null_level_is_a_completed_analysis_and_is_skipped(self):
        repository = AnnotationRepository(self.path)
        null = self.item | {"niveau_french": None, "reference_grille": ""}
        repository.add_ai([null])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(repository.state(self.identity), "ia")
        self.assertEqual(repository.add_ai([null])["ignorees"], 1)

    def test_stale_content_and_concurrent_edits_are_not_overwritten(self):
        repository, other = AnnotationRepository(self.path), AnnotationRepository(self.path)
        repository.add_ai([self.item])
        changed = AnnotationIdentity.from_record("MediQAl", "mcqm/test.json", self.row | {"clinical_case": "Modifié."})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(repository.state(changed), "obsolete")

        with self.assertRaises(ValueError):
            repository.add_ai([self.item | {"empreinte_contenu": changed["empreinte_contenu"]}])

        with self.assertRaises(ValueError):
            other.add_ai([self.item | {"source_id": "other"}])

        self.assertEqual(AnnotationRepository(self.path).lookup(self.identity), self.item)

    def test_duplicate_keys_are_refused_on_load_and_transactional_import(self):
        repository = AnnotationRepository(self.path)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            repository.add_ai([self.item, self.item])

        self.assertFalse(self.path.exists())
        self.path.write_text((json.dumps(self.item) + "\n") * 2, encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "dupliquée"):
            # Ouvrir le référentiel des annotations existantes.
            AnnotationRepository(self.path)
