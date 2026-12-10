"""Contrats des variantes et des exports MediQAl."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.feature_engineering.implementations.mediqal.mediqal_dataset import (
    MediQAlDataset,
)
from src.feature_engineering.implementations.mediqal.mediqal_feature_engineering import (
    MediQAlConverter,
)
from tests.fakes.character_codes_are_replaced_during_conversion_converter import (
    CharacterCodesAreReplacedDuringConversionConverter,
)


class MediQAlTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.converter = MediQAlConverter()
        self.item = {
            "question": "Quel traitement choisir ?",
            "task": "QCM",
            "clinical_case": "Un patient consulte.",
            "medical_subject": "Cardiologie",
            "correct_answers": "C, A",
            "answer_a": "Traitement A",
            "answer_b": "Distracteur",
            "answer_c": "Traitement C",
        }

    def test_mcqm_preserves_context_and_selects_text(self):
        result = self.converter._convert_example_to_prompt_completion(self.item)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            result["prompt"][1]["content"],
            "Un patient consulte.\n\nQuel traitement choisir ?",
        )
        self.assertEqual(
            result["completion"][0]["content"], "Traitement A, Traitement C"
        )
        self.assertNotIn("Distracteur", json.dumps(result))
        self.assertEqual(self.item["correct_answers"], "C, A")

    def test_character_codes_are_replaced_during_conversion(self):

        item = self.item | {
            "question": r"Quel examen pr\u00e9f\u00e9rer ?",
            "answer_a": r"R\u00e9ponse &amp; suivi",
        }
        converted = CharacterCodesAreReplacedDuringConversionConverter().convert_example(item)
        text = str(converted)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIn("Quel examen préférer ?", text)
        self.assertIn("Réponse & suivi", text)
        self.assertNotIn("Cas clinique :", text)
        self.assertIn("Un patient consulte.", text)
        self.assertEqual(item["answer_a"], r"R\u00e9ponse &amp; suivi")

    def test_mcqu_and_open_question(self):
        single = self.item | {
            "task": "QCU",
            "correct_answers": "A",
            "clinical_case": None,
        }

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            self.converter.build_conversation_messages(single)[-1]["content"],
            "Traitement A",
        )
        opened = {
            "question": "Quel examen ?",
            "answer": " Examen clinique ",
            "clinical_case": None,
        }
        self.assertEqual(
            self.converter.build_conversation_messages(opened)[-1]["content"],
            "Examen clinique",
        )

    def test_subject_segments_removed_with_delimiters(self):
        clean = self.converter._remove_subject_segments

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(clean("Matière : Cardiologie\n\nQuestion"), "Question")
        self.assertEqual(
            clean("Contexte\n\nMatière : A\nB\n\nQuestion\n\nMatière : C\n\nFin"),
            "Contexte\n\nQuestion\n\nFin",
        )
        self.assertEqual(clean("Question sans matière"), "Question sans matière")
        self.assertEqual(
            clean("Matière : sans séparateur"), "Matière : sans séparateur"
        )

    def test_subject_removed_for_all_variants_without_changing_answer(self):
        for extra in (
            {"task": "QCM"},
            {"task": "QCU", "correct_answers": "A"},
            {"task": None, "answer": "Matière : réponse\n\nconservée"},
        ):
            with self.subTest(extra=extra):
                messages = self.converter.build_conversation_messages(self.item | extra)
                self.assertNotIn("Matière :", messages[1]["content"])
                self.assertNotIn("Cas clinique :", messages[1]["content"])
                self.assertIn("Un patient consulte.", messages[1]["content"])

                if extra["task"] is None:
                    self.assertEqual(messages[-1]["content"], extra["answer"])

    def test_invalid_annotations_raise(self):
        for change in (
            {"correct_answers": "A,A"},
            {"correct_answers": "F"},
            {"correct_answers": "A,"},
            {"answer_a": ""},
            {"task": "QCU"},
            {"task": "inconnu"},
            {"clinical_case": 42},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.converter.build_conversation_messages(self.item | change)

        with self.assertRaises(ValueError):
            self.converter.build_conversation_messages(
                {"question": "Question", "answer": None}
            )

    def test_negative_questions_are_excluded(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIsNone(
            self.converter._convert_example_to_prompt_completion(
                self.item | {"question": "Quelle proposition est fausse ?"}
            )
        )

    def test_instruction_only_question_preserves_clinical_context(self):
        item = self.item | {
            "question": "Parmi les propositions suivantes, laquelle est exacte ?"
        }
        content = self.converter.build_conversation_messages(item)[1]["content"]

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIn(item["clinical_case"], content)
        self.assertIn(item["question"], content)

    def test_json_objects_batching(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sources/MediQAl/mcqm/train.json"

            # Créer le dossier de sortie s’il n’existe pas encore.
            source.parent.mkdir(parents=True)

            # Enregistrer le texte dans le fichier de sortie.
            source.write_text((json.dumps(self.item) + "\n") * 3, encoding="utf-8")
            dataset = MediQAlDataset(source_root=root / "sources", batch_size=2)
            self.assertEqual(
                [len(batch) for batch in dataset.load_dataframes(source)], [2, 1]
            )


if __name__ == "__main__":
    unittest.main()
