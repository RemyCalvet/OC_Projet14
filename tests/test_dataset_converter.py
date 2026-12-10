"""Vérifications du contrat et de la conversion des labels FrenchMedMCQA."""

import json
import unittest

from src.feature_engineering.base.datasets.base.dataset_converter import DatasetConverter
from src.feature_engineering.implementations.frenchmedmcqa.french_med_mcqa_feature_engineering import (
    FrenchMedMCQAConverter,
)
from tests.fakes.exclusion_recognizes_parenthesized_plurals_converter import (
    ExclusionRecognizesParenthesizedPluralsConverter,
)
from tests.fakes.exclusion_terms_can_be_extended_converter import (
    ExclusionTermsCanBeExtendedConverter,
)
from tests.fakes.exclusion_terms_with_punctuation_converter import (
    ExclusionTermsWithPunctuationConverter,
)
from tests.fakes.multiple_choice_instructions_are_removed_converter import (
    MultipleChoiceInstructionsAreRemovedConverter,
)


class FrenchMedMCQAConverterTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.converter = FrenchMedMCQAConverter()
        self.item = {
            "subject_name": "Cardiologie",
            "question": "Quels mécanismes sont impliqués ?",
            "answers": {
                "A": "Première réponse",
                "B": "Distracteur",
                "C": "Autre réponse",
            },
            "correct_answers": ["C", "A"],
        }

    def test_abstraction_cannot_be_instantiated(self):
        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(TypeError):
            DatasetConverter()

        self.assertIsInstance(self.converter, DatasetConverter)

    def test_prepared_format_and_multiple_answers(self):
        result = self.converter._convert_example_to_prompt_completion(self.item)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual([m["role"] for m in result["prompt"]], ["system", "user"])
        self.assertEqual(
            result["prompt"][1]["content"],
            "Matière : Cardiologie\n\nQuels mécanismes sont impliqués ?",
        )
        self.assertEqual(
            result["completion"],
            [{"role": "assistant", "content": "Première réponse, Autre réponse"}],
        )
        self.assertNotIn("Distracteur", json.dumps(result))
        self.assertEqual(self.item["correct_answers"], ["C", "A"])

    def test_raw_columns_and_zero_based_indices(self):
        result = self.converter._convert_example_to_prompt_completion(
            {
                "question": "Question",
                "answer_a": "Oui",
                "answer_e": "Aussi",
                "correct_answers": [4, 0],
            }
        )

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(result["completion"][0]["content"], "Oui, Aussi")
        self.assertEqual(result["prompt"][1]["content"], "Question")

    def test_multiple_choice_instructions_are_removed(self):
        # Tester le nettoyage indépendamment des termes exclus configurés.

        converter = MultipleChoiceInstructionsAreRemovedConverter()
        prefixes = (
            "Parmi les propositions suivantes",
            "Parmi les propositions suivantes, laquelle est exacte?",
            "Parmi les propositions suivantes, une seule est exacte, Laquelle?",
            "Parmi les propositions suivantes, indiquer celle qui est exacte.",
            "Parmi les propositions suivantes, cocher celle qui est exacte.",
            "Parmi les propositions suivantes, indiquer celle qui est vraie.",
            "PARMI LES PROPOSITIONS SUIVANTES, une seule est exacte. Laquelle?",
            "Parmi les propositions suivantes, donner la réponse exacte.",
        )

        for prefix in prefixes:
            with self.subTest(prefix=prefix):
                item = self.item | {"question": prefix + " La médullosurrénale:"}
                result = converter._convert_example_to_prompt_completion(item)
                self.assertEqual(
                    result["prompt"][1]["content"],
                    "Matière : Cardiologie\n\nLa médullosurrénale:",
                )
                self.assertEqual(item["question"], prefix + " La médullosurrénale:")

    def test_question_context_and_unrelated_questions_are_preserved(self):
        clean = self.converter._remove_multiple_choice_instructions

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            clean(
                "Parmi les propositions suivantes concernant la doxycycline, une seule est exacte; laquelle?"
            ),
            "concernant la doxycycline,",
        )
        self.assertEqual(
            clean("Quelle réponse est exacte?"), "Quelle réponse est exacte?"
        )
        self.assertEqual(
            clean(
                "Parmi les propositions suivantes, quel mécanisme explique ce symptôme?"
            ),
            "quel mécanisme explique ce symptôme?",
        )

        with self.assertRaisesRegex(ValueError, "consignes de QCM"):
            clean("Parmi les propositions suivantes, laquelle est exacte?")

    def test_exclusion_terms_can_be_extended(self):

        item = self.item | {"question": "Une RÉPONSE  INTERDITE."}

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIsNone(
            ExclusionTermsCanBeExtendedConverter()._convert_example_to_prompt_completion(
                item
            )
        )
        self.assertIsNotNone(self.converter._convert_example_to_prompt_completion(item))
        self.assertEqual(item["question"], "Une RÉPONSE  INTERDITE.")

    def test_exclusion_terms_with_punctuation(self):
        # Vérifier aussi la configuration réelle, pas seulement une sous-classe.
        self.assertIsNone(
            FrenchMedMCQAConverter._exclude_example_containing_terms(
                {"question": "Donner la (les) réponse(s) exacte(s)."}
            )
        )

        for question in (
            "Donner la (les) réponse(s) exacte(s).",
            "Réponse(s) exacte(s):",
            "RÉPONSE(S)  EXACTE(S) ?",
            "réponse(s) exacte(s)",
            "réponse(s) exacte(s)concernant les lymphocytes",
            "Ce résultat est faux.",
        ):
            with self.subTest(question=question):
                self.assertIsNone(
                    ExclusionTermsWithPunctuationConverter._exclude_example_containing_terms(
                        {"question": question}
                    )
                )

        for question in (
            "Une réponse exacte.",
            "préréponse(s) exacte(s).",
            "réponse(s) exacte(suffixe)",
            "Ce résultat est faussement décrit.",
        ):
            with self.subTest(question=question):
                self.assertIsNotNone(
                    ExclusionTermsWithPunctuationConverter._exclude_example_containing_terms(
                        {"question": question}
                    )
                )

    def test_exclusion_recognizes_parenthesized_plurals(self):

        for question in (
            "indiquer celle(s) qui est (sont) exacte(s).",
            "Les propositions EXACTES.",
            "exacte(s)concernant les lymphocytes",
        ):
            with self.subTest(question=question):
                self.assertIsNone(
                    ExclusionRecognizesParenthesizedPluralsConverter._exclude_example_containing_terms(
                        {"question": question}
                    )
                )

        self.assertIsNotNone(
            ExclusionRecognizesParenthesizedPluralsConverter._exclude_example_containing_terms(
                {"question": "Les propositions inexactes."}
            )
        )
        self.assertIsNone(
            FrenchMedMCQAConverter._exclude_example_containing_terms(
                {"question": "indiquer celle(s) qui est (sont) exacte(s)."}
            )
        )

    def test_negative_answer_variants_exclude_whole_example(self):
        for question in (
            "Quelle proposition est fausse ?",
            "Laquelle EST FAUSSE ?",
            "Quelle proposition est inexacte ?",
            "Lesquelles sont inexactes ?",
            "Lequel est faux ?",
            "Lesquels sont faux ?",
            "Quelle réponse est incorrecte ?",
            "Lesquelles sont erronées ?",
            "Laquelle est\n\tinexacte ?",
            "Laquelle est\u00a0fausse ?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(
                    self.converter._convert_example_to_prompt_completion(
                        self.item | {"question": question}
                    )
                )

    def test_negative_terms_outside_question_do_not_exclude_example(self):
        item = self.item | {
            "answers": {
                "A": "Cette proposition est fausse",
                "C": "Cette proposition est inexacte",
            },
            "metadata": [{"note": "Ce résultat est incorrect"}],
            "subject_name": "Ce libellé est erroné",
        }
        result = self.converter._convert_example_to_prompt_completion(item)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIsNotNone(result)
        self.assertEqual(
            result["completion"][0]["content"],
            "Cette proposition est fausse, Cette proposition est inexacte",
        )

    def test_positive_questions_and_word_prefixes_are_preserved(self):
        for question in (
            "Quelle proposition est exacte ?",
            "Quelle réponse est correcte ?",
            "Ce résultat est faussement positif ?",
            "Ce résultat est inexactement décrit ?",
        ):
            with self.subTest(question=question):
                self.assertIsNotNone(
                    self.converter._convert_example_to_prompt_completion(
                        self.item | {"question": question}
                    )
                )

    def test_invalid_labels_are_rejected_instead_of_selecting_wrong_answers(self):
        for labels in ([-1], [5], [True], [], ["Z"], ["A", "A"]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                self.converter._convert_example_to_prompt_completion(
                    self.item | {"correct_answers": labels}
                )

    def test_missing_target_or_question_is_rejected(self):
        for changes in ({"correct_answers": ["E"]}, {"question": " "}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.converter._convert_example_to_prompt_completion(
                    self.item | changes
                )


if __name__ == "__main__":
    unittest.main()
