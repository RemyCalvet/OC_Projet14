"""Contrats des prompts et refus des annotations intégrées dans les convertisseurs."""

import unittest

from src.feature_engineering.base.formatting.prompt_selector import (
    MEDICAL_QUESTION_SYSTEM,
    TRIAGE_SYSTEM,
    PromptSelector,
)
from src.feature_engineering.implementations.frenchmedmcqa.french_med_mcqa_feature_engineering import (
    FrenchMedMCQAConverter,
)
from src.feature_engineering.implementations.mediqal.mediqal_feature_engineering import MediQAlConverter


class SFTFormatTests(unittest.TestCase):
    def test_prompt_selection_requires_a_known_explicit_priority(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(PromptSelector.for_level(None), MEDICAL_QUESTION_SYSTEM)

        for level in ("URGENCE_VITALE", "URGENCE_MODEREE", "CONSULTATION_DIFFEREE"):
            # Choisir les consignes correspondant à la priorité de triage.
            self.assertEqual(PromptSelector.for_level(level), TRIAGE_SYSTEM)

        for level in ("", "inconnue", [], False):
            with self.subTest(level=level), self.assertRaises(ValueError):
                # Choisir les consignes correspondant à la priorité de triage.
                PromptSelector.for_level(level)

    def test_both_converters_use_medical_prompt_without_triage_annotation(self):
        for converter, row in [
            (FrenchMedMCQAConverter(), {"question": "Quel mécanisme ?", "answer_a": "Mécanisme A", "correct_answers": [0]}),
            (MediQAlConverter(), {"question": "Quel mécanisme ?", "answer": "Mécanisme A", "clinical_case": "Un patient présente une détresse respiratoire."}),
        ]:
            with self.subTest(converter=type(converter).__name__):
                conversation = converter.convert_example(row)
                self.assertEqual(conversation["prompt"][0]["content"], MEDICAL_QUESTION_SYSTEM.strip())
                self.assertEqual(set(conversation), {"prompt", "completion"})

    def test_converters_refuse_inline_triage_even_with_a_formatted_target(self):
        item = {
            "level": "URGENCE_MODEREE",
            "prompt": [{"role": "system", "content": MEDICAL_QUESTION_SYSTEM},
                       {"role": "user", "content": "Description du patient"}],
            "completion": [{"role": "assistant", "content": "Niveau de priorité : URGENCE_MODEREE"}],
        }

        for converter in (FrenchMedMCQAConverter(), MediQAlConverter()):
            with self.assertRaisesRegex(ValueError, "référentiel séparé"):
                converter.convert_example(item)

    def test_converters_refuse_joined_or_french_annotations(self):
        raw = {"question": "Quel mécanisme ?", "answer": "Réponse", "answer_a": "Réponse", "correct_answers": [0]}

        for converter in (FrenchMedMCQAConverter(), MediQAlConverter()):
            for field, value in (("niveau_french", "2"), ("niveau_urgence", "URGENCE_VITALE"),
                                 ("annotation_french", {"niveau_french": None})):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "référentiel séparé"):
                    converter.convert_example(raw | {field: value})


    def test_priority_alone_cannot_turn_qcm_answer_into_triage_target(self):
        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            FrenchMedMCQAConverter().convert_example({
                "question": "Question médicale", "answer_a": "Réponse de connaissance",
                "correct_answers": [0], "level": "URGENCE_VITALE"})


if __name__ == "__main__":
    unittest.main()
