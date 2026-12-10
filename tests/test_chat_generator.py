"""Budgets de contexte et décodage de la génération partagée."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.common.generation.chat_generator import ChatGenerator
from src.common.generation.input_too_long_error import InputTooLongError
from tests.fakes.modele_factice import ModeleFactice
from tests.fakes.tokenizer_factice import TokenizerFactice


class ChatGeneratorTests(unittest.TestCase):
    def test_captures_actual_model_inputs_and_generation_options(self):
        result = ChatGenerator.generate(ModeleFactice(), TokenizerFactice(), 'Question',
                                       system_prompt='Système', max_new_tokens=2, capture_input=True)
        captured = result.inference_input

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(captured['model_inputs']['input_ids'], [[10, 11, 12]])
        self.assertEqual(captured['messages'][1]['content'], 'Question')
        self.assertEqual(captured['rendered_prompt'], 'Prompt de test avec marqueurs spéciaux')
        self.assertEqual(captured['generation_kwargs']['max_new_tokens'], 2)
        self.assertFalse(captured['generation_kwargs']['do_sample'])

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.model = ModeleFactice()
        self.tokenizer = TokenizerFactice()

    def test_template_is_applied_once_and_only_completion_is_returned(self):
        result = ChatGenerator.generate(
            self.model,
            self.tokenizer,
            "Question",
            system_prompt="Système",
            max_new_tokens=2,
        )

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            self.tokenizer.messages,
            [
                {"role": "system", "content": "Système"},
                {"role": "user", "content": "Question"},
            ],
        )
        self.assertEqual(result.answer, "Réponse DPO complète")
        self.assertEqual((result.input_tokens, result.generated_tokens), (3, 2))
        self.assertFalse(result.limit_reached)

    def test_eos_at_budget_is_distinct_from_unfinished_generation(self):
        unfinished = ChatGenerator.generate(
            self.model, self.tokenizer, "Q", max_new_tokens=1
        )
        finished = ChatGenerator.generate(
            self.model, self.tokenizer, "Q", max_new_tokens=2
        )

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertTrue(unfinished.limit_reached)
        self.assertFalse(finished.limit_reached)

    def test_input_and_model_context_limits_fail_before_generate(self):
        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.object(
            self.model, "generate", wraps=self.model.generate
        ) as generate:
            with self.assertRaises(InputTooLongError):
                # Demander au modèle de produire la réponse et ses informations de génération.
                ChatGenerator.generate(
                    self.model, self.tokenizer, "Q", max_input_tokens=2
                )

            self.model.config = SimpleNamespace(max_position_embeddings=4)

            with self.assertRaises(InputTooLongError):
                # Demander au modèle de produire la réponse et ses informations de génération.
                ChatGenerator.generate(
                    self.model, self.tokenizer, "Q", max_new_tokens=2
                )

            generate.assert_not_called()

    def test_raw_completion_remains_available_for_notebook_demonstrations(self):
        result = ChatGenerator.generate(
            self.model,
            self.tokenizer,
            "Deux plus deux",
            format_chat=False,
            max_new_tokens=2,
        )

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertFalse(result.limit_reached)
        self.assertEqual(result.input_tokens, 3)
