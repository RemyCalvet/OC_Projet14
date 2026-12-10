"""Mesurer la supervision sans appliquer de sélection ou modifier les conversations."""

import unittest
from unittest.mock import Mock

from src.supervised_fine_tuning.data.assistant_token_statistics import AssistantTokenStatistics


class AssistantTokenStatisticsTests(unittest.TestCase):
    def test_measurement_accepts_single_use_iterator(self):
        rows = [{"task": "triage", "messages": [{"role": "assistant", "content": "Réponse"}]}]
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        report = AssistantTokenStatistics.measure(iter(rows), tokenizer)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["tokens_assistant_apres"], {"triage": 3})
        tokenizer.encode.assert_called_once_with("Réponse", add_special_tokens=False)

    def test_measurement_counts_each_task_without_modifying_input(self):
        rows = [
            {"task": task, "messages": [{"role": "assistant", "content": task}]}
            for task in ("triage", "question")
        ]
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        before = repr(rows)
        report = AssistantTokenStatistics.measure(iter(rows), tokenizer)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(repr(rows), before)
        self.assertEqual(report["tokens_assistant_apres"], {"triage": 3, "question": 3})
        self.assertEqual(tokenizer.encode.call_count, 2)
