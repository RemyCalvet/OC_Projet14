"""Mesures des limites avec un tokenizer simulé, sans poids ni données cliniques."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from src.analyse_exploratoire.token_length_overview import TokenLengthOverview


class TokenLengthOverviewTests(unittest.TestCase):
    def test_complete_template_and_strict_limit_use_input_ids_not_dictionary_length(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = [
            {"input_ids": [1] * 2048, "attention_mask": [1] * 2048},
            {"input_ids": [1] * 2049, "attention_mask": [1] * 2049}]
        rows = [{"identity": {"dataset": "MediQAl"}, "task": task,
                 "user": "Question de test", "answer": "Réponse de test"}
                for task in ("triage", "medical_question")]

        with TemporaryDirectory() as directory:
            path = Path(directory) / "sft.jsonl"

            # Enregistrer le texte dans le fichier de sortie.
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            overview = TokenLengthOverview.load(path, tokenizer=tokenizer)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(overview.frame["Tokens"].tolist(), [2048, 2049])
        counts = overview.exceedances().set_index("Limite (tokens)")
        self.assertEqual(counts.loc[2048, "Dépassements"], 1)
        self.assertEqual(counts.loc[4096, "Dépassements"], 0)
        self.assertEqual(overview.summary().loc["GLOBAL", "Maximum"], 2049)
        self.assertEqual(len(overview.summary("Tâche")), 2)
        self.assertEqual(len(overview.exceedances("Dataset")), 3)
        messages = tokenizer.apply_chat_template.call_args_list[0].args[0]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant"])

    def test_empty_file_is_reported_explicitly(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"

            # Enregistrer le texte dans le fichier de sortie.
            path.write_text("", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Aucune conversation"):
                TokenLengthOverview.load(path, tokenizer=Mock())
