"""Vérifier que les coordonnées des critères survivent à la sérialisation."""

import json
import unittest
from unittest.mock import Mock

from src.feature_engineering.annotations.french_grid_context import FrenchGridContext


class FrenchGridContextTests(unittest.TestCase):
    def test_positions_and_text_round_trip_without_column_shifts(self):
        text = "motif       Tri 1       Tri 2\n\ndouleur     grave       modérée\n  suite       signe à gauche\n"
        page = Mock()
        page.extract_text.return_value = text
        structured, legacy = FrenchGridContext.from_pages([page])
        parsed = json.loads(structured.partition("\n")[2])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(parsed[0]["lignes"][0], [1, [[0, "motif"], [12, "Tri 1"], [24, "Tri 2"]]])
        self.assertEqual(parsed[0]["lignes"][1], [3, [[0, "douleur"], [12, "grave"], [24, "modérée"]]])
        original = text.splitlines()

        for number, spans in parsed[0]["lignes"]:
            reconstructed = ""

            for position, value in spans:
                reconstructed = reconstructed.ljust(position) + value

            self.assertEqual(reconstructed, original[number - 1].rstrip())

        self.assertTrue(legacy.startswith("PAGE 1\n"))
        page.extract_text.assert_called_once_with(extraction_mode="layout")

    def test_empty_page_or_document_is_rejected(self):
        page = Mock()
        page.extract_text.return_value = "   \n"

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            FrenchGridContext.from_pages([page])

        with self.assertRaises(ValueError):
            FrenchGridContext.from_pages([])
