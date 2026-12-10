"""Lecture partagée des limites de tokens, sans environnement ni modèle réels."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.supervised_fine_tuning.configuration.token_settings import TokenSettings
from src.supervised_fine_tuning.configuration.sft_settings import SftSettings


class TokenSettingsTests(unittest.TestCase):
    def test_env_file_is_reloaded_and_training_uses_same_default(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            path = root / ".env"

            # Enregistrer le texte dans le fichier de sortie.
            path.write_text('SFT_MAX_TOKENS=4096 # contexte\nTOKEN_ANALYSIS_LIMITS="2048,4096"\n', encoding="utf-8")
            self.assertEqual(TokenSettings.load(root).analysis_limits, (2048, 4096))
            self.assertEqual(SftSettings(root, root / "run").max_length, 4096)
            path.write_text('SFT_MAX_TOKENS=8192\n', encoding="utf-8")
            self.assertEqual(TokenSettings.load(root).max_tokens, 8192)
            self.assertEqual(SftSettings(root, root / "run", max_length=1024).max_length, 1024)

            with patch.dict(os.environ, {"SFT_MAX_TOKENS": "512"}):
                self.assertEqual(TokenSettings.load(root).max_tokens, 8192)

    def test_invalid_values_fail_with_parameter_names(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)

            for value in ("0", "abc", "-1"):
                with self.subTest(value=value):
                    # Enregistrer le texte dans le fichier de sortie.
                    (root / ".env").write_text('TOKEN_ANALYSIS_LIMITS=' + value, encoding="utf-8")

                    with self.assertRaisesRegex(ValueError, "TOKEN_ANALYSIS_LIMITS"):
                        TokenSettings.load(root)
