"""Configuration de l'API indépendante du dossier de lancement du terminal."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.api.configuration.api_settings import ApiSettings
from src.api.local_server import LocalServer

ROOT = Path(__file__).resolve().parents[1]


class ApiSettingsTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.env_path = Path(self.directory.name) / ".env"

    def test_environment_defaults_do_not_depend_on_working_directory(self):
        with patch.dict(os.environ, {}, clear=True):
            # Lire la configuration de l’API adaptée à son mode de lancement.
            settings = ApiSettings.from_environment(env_path=self.env_path)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(settings.root, ROOT)
        self.assertEqual(settings.device, "auto")
        self.assertTrue(settings.local_files_only)
        self.assertEqual(settings.max_input_tokens, 2048)

    def test_container_relative_paths_and_environment_settings(self):
        environment = {
            "API_SFT_RUN": "runs/sft_test",
            "API_DPO_RUN": "runs/dpo_test",
            "API_DEVICE": "cpu",
            "API_LOCAL_FILES_ONLY": "false",
            "API_MAX_INPUT_TOKENS": "4096",
        }

        with patch.dict(os.environ, environment, clear=True):
            # Lire la configuration de l’API adaptée à son mode de lancement.
            settings = ApiSettings.from_environment(use_process_environment=True)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(settings.sft_run, ROOT / "runs/sft_test")
        self.assertEqual(settings.dpo_run, ROOT / "runs/dpo_test")
        self.assertEqual(settings.device, "cpu")
        self.assertFalse(settings.local_files_only)
        self.assertEqual(settings.max_input_tokens, 4096)

    def test_invalid_environment_fails_explicitly(self):
        for name, value in [
            ("API_DEVICE", "autre"),
            ("API_LOCAL_FILES_ONLY", "peut-etre"),
            ("API_MAX_INPUT_TOKENS", "0"),
            ("API_MAX_INPUT_TOKENS", "abc"),
        ]:
            with self.subTest(variable=name, value=value):
                with patch.dict(os.environ, {name: value}, clear=True):
                    with self.assertRaises(ValueError):
                        # Lire la configuration de l’API adaptée à son mode de lancement.
                        ApiSettings.from_environment(use_process_environment=True)

    def test_dotenv_loads_audit_settings_without_mutating_environment(self):
        self.env_path.write_text(
            "API_DEVICE=cpu\nAPI_MAX_INPUT_TOKENS=4096\n"
            "API_AUDIT_TOKEN='mot de passe # $'\n"
            "API_AUDIT_CONTENT_KEY='clé # $ de chiffrement'\n"
            "API_SFT_RUN=runs/autre_sft\nAPI_DPO_RUN=\n", encoding="utf-8-sig")

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.dict(os.environ, {}, clear=True):
            # Lire la configuration de l’API adaptée à son mode de lancement.
            settings = ApiSettings.from_environment(env_path=self.env_path)
            self.assertNotIn("API_AUDIT_CONTENT_KEY", os.environ)

        self.assertEqual(settings.audit_token, "mot de passe # $")
        self.assertEqual(settings.audit_content_key, "clé # $ de chiffrement")
        self.assertEqual(settings.max_input_tokens, 4096)
        self.assertEqual(settings.sft_run, ROOT / "runs/autre_sft")
        self.assertIsNone(settings.dpo_run)

    def test_local_settings_ignore_process_values(self):
        self.env_path.write_text(
            "API_DEVICE=cpu\nAPI_AUDIT_TOKEN='jeton fichier'\n", encoding="utf-8")

        with patch.dict(os.environ, {"API_DEVICE": "cuda", "API_AUDIT_TOKEN": "",
                                     "API_MAX_INPUT_TOKENS": "8192"}, clear=True):
            # Lire la configuration de l’API adaptée à son mode de lancement.
            settings = ApiSettings.from_environment(env_path=self.env_path)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(settings.device, "cpu")
        self.assertEqual(settings.audit_token, "jeton fichier")
        self.assertEqual(settings.max_input_tokens, 2048)

    def test_invalid_dotenv_does_not_expose_secret(self):
        self.env_path.write_text("API_AUDIT_CONTENT_KEY='secret-invalide\n", encoding="utf-8")

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "API_AUDIT_CONTENT_KEY : valeur .env invalide") as error:
                # Lire la configuration de l’API adaptée à son mode de lancement.
                ApiSettings.from_environment(env_path=self.env_path)

        self.assertNotIn("secret-invalide", str(error.exception))

    def test_local_server_uses_dotenv_port_and_ignores_terminal(self):
        self.env_path.write_text("API_PORT=8123\n", encoding="utf-8")

        with patch.dict(os.environ, {"API_PORT": "9999"}, clear=True):
            # Lire la configuration de l’API adaptée à son mode de lancement.
            settings = ApiSettings.from_environment(env_path=self.env_path)

        with patch.object(ApiSettings, "from_environment", return_value=settings), patch(
            "src.api.local_server.uvicorn.run"
        ) as server:
            LocalServer.run()

        server.assert_called_once_with("src.api.main:app", host="127.0.0.1", port=8123, workers=1)

    def test_local_port_rejects_invalid_values(self):
        for port in ("0", "65536", "abc"):
            with self.subTest(port=port):
                # Enregistrer le texte dans le fichier de sortie.
                self.env_path.write_text(f"API_PORT={port}\n", encoding="utf-8")

                with self.assertRaises(ValueError):
                    # Lire la configuration de l’API adaptée à son mode de lancement.
                    ApiSettings.from_environment(env_path=self.env_path)
