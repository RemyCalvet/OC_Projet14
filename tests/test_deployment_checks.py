"""Prévol des fichiers locaux et smoke test HTTP sans lancer de conteneur."""

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from docker_deployment.check_assets import DeploymentAssetsCheck
from docker_deployment.smoke_test import DeploymentSmokeTest
from src.api.configuration.api_settings import ApiSettings
from src.api.inference.model_artifact import ModelArtifact
from src.common.generation.model_version import ModelVersion


class DeploymentChecksTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.index = self.root / "model.safetensors.index.json"
        self.index.write_text(
            json.dumps(
                {
                    "weight_map": {
                        "weight_a": "part-1.safetensors",
                        "weight_b": "part-2.safetensors",
                    }
                }
            ),
            encoding="utf-8",
        )
        self.missing_chunk = False
        self.requests = []

    @staticmethod
    def _artifact(version):
        return ModelArtifact(
            version, "Qwen/Qwen3-1.7B-Base", "revision_test", "Système"
        )

    def _cached_shard(self, model_id, revision, filename, *, cache_dir):
        self.assertEqual(cache_dir, self.root / "data/baseModel/hub")
        if filename == "model.safetensors" or (
            self.missing_chunk and filename == "part-2.safetensors"
        ):
            raise FileNotFoundError(filename)

        return self.index if filename.endswith("index.json") else self.root / filename

    def _http_response(self, request, **options):
        # Transformer le texte JSON en données utilisables par le programme.
        payload = json.loads(request.data)
        self.requests.append(payload)

        # Convertir les données en texte JSON pour les conserver ou les transmettre.
        return io.StringIO(
            json.dumps({"version": payload["version"], "generated_tokens": 8})
        )

    def test_cache_check_is_offline_and_refuses_nonexistent_files(self):
        cached = self.root / "config.json"
        cached.write_text("{}", encoding="utf-8")

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(
            "docker_deployment.check_assets.try_to_load_from_cache", return_value=str(cached)
        ) as lookup:
            self.assertEqual(
                DeploymentAssetsCheck._cached_file("repo", "revision", "config.json", cache_dir=self.root),
                cached,
            )
            lookup.assert_called_once_with("repo", "config.json", revision="revision", cache_dir=self.root)

        with patch("docker_deployment.check_assets.try_to_load_from_cache", return_value=None):
            with self.assertRaises(FileNotFoundError):
                DeploymentAssetsCheck._cached_file("repo", "revision", "config.json", cache_dir=self.root)

    def test_free_password_is_accepted_before_model_checks(self):
        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(
            "docker_deployment.check_assets.ApiSettings.from_environment",
            return_value=ApiSettings(self.root, audit_content_key="invalid-test-key"),
        ), patch("docker_deployment.check_assets.ModelCatalog") as catalog:
            with patch("docker_deployment.check_assets.ClinicalData.create_tokenizer", side_effect=RuntimeError("stop-model-check")):
                with self.assertRaisesRegex(RuntimeError, "stop-model-check"):
                    DeploymentAssetsCheck.run()

        catalog.assert_called_once()
        self.assertFalse((self.root / "data/audit/events.sqlite3").exists())

    def test_all_sharded_weights_and_all_policies_are_checked(self):
        with patch(
            "docker_deployment.check_assets.ApiSettings.from_environment",
            return_value=ApiSettings(self.root),
        ):
            with patch(
                "docker_deployment.check_assets.ClinicalData.create_tokenizer"
            ) as tokenizer:
                with patch("docker_deployment.check_assets.ModelCatalog") as catalog:
                    catalog.return_value.resolve.side_effect = self._artifact

                    with patch.object(
                        DeploymentAssetsCheck,
                        "_cached_file",
                        side_effect=self._cached_shard,
                    ) as cached:
                        DeploymentAssetsCheck.run()

        tokenizer.assert_called_once()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            [call.args[0] for call in catalog.return_value.resolve.call_args_list],
            list(ModelVersion),
        )
        checked = {call.args[2] for call in cached.call_args_list}
        self.assertTrue(
            {"config.json", "part-1.safetensors", "part-2.safetensors"}.issubset(
                checked
            )
        )

    def test_missing_shard_blocks_deployment_preflight(self):
        self.missing_chunk = True

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(
            "docker_deployment.check_assets.ApiSettings.from_environment",
            return_value=ApiSettings(self.root),
        ):
            with patch("docker_deployment.check_assets.ClinicalData.create_tokenizer"):
                with patch("docker_deployment.check_assets.ModelCatalog") as catalog:
                    catalog.return_value.resolve.side_effect = self._artifact

                    with patch.object(
                        DeploymentAssetsCheck,
                        "_cached_file",
                        side_effect=self._cached_shard,
                    ):
                        with self.assertRaises(FileNotFoundError):
                            DeploymentAssetsCheck.run()

    def test_requested_cuda_is_checked_before_replacement(self):
        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(
            "docker_deployment.check_assets.ApiSettings.from_environment",
            return_value=ApiSettings(self.root, device="cuda"),
        ):
            with patch("docker_deployment.check_assets.ClinicalData.create_tokenizer"):
                with patch("docker_deployment.check_assets.ModelCatalog") as catalog:
                    catalog.return_value.resolve.side_effect = self._artifact

                    with patch.object(
                        DeploymentAssetsCheck,
                        "_cached_file",
                        return_value=self.root / "weights",
                    ):
                        with patch("torch.cuda.is_available", return_value=False):
                            with self.assertRaisesRegex(RuntimeError, "GPU CUDA"):
                                DeploymentAssetsCheck.run()

    def test_smoke_test_calls_three_versions_and_returns_to_baseline(self):
        with patch(
            "docker_deployment.smoke_test.urllib.request.urlopen",
            side_effect=self._http_response,
        ):
            DeploymentSmokeTest.run()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            [item["version"] for item in self.requests],
            ["baseline", "sft", "sft_dpo", "baseline"],
        )
        self.assertTrue(all(item["max_new_tokens"] == 8 for item in self.requests))

    def test_smoke_test_refuses_wrong_policy(self):
        wrong = io.StringIO(json.dumps({"version": "sft", "generated_tokens": 8}))

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch("docker_deployment.smoke_test.urllib.request.urlopen", return_value=wrong):
            with self.assertRaises(ValueError):
                DeploymentSmokeTest.run()

    def test_smoke_test_refuses_empty_generation(self):
        empty = io.StringIO(json.dumps({"version": "baseline", "generated_tokens": 0}))

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch("docker_deployment.smoke_test.urllib.request.urlopen", return_value=empty):
            with self.assertRaises(ValueError):
                DeploymentSmokeTest.run()
