"""Sérialisation des requêtes et sélection des politiques sans poids Qwen."""

import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from unittest.mock import Mock, patch

from src.api.configuration.api_settings import ApiSettings
from src.api.errors.model_unavailable_error import ModelUnavailableError
from src.api.inference.local_qwen_backend import LocalQwenBackend
from src.api.inference.loaded_model import LoadedModel
from src.api.inference.model_artifact import ModelArtifact
from src.api.inference.model_catalog import ModelCatalog
from src.api.inference.model_loader import ModelLoader
from src.common.generation.model_version import ModelVersion
from src.common.generation.generation_result import GenerationResult
from tests.fakes.modele_factice import ModeleFactice
from tests.fakes.tokenizer_factice import TokenizerFactice
from src.feature_engineering.base.formatting.prompt_selector import (
    PromptSelector, TRIAGE_SYSTEM,
)


class ApiBackendTests(unittest.TestCase):
    def test_current_system_applies_to_all_policies_without_changing_training_provenance(self):
        original = PromptSelector.for_task('triage')

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(original, TRIAGE_SYSTEM)

        with patch('src.api.inference.local_qwen_backend.ChatGenerator.generate',
                   return_value=GenerationResult('Réponse', 10, 5, False)) as generate:
            for version in ModelVersion:
                result = self.backend.generate('Question', version, 32)
                effective = generate.call_args.kwargs['system_prompt']
                self.assertEqual(effective, TRIAGE_SYSTEM.strip())
                self.assertEqual(result.effective_system_prompt, effective)
                self.assertEqual(result.artifact.system_prompt, 'Système')
                self.assertTrue(generate.call_args.kwargs['capture_input'])

            general = self.backend.generate('Question', ModelVersion.SFT_DPO, 32, task='medical_question')

            # Choisir les consignes correspondant à la tâche demandée.
            self.assertEqual(generate.call_args.kwargs['system_prompt'], PromptSelector.for_task('medical_question').strip())
            self.assertEqual(general.effective_system_prompt, PromptSelector.for_task('medical_question').strip())

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.model = ModeleFactice()

        # Le vrai loader renvoie d'abord Base sans adaptateur ; la doublure garde
        # cette identité jusqu'au premier set_adapter effectué par le moteur.
        self.model.active_adapter = "baseline"
        self.loader = Mock(spec=ModelLoader)
        self.loader.load_base.return_value = LoadedModel(self.model, TokenizerFactice())
        self.catalog = Mock(spec=ModelCatalog)
        self.catalog.resolve.side_effect = self._resolve_artifact
        self.backend = LocalQwenBackend(
            ApiSettings(Path.cwd()), catalog=self.catalog, loader=self.loader
        )
        self.addCleanup(self.backend.close)
        self.observations = []
        self.active = 0
        self.maximum_active = 0
        self.guard = Lock()

    @staticmethod
    def _resolve_artifact(version):
        return ModelArtifact(version, "Qwen/Qwen3-1.7B-Base", "revision", "Système")

    def _capture_generation(self, model, tokenizer, question, **options):
        with self.guard:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)

        try:
            # Attendre avant la prochaine tentative.
            time.sleep(0.01)
            selected = "baseline" if model.disabled else model.active_adapter
            self.observations.append(selected)

            return GenerationResult(selected, 10, 2, False)
        finally:
            with self.guard:
                self.active -= 1

    def _request_version(self, version):
        return self.backend.generate("Question", version, 2)

    def test_loading_is_lazy_and_base_is_shared_across_versions(self):
        self.loader.load_base.assert_not_called()
        versions = [
            ModelVersion.BASELINE,
            ModelVersion.SFT,
            ModelVersion.BASELINE,
            ModelVersion.SFT_DPO,
            ModelVersion.SFT,
        ]

        with patch(
            "src.api.inference.local_qwen_backend.ChatGenerator.generate",
            side_effect=self._capture_generation,
        ):
            results = [self._request_version(version) for version in versions]

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            [result.generation.answer for result in results],
            [v.value for v in versions],
        )
        self.loader.load_base.assert_called_once()
        self.assertEqual(self.loader.load_adapter.call_count, 2)
        self.assertFalse(self.model.disabled)
        self.assertTrue(
            all(not parameter.requires_grad for parameter in self.model.parameters())
        )

    def test_concurrent_requests_do_not_mix_adapters(self):
        versions = [ModelVersion.SFT, ModelVersion.SFT_DPO, ModelVersion.BASELINE] * 3

        with patch(
            "src.api.inference.local_qwen_backend.ChatGenerator.generate",
            side_effect=self._capture_generation,
        ):
            # Préparer les appels parallèles avec le nombre de tâches autorisé.
            with ThreadPoolExecutor(max_workers=3) as executor:
                results = list(executor.map(self._request_version, versions))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(self.maximum_active, 1)
        self.assertEqual(
            [result.generation.answer for result in results],
            [v.value for v in versions],
        )

    def test_failed_adapter_load_is_not_replaced_by_baseline(self):
        self.loader.load_adapter.side_effect = OSError("poids absents")

        # Vérifier les informations produites pendant le traitement.
        with self.assertLogs("src.api.inference.local_qwen_backend", level="ERROR"):
            with self.assertRaises(ModelUnavailableError):
                self._request_version(ModelVersion.SFT)

        with patch(
            "src.api.inference.local_qwen_backend.ChatGenerator.generate",
            side_effect=self._capture_generation,
        ):
            self._request_version(ModelVersion.BASELINE)

        self.assertEqual(self.loader.load_base.call_count, 2)

    def test_baseline_context_is_restored_when_generation_fails(self):
        with patch(
            "src.api.inference.local_qwen_backend.ChatGenerator.generate",
            side_effect=self._capture_generation,
        ):
            self._request_version(ModelVersion.SFT)

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(
            "src.api.inference.local_qwen_backend.ChatGenerator.generate",
            side_effect=RuntimeError("échec"),
        ):
            with self.assertRaises(RuntimeError):
                self._request_version(ModelVersion.BASELINE)

        self.assertFalse(self.model.disabled)
