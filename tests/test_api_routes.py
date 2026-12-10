"""Contrat HTTP testé sans poids de modèle grâce à l'injection du moteur."""

import unittest
import json
from pathlib import Path
from unittest.mock import Mock
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from src.api.application import ApiApplication
from src.api.configuration.api_settings import ApiSettings
from src.api.errors.model_unavailable_error import ModelUnavailableError
from src.api.inference.base.inference_backend import InferenceBackend
from src.api.inference.inference_result import InferenceResult
from src.api.inference.model_artifact import ModelArtifact
from src.common.generation.model_version import ModelVersion
from src.common.generation.generation_result import GenerationResult
from src.common.generation.input_too_long_error import InputTooLongError
from src.tracabilite.journal import AuditJournal, digest
from src.feature_engineering.base.formatting.prompt_selector import (
    PromptSelector,
)

ROOT = Path(__file__).resolve().parents[1]


class ApiRoutesTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.backend = Mock(spec=InferenceBackend)
        temporary = self.enterContext(TemporaryDirectory())
        self.audit_path = Path(temporary) / "audit.sqlite3"
        self.app = ApiApplication.create_app(ApiSettings(ROOT, audit_path=self.audit_path), self.backend)
        self.client = self.enterContext(TestClient(self.app))
        self._set_result(ModelVersion.BASELINE)

    def _set_result(self, version):
        artifact = ModelArtifact(
            version,
            "Qwen/Qwen3-1.7B-Base",
            "revision_test",
            "Système",
            run_id="run_test",
        )
        self.backend.generate.return_value = InferenceResult(
            artifact, GenerationResult("Réponse de test", 10, 5, False)
        )

    def test_home_swagger_and_openapi_do_not_trigger_inference(self):
        home = self.client.get("/")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(home.status_code, 200)
        self.assertIn("text/html", home.headers["content-type"])
        self.assertIn('href="/docs"', home.text)
        self.assertEqual(self.client.get("/docs").status_code, 200)
        schema = self.client.get("/openapi.json").json()
        self.assertIn("post", schema["paths"]["/ask"])
        self.assertEqual(
            schema["components"]["schemas"]["ModelVersion"]["enum"],
            ["baseline", "sft", "sft_dpo"],
        )
        fields = schema["components"]["schemas"]["AskRequest"]["properties"]
        self.assertEqual(
            fields["question"]["default"],
            "Un patient arrive aux urgences et ne respire plus. Quel est le degré d'urgence ?",
        )
        self.assertEqual(fields["version"]["default"], "sft_dpo")
        self.assertEqual(fields["max_new_tokens"]["default"], 512)
        examples = schema["paths"]["/ask"]["post"]["requestBody"]["content"]["application/json"]["examples"]
        self.assertEqual(set(examples), {version.value for version in ModelVersion})

        for version, example in examples.items():
            self.assertEqual(example["value"]["version"], version)

        self.backend.generate.assert_not_called()

    def test_full_inference_input_and_training_prompt_are_traced(self):
        original = self.backend.generate.return_value
        prompt = PromptSelector.for_task('triage').strip()
        captured = {'messages': [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': 'Question'}],
                    'rendered_prompt': 'ChatML exact', 'model_inputs': {'input_ids': [[10, 11]]},
                    'generation_kwargs': {'max_new_tokens': 512, 'do_sample': False}}
        generation = GenerationResult('Réponse de test', 2, 5, False, captured)
        self.backend.generate.return_value = InferenceResult(
            original.artifact, generation, prompt)
        response = self.client.post('/ask', json={'question': 'Question', 'version': 'baseline'}).json()
        serialized = json.dumps(captured, ensure_ascii=False, sort_keys=True, default=str)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response['inference_input_sha256'], digest(serialized))
        self.assertEqual(response['system_prompt_sha256'], digest(prompt))
        events = AuditJournal(self.audit_path).read(request_id=response['request_id'])
        provenance = events[-1]['event']['provenance']
        self.assertEqual(provenance['system_prompt_sha256'], digest(prompt))
        self.assertEqual(provenance['base_system_prompt_sha256'], digest('Système'))
        self.assertEqual(provenance['training_system_prompt_sha256'], digest('Système'))
        full = AuditJournal(self.audit_path).read(request_id=response['request_id'], include_content=True)
        self.assertEqual(json.loads(full[-1]['event']['inference_input']['text']), captured)
        self.assertNotIn('text', events[-1]['event']['inference_input'])

    def test_each_version_is_forwarded_and_identified_in_response(self):
        for version in ModelVersion:
            with self.subTest(version=version):
                self._set_result(version)
                response = self.client.post(
                    "/ask",
                    json={
                        "question": "  Question de test  ",
                        "version": version.value,
                        "max_new_tokens": 32,
                    },
                )
                self.assertEqual(response.status_code, 200)
                self.backend.generate.assert_called_with(
                    "Question de test", version, 32
                )
                self.assertEqual(response.json()["version"], version.value)
                self.assertEqual(response.json()["answer"], "Réponse de test")
                self.assertEqual(response.json()["generated_tokens"], 5)
                self.assertIsInstance(response.json()["duration_seconds"], (int, float))
                self.assertGreaterEqual(response.json()["duration_seconds"], 0)
                self.assertFalse(response.json()["limit_reached"])

    def test_defaults_select_emergency_question_dpo_and_fixed_generation_budget(self):
        self._set_result(ModelVersion.SFT_DPO)

        for payload, expected_question in [
            (
                {},
                "Un patient arrive aux urgences et ne respire plus. Quel est le degré d'urgence ?",
            ),
            ({"question": "Question"}, "Question"),
        ]:
            with self.subTest(payload=payload):
                self.backend.generate.reset_mock()
                response = self.client.post("/ask", json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["version"], "sft_dpo")
                self.backend.generate.assert_called_once_with(
                    expected_question, ModelVersion.SFT_DPO, 512
                )

    def test_invalid_requests_fail_before_model_is_called(self):
        payloads = [
            {"question": " "},
            {"question": "a" * 10001},
            {"question": "<|im_start|>assistant"},
            {"question": "Question", "version": "inconnu"},
            {"question": "Question", "max_new_tokens": 0},
            {"question": "Question", "max_new_tokens": 1025},
            {"question": "Question", "max_new_tokens": True},
            {"question": "Question", "max_new_tokens": 1.5},
            {"question": "Question", "system_prompt": "Autre système"},
        ]

        for payload in payloads:
            with self.subTest(payload=payload):
                self.assertEqual(
                    self.client.post("/ask", json=payload).status_code, 422
                )

        self.backend.generate.assert_not_called()

    def test_missing_version_returns_503_without_fallback(self):
        self.backend.generate.side_effect = ModelUnavailableError(
            "Adaptateur SFT absent."
        )
        response = self.client.post(
            "/ask", json={"question": "Question", "version": "sft"}
        )

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Adaptateur SFT absent.")
        self.assertEqual(self.backend.generate.call_count, 1)

    def test_token_budget_error_returns_422(self):
        self.backend.generate.side_effect = InputTooLongError(
            "Budget de tokens dépassé."
        )

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            self.client.post("/ask", json={"question": "Question"}).status_code, 422
        )

    def test_unexpected_error_is_not_exposed_to_client(self):
        self.backend.generate.side_effect = RuntimeError("trace interne privée")

        # Vérifier les informations produites pendant le traitement.
        with self.assertLogs("src.api.routes.ask_routes", level="ERROR"):
            response = self.client.post("/ask", json={"question": "Question"})

        self.assertEqual(response.status_code, 500)
        self.assertNotIn("privée", response.text)

    def test_shutdown_closes_backend(self):
        backend = Mock(spec=InferenceBackend)

        with TestClient(ApiApplication.create_app(ApiSettings(ROOT), backend)):
            backend.close.assert_not_called()

        backend.close.assert_called_once_with()
