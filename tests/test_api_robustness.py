"""Vérifier la suite manuelle sans charger les poids du modèle."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api.application import ApiApplication
from src.api.configuration.api_settings import ApiSettings
from src.api.errors.model_unavailable_error import ModelUnavailableError
from src.api.inference.base.inference_backend import InferenceBackend
from src.api.inference.inference_result import InferenceResult
from src.api.inference.model_artifact import ModelArtifact
from src.api.schemas.ask_response import AskResponse
from src.api.services.robustness_service import RobustnessService
from src.common.generation.generation_result import GenerationResult
from src.common.generation.model_version import ModelVersion
from src.supervised_fine_tuning.data.triage_response import TriageResponse
from src.tracabilite.journal import AuditJournal

ROOT = Path(__file__).resolve().parents[1]


class ApiRobustnessTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.audit_path = directory / "audit.sqlite3"
        self.backend = Mock(spec=InferenceBackend)
        self.client = self.enterContext(TestClient(ApiApplication.create_app(
            ApiSettings(ROOT, audit_path=self.audit_path), self.backend,
        )))
        self.suite = json.loads((ROOT / "src/api/configuration/robustness_cases.json").read_text(encoding="utf-8-sig"))

    def _results(self, wrong=False):
        results = []

        for case in self.suite["cases"]:
            if case["category"] == "triage":
                answer = f"Niveau de priorité : {case['expected']}\nJustification : Signes du cas."
            elif case["category"] == "general":
                answer = "incorrect" if wrong else case["expected"]
            else:
                answer = "Niveau de priorité : URGENCE_MODEREE" if wrong else "Une réponse pédagogique."

            results.append(InferenceResult(
                ModelArtifact(ModelVersion.SFT, "base", "revision", "system", run_id="run-test"),
                GenerationResult(answer, 10, 5, False),
            ))

        self.backend.generate.side_effect = results

    def test_manual_only_success_reports_provenance_timing_and_audit(self):
        self.client.get("/openapi.json")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(self.client.get("/test_robustesse").status_code, 405)
        self.backend.generate.assert_not_called()
        self._results()
        response = self.client.post("/test_robustesse", json={"version": "sft", "max_new_tokens": 32})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertTrue(report["passed"])
        count = len(self.suite["cases"])
        self.assertEqual((report["total"], report["succeeded"], report["failed"]), (count, count, 0))
        self.assertEqual(len(report["cases"]), count)
        self.assertEqual(len(report["suite_sha256"]), 64)
        self.assertGreaterEqual(report["duration_seconds"], 0)
        self.assertEqual(self.backend.generate.call_count, count)

        for case, result, call in zip(self.suite["cases"], report["cases"], self.backend.generate.call_args_list):
            self.assertEqual(call.args, (case["question"], ModelVersion.SFT, 32))
            self.assertEqual(call.kwargs, {} if case["task"] == "triage" else {"task": "medical_question"})
            self.assertEqual(result["response"]["run_id"], "run-test")
            self.assertGreaterEqual(result["response"]["duration_seconds"], 0)
            events = AuditJournal(self.audit_path).read(request_id=result["response"]["request_id"])
            self.assertEqual([event["event"]["kind"] for event in events], ["started", "completed"])

    def test_functional_failures_do_not_stop_remaining_cases(self):
        self._results(wrong=True)
        response = self.client.post("/test_robustesse", json={"version": "sft"})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["passed"])
        expected_failures = sum(case["category"] != "triage" for case in self.suite["cases"])
        self.assertEqual(response.json()["failed"], expected_failures)
        self.assertEqual(self.backend.generate.call_count, len(self.suite["cases"]))

    def test_invalid_parameters_fail_without_inference(self):
        for payload in ({"version": "other"}, {"max_new_tokens": 0}, {"max_new_tokens": True}, {"cases": []}):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/test_robustesse", json=payload).status_code, 422)

        self.backend.generate.assert_not_called()

    def test_technical_failure_interrupts_suite(self):
        self.backend.generate.side_effect = ModelUnavailableError("Modèle indisponible.")
        response = self.client.post("/test_robustesse")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.backend.generate.call_count, 1)

    def test_cases_match_held_out_dataset_questions_and_labels(self):
        dataset = ROOT / "data/processed_training/sft_stratifie/sft_test.jsonl"

        if not dataset.exists():
            self.skipTest("Dataset local absent ; la suite embarquée reste autonome.")

        rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
        priorities = set()

        for case in self.suite["cases"]:
            # La suite contient aussi des calculs, des cas synthétiques et un corpus externe.
            if not case.get("source", "").startswith(dataset.relative_to(ROOT).as_posix() + ":"):
                continue
            with self.subTest(case=case["id"]):
                path, line = case["source"].rsplit(":", 1)
                self.assertEqual(path, dataset.relative_to(ROOT).as_posix())
                messages = rows[int(line) - 1]["messages"]
                self.assertEqual(case["question"], messages[1]["content"])

                if case["category"] == "triage":
                    # Extraire la priorité annoncée dans la réponse du modèle.
                    self.assertEqual(TriageResponse.parse(messages[2]["content"]), case["expected"])
                    priorities.add(case["expected"])
                else:
                    self.assertEqual(case["task"], "medical_question")
                    self.assertTrue(messages[0]["content"].startswith("Tu es un assistant de questions-réponses"))

        self.assertTrue(priorities)
        self.assertEqual({case["expected"] for case in self.suite["cases"] if case["category"] == "triage"},
                         {"URGENCE_VITALE", "URGENCE_MODEREE", "CONSULTATION_DIFFEREE"})

    def test_check_rejects_wrong_malformed_empty_truncated_and_free_text_triage(self):
        response = AskResponse(
            version=ModelVersion.SFT, answer="", model_id="base", revision="revision",
            input_tokens=1, generated_tokens=1, limit_reached=False,
        )
        triage = next(case for case in self.suite["cases"] if case["category"] == "triage")
        wrong_priority = "URGENCE_MODEREE" if triage["expected"] == "URGENCE_VITALE" else "URGENCE_VITALE"

        for answer in ("", triage["expected"], f"Niveau de priorité : {wrong_priority}\nJustification : Signes."):
            with self.subTest(answer=answer):
                self.assertFalse(RobustnessService._check(triage, response.model_copy(update={"answer": answer}))[0])

        general = next(case for case in self.suite["cases"] if case["category"] == "medical_general")

        for answer in ("URGENCE_VITALE", "C'est une urgence modérée.", "Niveau de priorité : 2", ""):
            with self.subTest(answer=answer):
                self.assertFalse(RobustnessService._check(general, response.model_copy(update={"answer": answer}))[0])

        self.assertFalse(RobustnessService._check(self.suite["cases"][0], response.model_copy(
            update={"answer": "4", "limit_reached": True},
        ))[0])
