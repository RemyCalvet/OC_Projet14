"""Durabilité, confidentialité, intégrité et contrôle HTTP de l'audit."""

import sqlite3
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.api.application import ApiApplication
from src.api.configuration.api_settings import ApiSettings
from src.api.inference.base.inference_backend import InferenceBackend
from src.api.inference.inference_result import InferenceResult
from src.api.inference.model_artifact import ModelArtifact
from src.common.generation.generation_result import GenerationResult
from src.common.generation.model_version import ModelVersion
from src.tracabilite.journal import AuditJournal, AuditUnavailableError


class AuditTests(unittest.TestCase):
    def test_full_inference_input_is_encrypted_and_recoverable(self):
        original = self.backend.generate.return_value
        captured = {'messages': [{'role': 'user', 'content': 'Entrée patient confidentielle'}],
                    'model_inputs': {'input_ids': [[10, 11, 12]]},
                    'generation_kwargs': {'max_new_tokens': 512}}
        self.backend.generate.return_value = InferenceResult(original.artifact,
            GenerationResult('Réponse confidentielle', 3, 2, False, captured), 'Système courant')
        response = self.client.post('/ask', json={'question': 'Entrée patient confidentielle', 'version': 'sft'})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response.status_code, 200)
        self.assertNotIn('Entrée patient confidentielle'.encode(), self.path.read_bytes())
        events = self.journal.read(request_id=response.json()['request_id'])
        self.assertNotIn('text', events[-1]['event']['inference_input'])
        full = self.journal.read(request_id=response.json()['request_id'], include_content=True)
        self.assertEqual(json.loads(full[-1]['event']['inference_input']['text']), captured)
        self.assertTrue(self.journal.verify()['valid'])

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = directory / "events.sqlite3"
        self.key = "Mon mot de passe libre : été $ !"
        self.journal = AuditJournal(self.path, self.key)
        self.backend = Mock(spec=InferenceBackend)
        self.backend.generate.return_value = InferenceResult(
            ModelArtifact(ModelVersion.SFT, "base", "revision", "system", run_id="run-1",
                          file_hashes={"adapter_model.safetensors": "abc"}),
            GenerationResult("Réponse confidentielle", 3, 2, False),
        )
        self.token = "Mon mot de passe $23!"
        settings = ApiSettings(directory, audit_path=self.path, audit_token=self.token,
                               audit_content_key=self.key, application_revision="image@sha256:123")
        self.client = self.enterContext(TestClient(ApiApplication.create_app(settings, self.backend)))
        self.headers = {"Authorization": "Bearer " + self.token}

    def test_success_is_correlated_encrypted_and_persistent(self):
        response = self.client.post("/ask", json={"question": "Donnée médicale", "version": "sft"})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response.status_code, 200)
        request_id = response.json()["request_id"]
        self.assertEqual(response.headers["x-request-id"], request_id)
        reopened = AuditJournal(self.path, self.key)
        events = reopened.read(request_id=request_id)
        self.assertEqual([row["event"]["kind"] for row in events], ["started", "completed"])
        self.assertNotIn("Donnée médicale".encode(), self.path.read_bytes())
        self.assertNotIn("Réponse confidentielle".encode(), self.path.read_bytes())
        completed = events[-1]["event"]
        self.assertEqual(completed["result"]["run_id"], "run-1")
        self.assertEqual(completed["provenance"]["adapter_files"]["adapter_model.safetensors"], "abc")
        self.assertNotIn("encrypted", str(events))
        content = reopened.read(request_id=request_id, include_content=True)
        self.assertEqual(content[0]["event"]["question"]["text"], "Donnée médicale")
        self.assertTrue(reopened.verify()["valid"])

    def test_failure_and_validation_are_traced_without_private_error(self):
        self.backend.generate.side_effect = RuntimeError("contenu privé")
        response = self.client.post("/ask", json={"question": "Question"})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response.status_code, 500)
        events = self.journal.read(request_id=response.headers["x-request-id"])
        self.assertEqual(events[-1]["event"]["error_type"], "RuntimeError")
        self.assertNotIn("contenu privé", str(events))
        invalid = self.client.post("/ask", json={"question": "", "max_new_tokens": 0})
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(self.journal.read(request_id=invalid.headers["x-request-id"])[0]["event"]["kind"], "rejected")

    def test_no_generation_when_initial_audit_write_fails(self):
        with patch.object(AuditJournal, "append", side_effect=AuditUnavailableError("indisponible")):
            response = self.client.post("/ask", json={})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response.status_code, 503)
        self.backend.generate.assert_not_called()

    def test_no_success_when_final_write_fails(self):
        self._original_append = AuditJournal.append

        with patch.object(AuditJournal, "append", autospec=True, side_effect=self._fail_completed):
            response = self.client.post("/ask", json={})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("answer", response.json())
        self.assertEqual(self.journal.read()[0]["event"]["kind"], "started")

    def _fail_completed(self, journal, request_id, kind, **data):
        if kind == "completed":
            raise AuditUnavailableError("indisponible")

        return self._original_append(journal, request_id, kind, **data)

    def _write_event(self, index):
        self.journal.append(str(index), "test")

    def test_logs_require_auth_and_reads_are_audited(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(self.client.get("/logs").status_code, 401)
        self.assertEqual(self.client.get("/logs", headers={"Authorization": "Bearer wrong"}).status_code, 401)
        self.client.post("/ask", json={})
        response = self.client.get("/logs?limit=1", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(len(response.json()["items"]), 1)
        self.assertEqual(response.json()["next_after"], 1)
        self.assertIn("logs_read", [row["event"]["kind"] for row in self.journal.read()])
        integrity = self.client.get("/logs/integrity", headers=self.headers)
        self.assertTrue(integrity.json()["valid"])
        self.assertEqual(self.client.get("/logs?limit=201", headers=self.headers).status_code, 422)

    def test_concurrent_writes_and_database_mutation_guards(self):
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(self._write_event, range(40)))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(self.journal.verify()["events"], 40)

        with closing(sqlite3.connect(self.path)) as connection, connection:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("DELETE FROM events")

            connection.execute("DROP TRIGGER events_no_update")
            connection.execute("UPDATE events SET payload = '{}' WHERE sequence = 3")

        self.assertFalse(self.journal.verify()["valid"])

    def test_without_key_only_fingerprints_are_kept(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(set(AuditJournal(self.path).protect("secret")), {"sha256"})

    def test_wrong_password_cannot_decrypt(self):
        self.journal.append("test", "started", question=self.journal.protect("confidentiel"))

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(AuditUnavailableError):
            AuditJournal(self.path, "autre mot de passe").read(include_content=True)

    def test_same_content_has_distinct_ciphertexts(self):
        first = self.journal.protect("texte")
        second = self.journal.protect("texte")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertNotEqual(first["encrypted"], second["encrypted"])

    def test_filtered_content_access_is_traced(self):
        request_id = self.client.post("/ask", json={"question": "Question secrète"}).json()["request_id"]
        response = self.client.get("/logs", params={"request_id": request_id, "include_content": True},
                                   headers=self.headers)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(response.json()["items"]), 2)
        self.assertEqual(response.json()["items"][0]["event"]["question"]["text"], "Question secrète")
        self.assertTrue(self.journal.read()[-1]["event"]["include_content"])

    def test_logs_disabled_without_configured_token(self):
        settings = ApiSettings(self.path.parent, audit_path=self.path)

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with TestClient(ApiApplication.create_app(settings, self.backend)) as client:
            self.assertEqual(client.get("/logs", headers=self.headers).status_code, 503)
