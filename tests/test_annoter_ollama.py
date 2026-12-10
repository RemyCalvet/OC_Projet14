"""Vérifier la reprise locale sans serveur Ollama ni corpus réel."""

import json
import argparse
import hashlib
import os
import unittest
from threading import Barrier, Event, Lock
from concurrent.futures import wait as wait_futures
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.feature_engineering.cli import annoter_ollama
from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.feature_engineering.configuration.annotation_settings import configured_workers, configured_context
from src.feature_engineering.ollama import OllamaError


class AnnoterOllamaTests(unittest.TestCase):
    def test_incomplete_answer_is_retried_without_changing_request(self):
        """Les tentatives transitoires gardent les mêmes entrées et ne créent qu'une réponse."""

        client = Mock()
        answer = {"niveau_french": None, "justification": "Pas de patient.", "reference_grille": ""}
        client.ask_json.side_effect = [OllamaError("Interruption", retryable=True), answer]

        with patch.object(annoter_ollama.time, "sleep") as sleep:
            result = annoter_ollama.ask_annotation_json(client, "Fixture", "Grille", {})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(result, answer)
        self.assertEqual(client.ask_json.call_count, 2)
        self.assertEqual(client.ask_json.call_args_list[0], client.ask_json.call_args_list[1])
        sleep.assert_called_once_with(1)

    def test_persistent_incomplete_answer_stops_after_three_attempts(self):
        """Un échec persistant ne devient ni boucle infinie ni annotation vide."""

        client = Mock()
        client.ask_json.side_effect = OllamaError("motif=length", retryable=True)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with patch.object(annoter_ollama.time, "sleep"), self.assertRaisesRegex(OllamaError, "3 tentatives"):
            annoter_ollama.ask_annotation_json(client, "Fixture", "Grille", {})

        self.assertEqual(client.ask_json.call_count, 3)

    def test_permanent_error_is_not_retried(self):
        """Une configuration refusée par Ollama exige une correction explicite."""

        client = Mock()
        client.ask_json.side_effect = OllamaError("Modèle absent")

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with patch.object(annoter_ollama.time, "sleep") as sleep, self.assertRaises(OllamaError):
            annoter_ollama.ask_annotation_json(client, "Fixture", "Grille", {})

        client.ask_json.assert_called_once()
        sleep.assert_not_called()

    def wait_for_failed_future(self, pending, **kwargs):
        """Libérer les autres appels seulement après détection de la première erreur."""

        completed = wait_futures(pending, **kwargs)
        self.failure_observed.set()

        return completed

    def parallel_answer_with_failure(self, prompt, **kwargs):
        """Simuler un échec immédiat et deux réponses déjà en vol, sans délai arbitraire."""

        self.failure_barrier.wait()

        if json.loads(prompt)["id"] == "0":
            raise OllamaError("Interruption définitive")

        if not self.failure_observed.wait(timeout=5):
            raise AssertionError("Échec parallèle non observé")

        return {"niveau_french": None, "justification": "Fixture.", "reference_grille": ""}

    def test_failure_drains_successful_calls_without_sending_more_jobs(self):
        """Les succès parallèles sont restitués avant l'arrêt ; les candidats suivants restent à reprendre."""

        self.failure_barrier = Barrier(3, timeout=5)
        self.failure_observed = Event()
        jobs = []

        for index in range(5):
            row = {"id": str(index)}

            # Rattacher l’enregistrement à son identité dans le corpus source.
            jobs.append((index, {"identite": AnnotationIdentity.from_record(
                "MediQAl", "train.json", row), "enregistrement": row}))

        client = Mock()
        client.ask_json.side_effect = self.parallel_answer_with_failure
        saved = []

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.object(annoter_ollama, "wait", side_effect=self.wait_for_failed_future):
            with self.assertRaisesRegex(OllamaError, "Interruption définitive"):
                for _, record in annoter_ollama.generate_annotations(jobs, client, "Grille", {}, workers=3):
                    saved.append(record)

        self.assertEqual({record["source_id"] for record in saved}, {"1", "2"})
        self.assertEqual(client.ask_json.call_count, 3)

    def test_cli_reports_recovery_without_traceback(self):
        """Le lanceur explique la reprise et retourne un code d'échec."""

        with patch.object(annoter_ollama, "main", side_effect=OllamaError("motif=length")):
            with patch.object(annoter_ollama.sys, "stderr") as stderr:
                self.assertEqual(annoter_ollama.run_cli(), 1)

        self.assertIn("reprendre le lot", " ".join(str(call) for call in stderr.write.call_args_list))

    def test_context_from_dotenv_and_cli_override(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as temporary, patch.dict(os.environ, {}, clear=True):
            root = Path(temporary)
            env = root / ".env"
            self.assertEqual(configured_context(env), 32768)

            # Enregistrer le texte dans le fichier de sortie.
            env.write_text("ANNOTATION_CONTEXT_LENGTH=16384\n", encoding="utf-8")

            with (
                patch.object(annoter_ollama, "PROJECT_ROOT", root),
                patch.object(annoter_ollama, "process_batch", return_value=0) as process,
            ):
                annoter_ollama.main([])
                self.assertEqual(process.call_args.args[0].context, 16384)
                annoter_ollama.main(["--context", "32768"])
                self.assertEqual(process.call_args.args[0].context, 32768)

            for invalid in ("0", "-1", "abc"):
                # Enregistrer le texte dans le fichier de sortie.
                env.write_text(f"ANNOTATION_CONTEXT_LENGTH={invalid}\n", encoding="utf-8")

                with self.assertRaises(ValueError):
                    configured_context(env)

    def test_known_legacy_grid_is_closed_without_rewriting_old_answers(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            responses = root / "reponses.jsonl"

            # Enregistrer le texte dans le fichier de sortie.
            responses.write_text("historical fixture", encoding="utf-8")
            journal = Mock(path=responses, provenance_path=root / "provenance.json", records=[{}])
            legacy = "Grille compacte historique"
            generation = {"settings": {"context_length": 32768, "model": "same"},
                          "system_sha256": "new-grid", "model_digest": "same-digest"}

            # Calculer une empreinte pour identifier ce contenu.
            previous = generation | {"settings": {"context_length": 65536, "model": "same"},
                                     "system_sha256": hashlib.sha256(legacy.encode()).hexdigest()}

            # Enregistrer le texte dans le fichier de sortie.
            journal.provenance_path.write_text(json.dumps({"generation": previous}), encoding="utf-8")
            workflow = Mock()
            workflow.import_ai.return_value = {"ajoutees": 1, "ignorees": 0}
            args = argparse.Namespace(batch=root / "lot.jsonl", responses=responses)
            changed_model = generation | {"model_digest": "changed"}
            self.assertFalse(annoter_ollama.migrate_legacy_batch(journal, changed_model, legacy, workflow,
                                                                 args, {"nombre": 2}, automatic=True, remaining=1))
            workflow.import_ai.assert_not_called()
            self.assertTrue(annoter_ollama.migrate_legacy_batch(journal, generation, legacy, workflow,
                                                                args, {"nombre": 2}, automatic=True, remaining=1))

            # Lire le contenu du fichier en mémoire.
            self.assertEqual(responses.read_text(encoding="utf-8"), "historical fixture")

            # Transformer le texte JSON en données utilisables par le programme.
            marker = json.loads((root / "termine.json").read_text(encoding="utf-8"))
            self.assertEqual(marker["reste_a_reselectionner"], 1)
            self.assertEqual(marker["motif"], "migration_representation_grille")

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.enterContext(patch.object(annoter_ollama, "ProcessFileLock"))

    def test_workers_from_dotenv_ignore_environment_and_allow_cli_override(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as temporary, patch.dict(os.environ, {}, clear=True):
            root = Path(temporary)
            env_path = root / ".env"
            self.assertEqual(configured_workers(env_path), 2)

            # Enregistrer le texte dans le fichier de sortie.
            env_path.write_text('ANNOTATION_WORKERS="4" # requetes\n', encoding="utf-8")
            self.assertEqual(configured_workers(env_path), 4)

            with patch.dict(os.environ, {"ANNOTATION_WORKERS": "3"}):
                self.assertEqual(configured_workers(env_path), 4)

            with (
                patch.object(annoter_ollama, "PROJECT_ROOT", root),
                patch.object(annoter_ollama, "process_batch", return_value=0) as process,
            ):
                annoter_ollama.main([])
                self.assertEqual(process.call_args.args[0].workers, 4)
                annoter_ollama.main(["--workers", "3"])
                self.assertEqual(process.call_args.args[0].workers, 3)

                # Enregistrer le texte dans le fichier de sortie.
                env_path.write_text("ANNOTATION_WORKERS=invalide\n", encoding="utf-8")
                annoter_ollama.main(["--sequential"])
                self.assertEqual(process.call_args.args[0].workers, 1)

            for value in ("0", "-1", "", "abc", "1.5"):
                # Enregistrer le texte dans le fichier de sortie.
                env_path.write_text(f"ANNOTATION_WORKERS={value}\n", encoding="utf-8")

                with self.assertRaisesRegex(ValueError, "ANNOTATION_WORKERS"):
                    configured_workers(env_path)

    def test_concise_prompt_contract_is_centralized(self):
        prompt = annoter_ollama.AnnotationPrompt.build("Grille structurée")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIn("une ou deux phrases", prompt)
        self.assertIn("60 mots", prompt)
        self.assertIn("Conserve tous les faits déterminants", prompt)
        self.assertTrue(prompt.startswith(annoter_ollama.AnnotationPrompt.legacy("Grille structurée")))

    def test_default_cli_continues_until_no_candidates_remain(self):
        with (
            patch.object(annoter_ollama, "process_batch", side_effect=[1000, 1000, 0]) as process,
            patch.object(annoter_ollama, "configured_workers", return_value=2),
        ):
            annoter_ollama.main([])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(process.call_count, 3)
        self.assertTrue(all(call.args[0].batch is None for call in process.call_args_list))
        self.assertTrue(all(call.args[0].workers == 2 for call in process.call_args_list))

    def test_loop_does_not_reuse_selected_paths_and_stops_on_error(self):
        args = argparse.Namespace(batch=None, responses=None, once=False)

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.object(annoter_ollama, "process_batch", side_effect=[1000, OllamaError("fixture")]) as process:
            with self.assertRaises(OllamaError):
                annoter_ollama.run_batches(args)

        self.assertEqual(process.call_count, 2)
        self.assertIsNot(process.call_args_list[0].args[0], process.call_args_list[1].args[0])
        self.assertIsNone(args.batch)

    def test_once_and_explicit_batch_never_start_a_second_batch(self):
        for args in (argparse.Namespace(batch=None, once=True),
                     argparse.Namespace(batch=Path("manual.jsonl"), once=False)):
            with patch.object(annoter_ollama, "process_batch", return_value=1000) as process:
                annoter_ollama.run_batches(args)

            process.assert_called_once()

    @staticmethod
    def prepare_fixture(path, **kwargs):
        # Créer le dossier de sortie s’il n’existe pas encore.
        path.parent.mkdir(parents=True)

        # Enregistrer le texte dans le fichier de sortie.
        path.write_text("{}", encoding="utf-8")

    def concurrent_answer(self, prompt, **kwargs):
        with self.concurrent_lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

        self.barrier.wait()

        with self.concurrent_lock:
            self.active -= 1

        # Transformer le texte JSON en données utilisables par le programme.
        return {"niveau_french": None, "justification": json.loads(prompt)["id"],
                "reference_grille": ""}

    def test_batch_size_from_dotenv_ignores_environment(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as temporary, patch.dict(os.environ, {}, clear=True):
            env_path = Path(temporary) / ".env"
            self.assertEqual(annoter_ollama.configured_batch_size(env_path), 100)

            # Enregistrer le texte dans le fichier de sortie.
            env_path.write_text('OTHER=value\nANNOTATION_BATCH_SIZE="250" # candidats\n', encoding="utf-8")
            self.assertEqual(annoter_ollama.configured_batch_size(env_path), 250)

            with patch.dict(os.environ, {"ANNOTATION_BATCH_SIZE": "300"}):
                self.assertEqual(annoter_ollama.configured_batch_size(env_path), 250)

            for invalid in ("", "0", "-1", "abc", "1.5"):
                # Enregistrer le texte dans le fichier de sortie.
                env_path.write_text(f"ANNOTATION_BATCH_SIZE={invalid}\n", encoding="utf-8")

                with self.assertRaisesRegex(ValueError, "ANNOTATION_BATCH_SIZE"):
                    annoter_ollama.configured_batch_size(env_path)

    def test_automatic_batches_resume_until_marked_complete(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            workflow = Mock()

            workflow.prepare_batch.side_effect = self.prepare_fixture
            first, responses = annoter_ollama.select_automatic_batch(workflow, root)
            self.assertEqual(responses.parent, first.parent)
            self.assertEqual(annoter_ollama.select_automatic_batch(workflow, root), (first, responses))
            workflow.prepare_batch.assert_called_once_with(first, limit=100, seed=None)

            # Enregistrer le texte dans le fichier de sortie.
            (first.parent / "termine.json").write_text("{}", encoding="utf-8")
            second, _ = annoter_ollama.select_automatic_batch(workflow, root)
            self.assertNotEqual(first, second)
            self.assertTrue(first.exists())
            self.assertTrue(second.exists())

    def test_two_calls_overlap_and_keep_their_identity(self):
        self.barrier = Barrier(2, timeout=5)
        self.concurrent_lock = Lock()
        self.active, self.peak = 0, 0
        jobs = []

        for index in range(4):
            row = {"id": str(index)}

            # Rattacher l’enregistrement à son identité dans le corpus source.
            jobs.append((index, {"identite": AnnotationIdentity.from_record(
                "MediQAl", "train.json", row), "enregistrement": row}))

        client = Mock()
        client.ask_json.side_effect = self.concurrent_answer
        results = list(annoter_ollama.generate_annotations(
            jobs, client, "Grille", {}, workers=2))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(self.peak, 2)
        self.assertEqual(len(results), 4)
        self.assertEqual({item["source_id"] for _, item in results}, {"0", "1", "2", "3"})
        self.assertTrue(all(item["source_id"] == item["justification"] for _, item in results))

    def test_interrupted_call_preserves_first_response_and_resume_skips_it(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            grid, batch, responses = root / "grid.pdf", root / "batch.json", root / "responses.jsonl"

            # Enregistrer les octets dans le fichier de sortie.
            grid.write_bytes(b"PDF fixture")
            jobs = []

            for number in range(2):
                row = {"id": str(number), "question": "Question théorique"}

                # Rattacher l’enregistrement à son identité dans le corpus source.
                jobs.append({"identite": AnnotationIdentity.from_record(
                    "MediQAl", "train.json", row), "enregistrement": row})

            # Enregistrer le texte dans le fichier de sortie.
            batch.write_text(json.dumps({"instruction": "Analyser", "grille": {
                "chemin": str(grid)}, "nombre": 2, "enregistrements": jobs}), encoding="utf-8")
            repository = Mock(path=root / "annotations.jsonl")
            repository.state.return_value = "absente"
            workflow = Mock(audit_path=root / "audit.json", grid_path=grid)
            workflow.import_ai.return_value = {"ajoutees": 2, "ignorees": 0}
            page = Mock()

            # Le faux positif initial rejetait cette grille en comptant ses
            # octets UTF-8 comme autant de tokens, avant tout appel au modèle.
            page.extract_text.return_value = "Grille de test : Tri 1    Tri 2    Tri 5\n" + "é " * 12000
            client = Mock()
            client.model_digest.return_value = "fixture-digest"
            answer = {"niveau_french": None, "justification": "Question sans patient.",
                      "reference_grille": ""}
            client.ask_json.side_effect = [answer, OllamaError("Interruption")]

            with (
                patch.object(annoter_ollama, "ANNOTATION_ROOT", root),
                patch.object(annoter_ollama.AnnotationSources, "create", return_value={}),
                patch.object(annoter_ollama, "AnnotationRepository", return_value=repository),
                patch.object(annoter_ollama, "AnnotationWorkflow", return_value=workflow),
                patch.object(annoter_ollama, "PdfReader", return_value=Mock(pages=[page])),
                patch.object(annoter_ollama, "OllamaClient", return_value=client),
            ):
                args = ["--batch", str(batch), "--responses", str(responses), "--workers", "1"]

                with self.assertRaises(OllamaError):
                    annoter_ollama.main(args)

                self.assertIn("une ou deux phrases", client.ask_json.call_args.kwargs["system"])
                self.assertGreater(len(client.ask_json.call_args.kwargs["system"].encode("utf-8")), 32768)

                # Lire le contenu du fichier en mémoire.
                saved = responses.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(saved), 1)

                # Transformer le texte JSON en données utilisables par le programme.
                self.assertEqual(json.loads(saved[0])["statut"], "ia")
                self.assertIsNone(json.loads(saved[0])["niveau_french"])
                client.ask_json.reset_mock(side_effect=True)
                client.ask_json.return_value = answer
                annoter_ollama.main(args)
                client.ask_json.assert_called_once()

                # Lire le contenu du fichier en mémoire.
                saved = responses.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(saved), 2)

                # Transformer le texte JSON en données utilisables par le programme.
                self.assertEqual(len({json.loads(line)["source_id"] for line in saved}), 2)
                workflow.import_ai.assert_called_with(batch, responses)
                client.ask_json.reset_mock()

                with (
                    patch.object(annoter_ollama, "select_automatic_batch", return_value=(batch, responses)) as select,
                    patch.object(annoter_ollama, "configured_workers", return_value=2),
                    patch.object(annoter_ollama, "generate_annotations",
                                 wraps=annoter_ollama.generate_annotations) as generate,
                ):
                    annoter_ollama.main(["--once"])
                    self.assertEqual(generate.call_args.kwargs["workers"], 2)
                    self.assertTrue((batch.parent / "termine.json").exists())
                    annoter_ollama.main(["--sequential", "--once"])
                    self.assertEqual(generate.call_args.kwargs["workers"], 1)
                    client.ask_json.assert_not_called()

                    with patch.object(annoter_ollama, "configured_batch_size", side_effect=ValueError("invalide")):
                        annoter_ollama.main(["--limit", "200", "--once"])

                    self.assertEqual(select.call_args.kwargs["limit"], 200)
