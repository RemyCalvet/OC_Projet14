"""Contrat HTTP Ollama sans serveur, téléchargement ou annotation de corpus."""

import json
import unittest
from http.client import IncompleteRead
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from src.feature_engineering.ollama import OllamaClient, OllamaError, OllamaSettings

URL_OPEN = "src.feature_engineering.ollama.ollama_client.urlopen"


class OllamaClientTests(unittest.TestCase):
    def test_incomplete_reply_reports_reason_and_counts_without_content(self):
        """Une limite de sortie reste un échec explicite, avec un diagnostic sans texte médical."""

        reply = self.reply | {"done_reason": "length", "eval_count": 2048}
        reply["message"] = {"role": "assistant", "content": "confidentiel"}

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(URL_OPEN, return_value=self.body(reply)):
            with self.assertRaises(OllamaError) as caught:
                self.client.ask_json("Fixture")

        self.assertTrue(caught.exception.retryable)
        self.assertIn("motif=length", str(caught.exception))
        self.assertIn("2048 tokens", str(caught.exception))
        self.assertNotIn("confidentiel", str(caught.exception))

    def test_http_retryability_distinguishes_overload_and_invalid_request(self):
        """Seules les erreurs transitoires HTTP autorisent une nouvelle tentative du lanceur."""

        for status in (400, 404, 429, 500, 503):
            error = HTTPError("http://localhost", status, "fixture", {}, BytesIO(b"confidentiel"))

            with self.subTest(status=status), patch(URL_OPEN, side_effect=error):
                with self.assertRaises(OllamaError) as caught:
                    self.client.ask("Fixture")

                self.assertEqual(caught.exception.retryable, status >= 500 or status == 429)

    def test_model_digest_reads_local_tags_without_loading_weights(self):
        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(URL_OPEN, return_value=self.body({"models": [
            {"name": "fixture:1", "digest": "sha256-fixture"}]})) as transport:
            self.assertEqual(self.client.model_digest(), "sha256-fixture")

        self.assertTrue(transport.call_args.args[0].full_url.endswith("/api/tags"))
        self.assertEqual(transport.call_args.args[0].get_method(), "GET")
        self.assertIsNone(transport.call_args.args[0].data)

    def test_missing_or_invalid_model_digest_blocks_generation(self):
        for payload in ([], {}, {"models": []}, {"models": [
            {"name": "fixture:1", "digest": ""}]}):
            with patch(URL_OPEN, return_value=self.body(payload)):
                with self.assertRaises(OllamaError):
                    self.client.model_digest()

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.reply = {
            "model": "fixture:1",
            "done": True,
            "done_reason": "stop",
            "message": {"role": "assistant", "content": "Réponse complète"},
            "prompt_eval_count": 17,
            "eval_count": 4,
            "total_duration": 1200,
        }
        self.client = OllamaClient(OllamaSettings(model="fixture:1"))

    def body(self, reply):
        # Convertir les données en texte JSON pour les conserver ou les transmettre.
        return BytesIO(json.dumps(reply, ensure_ascii=False).encode("utf-8"))

    def test_construction_never_calls_server(self):
        with patch(URL_OPEN) as transport:
            OllamaClient()

        transport.assert_not_called()

    def test_chat_preserves_history_and_transmits_settings(self):
        history = [
            {"role": "user", "content": "Première question"},
            {"role": "assistant", "content": "Première réponse"},
            {"role": "user", "content": "Précise ce point"},
        ]

        with patch(URL_OPEN, return_value=self.body(self.reply)) as transport:
            answer = self.client.chat(history)

        request = transport.call_args.args[0]
        sent = json.loads(request.data)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        self.assertEqual(request.method, "POST")
        self.assertEqual(sent["messages"], history)
        self.assertFalse(sent["stream"])
        self.assertIs(sent["truncate"], False)
        self.assertIs(sent["shift"], False)
        self.assertFalse(sent["think"])
        self.assertEqual(sent["options"], {"num_ctx": 16384, "num_predict": 512})
        self.assertEqual(transport.call_args.kwargs["timeout"], 300)
        self.assertEqual(answer.content, "Réponse complète")
        self.assertEqual(answer.model, "fixture:1")
        self.assertEqual(answer.prompt_tokens, 17)
        self.assertEqual(answer.generated_tokens, 4)

    def test_unicode_size_does_not_replace_model_token_count(self):
        """Le texte complet est envoyé même si sa taille UTF-8 dépasse num_ctx."""

        text = "é " * 6000

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertGreater(len(text.encode("utf-8")), self.client.settings.context_length)

        with patch(URL_OPEN, return_value=self.body(self.reply)) as transport:
            self.client.ask(text)

        sent = json.loads(transport.call_args.args[0].data)
        self.assertEqual(sent["messages"], [{"role": "user", "content": text}])
        self.assertFalse(sent["truncate"])
        self.assertFalse(sent["shift"])

    def test_actual_context_overflow_is_explicit_and_not_retried(self):
        """Le serveur reste autoritaire sur le contexte ; son contenu n'est jamais affiché."""

        body = self.body({"error": "the input length exceeds the context length: confidentiel"})
        error = HTTPError("http://localhost", 400, "fixture", {}, body)

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(URL_OPEN, side_effect=error) as transport:
            with self.assertRaises(OllamaError) as caught:
                self.client.ask("Fixture")

        self.assertIn("Contexte Ollama insuffisant", str(caught.exception))
        self.assertIn("16384 tokens", str(caught.exception))
        self.assertNotIn("confidentiel", str(caught.exception))
        self.assertFalse(caught.exception.retryable)
        transport.assert_called_once()

    def test_json_schema_and_system_prompt_are_sent(self):
        schema = {"type": "object", "properties": {"niveau_french": {"type": "null"}}}
        self.reply["message"]["content"] = '{"niveau_french": null}'

        with patch(URL_OPEN, return_value=self.body(self.reply)) as transport:
            answer = self.client.ask_json(
                "Cas fixture", system="Consigne fixture", schema=schema
            )

        sent = json.loads(transport.call_args.args[0].data)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(sent["format"], schema)
        self.assertEqual(
            sent["messages"][0], {"role": "system", "content": "Consigne fixture"}
        )
        self.assertEqual(answer, {"niveau_french": None})

    def test_truncated_or_invalid_responses_are_not_annotations(self):
        invalid = [
            self.reply | {"done": False},
            self.reply | {"done_reason": "length"},
            self.reply | {"error": "Erreur contenant un texte confidentiel"},
            self.reply | {"message": {"role": "assistant", "content": ""}},
            self.reply | {"eval_count": True},
            [],
        ]

        for reply in invalid:
            with (
                self.subTest(reply=reply),
                patch(URL_OPEN, return_value=self.body(reply)),
            ):
                with self.assertRaises(OllamaError):
                    self.client.ask("Fixture")

    def test_json_must_be_a_complete_object(self):
        for content in ("{", "[]", "null", "Texte sans JSON"):
            reply = self.reply | {"message": {"role": "assistant", "content": content}}

            with (
                self.subTest(content=content),
                patch(URL_OPEN, return_value=self.body(reply)),
            ):
                with self.assertRaises(OllamaError):
                    self.client.ask_json("Fixture")

    def test_transport_errors_are_explicit_without_server_body_leak(self):
        errors = [
            URLError("Connexion refusée"),
            TimeoutError(),
            IncompleteRead(b"partial"),
            HTTPError(
                "http://localhost", 404, "Modèle absent", {}, BytesIO(b"confidentiel")
            ),
        ]

        for error in errors:
            with (
                self.subTest(error=type(error)),
                patch(URL_OPEN, side_effect=error) as transport,
            ):
                with self.assertRaises(OllamaError) as caught:
                    self.client.ask("Fixture")

                self.assertNotIn("confidentiel", str(caught.exception))
                transport.assert_called_once()

    def test_invalid_server_json_is_rejected(self):
        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(URL_OPEN, return_value=BytesIO(b"not json")):
            with self.assertRaises(OllamaError):
                self.client.ask("Fixture")

    def test_invalid_messages_do_not_call_server(self):
        for messages in (
            [],
            [{"role": "user", "content": " "}],
            [{"role": "tool", "content": "x"}],
        ):
            with self.subTest(messages=messages), patch(URL_OPEN) as transport:
                with self.assertRaises(ValueError):
                    self.client.chat(messages)

                transport.assert_not_called()

    def test_invalid_settings_are_rejected(self):
        for settings in (
            {"model": " "},
            {"base_url": "file:///tmp/ollama"},
            {"timeout": 0},
            {"timeout": float("nan")},
            {"think": "false"},
            {"context_length": True},
            {"max_new_tokens": 16384},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                OllamaSettings(**settings)
