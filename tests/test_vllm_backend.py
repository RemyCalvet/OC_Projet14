"""Contrôler le transport vLLM sans poids et sans serveur externe."""

import json
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from src.api.configuration.api_settings import ApiSettings
from src.api.errors.model_unavailable_error import ModelUnavailableError
from src.api.inference.vllm_backend import VllmBackend
from src.common.generation.input_too_long_error import InputTooLongError
from src.common.generation.model_version import ModelVersion


class VllmBackendTests(unittest.TestCase):
    def setUp(self):
        self.settings = ApiSettings(root=Path.cwd(), backend="vllm", max_input_tokens=10)
        self.tokenizer = Mock()
        self.tokenizer.apply_chat_template.return_value = [1, 2, 3]
        self.tokenizer.convert_tokens_to_ids.return_value = 151645
        self.catalog = Mock()
        self.backend = VllmBackend(self.settings, catalog=self.catalog, tokenizer=self.tokenizer)

    def test_exact_tokens_stop_and_audit_capture(self):
        response = {"model": "sft_dpo", "choices": [{"text": "Réponse", "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 8}}
        with patch("src.api.inference.vllm_backend.urlopen", return_value=BytesIO(json.dumps(response).encode())) as send:
            result = self.backend.generate("Question", ModelVersion.SFT_DPO, 8)
        body = json.loads(send.call_args.args[0].data)
        self.assertEqual(body["prompt"], [1, 2, 3])
        self.assertEqual(body["stop_token_ids"], [151645])
        self.assertEqual(body["temperature"], 0)
        self.assertTrue(result.generation.limit_reached)
        self.assertEqual(result.generation.inference_input["request"], body)

    def test_other_policy_rejected_before_transport(self):
        with self.assertRaises(ModelUnavailableError):
            self.backend.generate("Question", ModelVersion.SFT, 8)
        self.catalog.resolve.assert_not_called()

    def test_budget_not_truncated(self):
        self.tokenizer.apply_chat_template.return_value = list(range(11))
        with patch("src.api.inference.vllm_backend.urlopen") as send:
            with self.assertRaises(InputTooLongError):
                self.backend.generate("Question", ModelVersion.SFT_DPO, 8)
        send.assert_not_called()

    def test_wrong_remote_model_rejected(self):
        with patch("src.api.inference.vllm_backend.urlopen", return_value=BytesIO(b'{"model":"sft"}')):
            with self.assertRaises(ModelUnavailableError):
                self.backend.generate("Question", ModelVersion.SFT_DPO, 8)

    def test_real_local_tokenizer_produces_serializable_token_ids(self):
        if not (self.settings.root / "data/tokenizer/qwen3-base.json").is_file():
            self.skipTest("Tokenizer local absent")
        backend = VllmBackend(self.settings, catalog=self.catalog)
        object.__setattr__(self.settings, "max_input_tokens", 2048)
        response = {"model": "sft_dpo", "choices": [{"text": "Réponse", "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 1}}
        with patch("src.api.inference.vllm_backend.urlopen", return_value=BytesIO(json.dumps(response).encode())) as send:
            backend.generate("Question", ModelVersion.SFT_DPO, 8)
        tokens = json.loads(send.call_args.args[0].data)["prompt"]
        self.assertIsInstance(tokens, list)
        self.assertTrue(all(isinstance(token, int) for token in tokens))
