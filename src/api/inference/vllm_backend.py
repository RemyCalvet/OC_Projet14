"""Client du serveur vLLM local, avec le même template et les mêmes budgets."""

import json
from threading import Lock
from urllib.error import URLError
from urllib.request import Request, urlopen

from ...common.generation.generation_result import GenerationResult
from ...common.generation.chat_messages import ChatMessages
from ...common.generation.input_too_long_error import InputTooLongError
from ...feature_engineering.base.formatting.prompt_selector import PromptSelector
from ...supervised_fine_tuning.data.clinical_corpus import CHAT_TEMPLATE
from ..errors.model_unavailable_error import ModelUnavailableError
from .base.inference_backend import InferenceBackend
from .inference_result import InferenceResult
from .model_catalog import ModelCatalog


class VllmBackend(InferenceBackend):
    """Une politique fusionnée par serveur ; aucune substitution silencieuse."""

    def __init__(self, settings, *, catalog=None, tokenizer=None):
        self.settings = settings
        self.catalog = catalog or ModelCatalog(settings)
        self._tokenizer = tokenizer
        self._lock = Lock()

    def generate(self, question, version, max_new_tokens, *, task="triage"):
        if version.value != self.settings.vllm_policy:
            raise ModelUnavailableError("Cette instance vLLM sert uniquement " + self.settings.vllm_policy)
        artifact = self.catalog.resolve(version)
        self.catalog.verify_artifact(artifact)
        with self._lock:
            if self._tokenizer is None:
                from transformers import PreTrainedTokenizerFast
                self._tokenizer = PreTrainedTokenizerFast(
                    tokenizer_file=str(self.settings.root / "data/tokenizer/qwen3-base.json"),
                    eos_token="<|im_end|>", pad_token="<|endoftext|>")
            tokenizer = self._tokenizer
            tokenizer.chat_template = CHAT_TEMPLATE
            prompt = PromptSelector.for_task(task).strip()
            messages = ChatMessages.build(question, system_prompt=prompt)
            tokens = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False)
            eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if len(tokens) > self.settings.max_input_tokens or len(
                tokens) + max_new_tokens > self.settings.vllm_max_model_len:
            raise InputTooLongError("Le prompt et la réponse dépassent le budget configuré.")
        body = {"model": version.value, "prompt": tokens, "max_tokens": max_new_tokens,
                "temperature": 0, "repetition_penalty": 1.1, "stop_token_ids": [eos]}
        request = Request(self.settings.vllm_url.rstrip("/") + "/completions",
                          data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
            if result["model"] != version.value:
                raise ValueError("Politique vLLM inattendue.")
            choice = result["choices"][0]
            usage = result["usage"]
            generation = GenerationResult(choice["text"], usage["prompt_tokens"], usage["completion_tokens"],
                                          choice["finish_reason"] == "length",
                                          {"engine": "vllm", "messages": messages, "request": body})
        except (URLError, OSError, ValueError, KeyError, IndexError) as error:
            raise ModelUnavailableError("Le serveur vLLM est indisponible ou sa réponse invalide.") from error
        return InferenceResult(artifact, generation, effective_system_prompt=prompt)
