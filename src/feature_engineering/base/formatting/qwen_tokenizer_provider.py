"""Format final SFT : prompt ChatML, réponse textuelle et métadonnées."""

import hashlib
import json
from functools import lru_cache

from ..datasets.base.dataset_loader import PROJECT_ROOT

# ChatML explicite pour le checkpoint Base, sans bloc de raisonnement ajouté.
CHATML_TEMPLATE = (
    r"{% for message in messages %}"
    r"{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    r"{% endfor %}"
    r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


class QwenTokenizerProvider:
    """Fournir le tokenizer local vérifié, chargé une seule fois."""

    @staticmethod
    @lru_cache(maxsize=1)
    def load_tokenizer():
        """Charger une seule fois le tokenizer Qwen3-Base local, sans poids ni réseau."""

        from transformers import PreTrainedTokenizerFast

        directory = PROJECT_ROOT / "data/tokenizer"
        path = directory / "qwen3-base.json"

        # Transformer le texte JSON en données utilisables par le programme.
        metadata = json.loads(
            (directory / "qwen3-base.metadata.json").read_text(encoding="utf-8")
        )

        if (
            metadata["repo_id"] != "Qwen/Qwen3-1.7B-Base"
            or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]
        ):
            raise ValueError("Le tokenizer local ne correspond pas à Qwen3-1.7B-Base.")

        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(path),
            eos_token="<|im_end|>",
            pad_token="<|endoftext|>",
        )
        tokenizer.chat_template = CHATML_TEMPLATE

        return tokenizer
