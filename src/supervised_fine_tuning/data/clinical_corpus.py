"""Tokenizer, template ChatML et lecture JSONL du pipeline médical."""

from copy import deepcopy

from ...common.files.json_file import JsonFile
from ...feature_engineering.base.formatting.qwen_tokenizer_provider import QwenTokenizerProvider

CORPUS = "project-medical-triage"
MODEL = "Qwen/Qwen3-1.7B-Base"
CHAT_TEMPLATE = (
    r"{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' }}"
    r"{% if message['role'] == 'assistant' %}{% generation %}"
    r"{{ message['content'] + '<|im_end|>' }}{% endgeneration %}{{ '\n' }}"
    r"{% else %}{{ message['content'] + '<|im_end|>\n' }}{% endif %}{% endfor %}"
    r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


class ClinicalData:
    """Partager le tokenizer et la lecture des données sans charger de modèle."""

    @staticmethod
    def read_jsonl(path):
        """Lire un objet par ligne et joindre le chemin et le numéro aux erreurs."""

        yield from JsonFile.read_lines(path)

    @staticmethod
    def create_tokenizer():
        """Même tokenizer Qwen local, avec masque assistant pour le SFT."""

        # Charger l’outil qui transforme le texte en tokens, les unités lues par le modèle.
        tokenizer = deepcopy(QwenTokenizerProvider.load_tokenizer())
        tokenizer.chat_template = CHAT_TEMPLATE
        tokenizer.padding_side = "right"

        return tokenizer
