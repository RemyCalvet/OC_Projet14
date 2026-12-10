"""Doublure réutilisable pour les évaluations, sans poids externes."""

import torch

from .batch import Batch


class TokenizerFactice:
    eos_token_id = 2
    pad_token_id = 0
    chat_template = "template de test"

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages

        return self("prompt")

    def __call__(self, texte, **kwargs):
        return Batch(
            input_ids=torch.tensor([[10, 11, 12]]), attention_mask=torch.ones((1, 3))
        )

    def convert_tokens_to_ids(self, token):
        return 3

    def decode(self, ids, **kwargs):
        return {
            10: "Prompt de test avec marqueurs spéciaux",
            101: "Réponse Base complète",
            102: "Réponse SFT complète",
            103: "Réponse DPO complète",
        }[int(ids[0])]
