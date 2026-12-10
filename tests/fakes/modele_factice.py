"""Doublure réutilisable pour les évaluations, sans poids externes."""

from contextlib import contextmanager

import torch


class ModeleFactice(torch.nn.Module):
    def __init__(self, reference=True):
        super().__init__()
        self.policy = torch.nn.Parameter(torch.tensor(1.0))
        self.reference = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
        self.peft_config = {"default": {}, **({"ref": {}} if reference else {})}
        self.active_adapter = "default"
        self.disabled = False
        self.echouer = False

    @property
    def device(self):
        return torch.device("cpu")

    def set_adapter(self, nom):
        self.active_adapter = nom
        self.policy.requires_grad_(nom == "default")
        self.reference.requires_grad_(nom == "ref")

    @contextmanager
    def disable_adapter(self):
        precedent = self.disabled
        self.disabled = True

        try:
            yield
        finally:
            self.disabled = precedent

    def generate(self, input_ids, **kwargs):
        if self.echouer:
            raise RuntimeError("échec de génération simulé")

        reponse = 101 if self.disabled else 102 if self.active_adapter == "ref" else 103
        suite = (
            [reponse]
            if kwargs["max_new_tokens"] == 1
            else [reponse, kwargs["eos_token_id"]]
        )

        return torch.cat([input_ids, torch.tensor([suite])], dim=1)
