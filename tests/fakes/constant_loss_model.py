"""Modèle minimal pour tester les plateaux de loss avec le vrai Trainer."""

import torch


class ConstantLossModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, input_ids=None, labels=None):
        return {
            "loss": self.weight.square() + 1,
            "logits": input_ids.float().unsqueeze(-1) * self.weight,
        }
