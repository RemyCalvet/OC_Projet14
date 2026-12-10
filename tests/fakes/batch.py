"""Doublure réutilisable pour les évaluations, sans poids externes."""


class Batch(dict):
    def to(self, device):
        return self
