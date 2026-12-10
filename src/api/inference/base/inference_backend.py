"""Abstraction injectée dans le service ; aucun détail PyTorch dans les routes."""

from abc import ABC, abstractmethod

from ....common.generation.model_version import ModelVersion
from ..inference_result import InferenceResult


class InferenceBackend(ABC):
    """Permettre une inférence réelle ou une doublure dans les tests HTTP."""

    @abstractmethod
    def generate(
        self, question: str, version: ModelVersion, max_new_tokens: int, *, task: str = "triage"
    ) -> InferenceResult:
        """Produire une réponse avec la politique demandée, ou lever une erreur métier."""

        raise NotImplementedError

    def close(self) -> None:
        """Libérer les ressources éventuellement possédées par l'implémentation."""
