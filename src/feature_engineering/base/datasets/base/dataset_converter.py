"""Contrat de conversion des datasets vers les exemples SFT."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ...formatting.prompt_selector import MEDICAL_QUESTION_SYSTEM


class DatasetConverter(ABC):
    """Convertir un enregistrement source en conversation, sans écriture de fichier."""

    def __init__(
        self,
        *,
        system_prompt: str = MEDICAL_QUESTION_SYSTEM,
    ):
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt doit être une chaîne non vide.")

        self.system_prompt = system_prompt.strip()

    def convert_example(self, item: dict[str, Any]) -> dict | None:
        """Exposer la conversion unitaire aux audits ; None représente une exclusion."""

        if isinstance(item, dict) and any(item.get(field) is not None for field in
                ("level", "niveau_french", "niveau_urgence", "annotation_french")):
            raise ValueError("Les annotations de triage passent par le référentiel séparé et ProjectCorpus, pas par la conversion QCM.")

        return self._convert_example_to_prompt_completion(item)

    @abstractmethod
    def _convert_example_to_prompt_completion(
        self, item: dict[str, Any]
    ) -> dict | None:
        """Appliquer les règles spécifiques du corpus."""

        raise NotImplementedError

    @staticmethod
    def _validate_and_strip_text(value: Any, field: str) -> str:
        """Refuser une valeur vide avant de construire la conversation."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} doit être une chaîne non vide.")

        return value.strip()
