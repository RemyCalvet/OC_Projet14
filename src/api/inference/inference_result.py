"""Résultat métier réunissant complétion et provenance du modèle."""

from dataclasses import dataclass

from ...common.generation.generation_result import GenerationResult
from .model_artifact import ModelArtifact


@dataclass(frozen=True)
class InferenceResult:
    """Conserver la description de la version réellement chargée avec sa réponse."""

    artifact: ModelArtifact
    generation: GenerationResult
    effective_system_prompt: str | None = None
