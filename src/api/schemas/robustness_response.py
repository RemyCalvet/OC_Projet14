"""Bilan du test manuel, distinct d'une évaluation clinique finale."""

from pydantic import BaseModel

from ...common.generation.model_version import ModelVersion
from .robustness_case_result import RobustnessCaseResult


class RobustnessResponse(BaseModel):
    """Rapporter tous les échecs fonctionnels, sans masquer un cas incorrect."""

    suite_version: int
    suite_sha256: str
    version: ModelVersion
    passed: bool
    total: int
    succeeded: int
    failed: int
    duration_seconds: float
    cases: list[RobustnessCaseResult]
    limitations: str = "Contrôles automatiques limités : absence de triage détectée par marqueurs ; exactitude médicale et justification à revoir humainement. Cas cliniques issus du corpus historique, sans garantie d'indépendance de l'entraînement."
