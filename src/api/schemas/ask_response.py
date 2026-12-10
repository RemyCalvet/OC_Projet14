"""Réponse JSON et provenance de la politique effectivement utilisée."""

from pydantic import BaseModel, Field

from ...common.generation.model_version import ModelVersion


class AskResponse(BaseModel):
    """Renvoyer seulement la complétion et identifier une éventuelle limite de génération."""

    version: ModelVersion
    answer: str
    model_id: str
    revision: str
    run_id: str | None = None
    trial_mode: bool = False
    inference_input_sha256: str | None = None
    system_prompt_sha256: str | None = None
    input_tokens: int = Field(ge=0)
    generated_tokens: int = Field(ge=0)
    limit_reached: bool
    request_id: str | None = None
    duration_seconds: float | None = Field(
        default=None, ge=0,
        description="Temps du service en secondes, incluant attente, chargement éventuel et inférence ; hors écriture finale d'audit et transport HTTP.",
    )
    task: str = "triage"
