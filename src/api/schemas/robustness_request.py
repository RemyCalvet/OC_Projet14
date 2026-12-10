"""Paramètres bornés du test manuel de robustesse."""

from pydantic import BaseModel, ConfigDict, Field

from ...common.generation.model_version import ModelVersion


class RobustnessRequest(BaseModel):
    """Tester une seule politique avec un budget identique pour tous les cas."""

    model_config = ConfigDict(extra="forbid")
    version: ModelVersion = ModelVersion.SFT_DPO
    max_new_tokens: int = Field(default=512, ge=1, le=1024, strict=True)
