"""Validation de l'entrée HTTP avant toute allocation de ressources du modèle."""

from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Literal

from ...common.generation.model_version import ModelVersion


class AskRequest(BaseModel):
    """Choisir la politique et le budget ; le système de triage reste fixé côté serveur."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(
        default="Un patient arrive aux urgences et ne respire plus. Quel est le degré d'urgence ?",
        min_length=1,
        max_length=10_000,
        description="Question ou description du patient.",
    )
    version: ModelVersion = Field(
        default=ModelVersion.SFT_DPO,
        description=(
            "Modèle à utiliser : baseline = Qwen3-1.7B-Base sans fine-tuning ; "
            "sft = Qwen3-1.7B après entraînement supervisé ; "
            "sft_dpo = Qwen3-1.7B après SFT puis DPO (valeur par défaut). "
            "Les versions entraînées utilisent leur export current."
        ),
    )
    max_new_tokens: int = Field(
        default=512,
        ge=1,
        le=1024,
        strict=True,
        description="Budget maximal de la réponse, EOS compris.",
    )
    task: Literal["triage", "medical_question"] = "triage"

    @field_validator("question")
    @classmethod
    def validate_dialogue_content(cls, question: str) -> str:
        """Refuser les balises de dialogue injectées dans le contenu utilisateur."""

        if "<|" in question:
            raise ValueError(
                "Les balises spéciales de dialogue ne sont pas autorisées dans la question."
            )

        return question
