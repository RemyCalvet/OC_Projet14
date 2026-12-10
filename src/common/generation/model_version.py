"""Politiques de génération partagées entre l'API et l'évaluation finale."""

from enum import StrEnum


class ModelVersion(StrEnum):
    """SFT+DPO désigne la politique finale, et non l'adaptateur de référence figé."""

    BASELINE = "baseline"
    SFT = "sft"
    SFT_DPO = "sft_dpo"
