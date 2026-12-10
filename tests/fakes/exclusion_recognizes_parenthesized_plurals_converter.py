"""Configuration spécialisée pour vérifier l’extension des règles de conversion."""

from src.feature_engineering.implementations.frenchmedmcqa.french_med_mcqa_feature_engineering import (
    FrenchMedMCQAConverter,
)


class ExclusionRecognizesParenthesizedPluralsConverter(FrenchMedMCQAConverter):
    EXCLUDED_TERMS = ("exactes",)
