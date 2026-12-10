"""Configuration spécialisée pour vérifier l’extension des règles de conversion."""

from src.feature_engineering.implementations.frenchmedmcqa.french_med_mcqa_feature_engineering import (
    FrenchMedMCQAConverter,
)


class ExclusionTermsWithPunctuationConverter(FrenchMedMCQAConverter):
    EXCLUDED_TERMS = ("réponse(s) exacte(s)", "est faux")
