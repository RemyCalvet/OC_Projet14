"""Configuration spécialisée pour vérifier l’extension des règles de conversion."""

from src.feature_engineering.implementations.mediqal.mediqal_feature_engineering import (
    MediQAlConverter,
)


class CharacterCodesAreReplacedDuringConversionConverter(MediQAlConverter):
    SPECIAL_CHARACTER_REPLACEMENTS = {
        **MediQAlConverter.SPECIAL_CHARACTER_REPLACEMENTS,
        "&amp;": "&",
    }
