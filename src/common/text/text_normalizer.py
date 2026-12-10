"""Clé textuelle commune aux contrôles de séparation SFT et DPO."""

import unicodedata


class TextNormalizer:
    """Neutraliser casse et espacements en préservant accents et ponctuation."""

    @staticmethod
    def normalize(text):
        """Composer l'Unicode avant de produire une clé de comparaison stable."""

        return " ".join(unicodedata.normalize("NFC", text).casefold().split())
