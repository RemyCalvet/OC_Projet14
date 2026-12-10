"""Limites de tokens communes à l'analyse, à la transformation et au SFT."""

import shlex
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TokenSettings:
    """Lire uniquement .env à chaque chargement, avec des valeurs par défaut."""

    max_tokens: int = 2048
    analysis_limits: tuple[int, ...] = (2048, 4096, 8192)

    @classmethod
    def load(cls, root):
        """Valider les entiers positifs sans modifier les variables du processus."""

        values = {"SFT_MAX_TOKENS": "2048", "TOKEN_ANALYSIS_LIMITS": "2048,4096,8192"}
        path = Path(root) / ".env"

        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                key, separator, raw = line.strip().removeprefix("export ").partition("=")

                if separator and key.strip() in values:
                    tokens = shlex.split(raw, comments=True)

                    if len(tokens) != 1:
                        raise ValueError(f"{key.strip()} : valeur .env invalide.")

                    values[key.strip()] = tokens[0]

        try:
            maximum = int(values["SFT_MAX_TOKENS"])
            limits = tuple(int(value.strip()) for value in values["TOKEN_ANALYSIS_LIMITS"].split(","))
        except ValueError:
            raise ValueError("SFT_MAX_TOKENS et TOKEN_ANALYSIS_LIMITS doivent contenir des entiers positifs.") from None

        if maximum < 1 or not limits or any(value < 1 for value in limits):
            raise ValueError("SFT_MAX_TOKENS et TOKEN_ANALYSIS_LIMITS doivent être strictement positifs.")

        return cls(maximum, tuple(dict.fromkeys(limits)))
