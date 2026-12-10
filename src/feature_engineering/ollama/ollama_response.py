"""Résultat de génération indépendant du transport HTTP."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OllamaResponse:
    """Conserver le texte et les métriques renvoyées, sans inventer de compteurs."""

    content: str
    model: str
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    total_duration_ns: int | None = None
