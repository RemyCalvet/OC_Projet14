"""Résultat indépendant du transport HTTP et des tableaux des notebooks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationResult:
    """Séparer la réponse générée du prompt et compter les tokens réellement utilisés."""

    answer: str
    input_tokens: int
    generated_tokens: int
    limit_reached: bool
    inference_input: dict | None = None
