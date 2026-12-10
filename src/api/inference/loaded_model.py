"""Ressources détenues par le moteur d'inférence, séparées des métadonnées."""

from dataclasses import dataclass
from typing import Any


@dataclass
class LoadedModel:
    """Garder un seul modèle Base et son tokenizer pour toutes les politiques."""

    model: Any
    tokenizer: Any
