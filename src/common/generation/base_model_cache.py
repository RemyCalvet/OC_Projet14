"""Emplacement du cache du modèle de base dans le projet."""

from pathlib import Path


def base_model_cache(root: Path) -> Path:
    return Path(root) / "data" / "baseModel" / "hub"
