"""Description vérifiée d'une politique, sans charger ses poids."""

from dataclasses import dataclass, field
from pathlib import Path

from ...common.generation.model_version import ModelVersion


@dataclass(frozen=True)
class ModelArtifact:
    """Associer un adaptateur à la révision Base et au système de son entraînement."""

    version: ModelVersion
    model_id: str
    revision: str
    system_prompt: str
    adapter_directory: Path | None = None
    run_id: str | None = None
    trial_mode: bool = False
    file_hashes: dict[str, str] = field(default_factory=dict)
