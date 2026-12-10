"""Contrôles locaux des versions et des ressources de calcul."""

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.requirements import Requirement


class RuntimeEnvironment:
    """Échouer avant le chargement des poids si l'environnement est incompatible."""

    @staticmethod
    def validate_dependencies(root: Path):
        """Vérifier les contraintes du projet ; elles restent la source de vérité."""

        # Lire le contenu du fichier en mémoire.
        project = tomllib.loads(
            (Path(root) / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]
        errors = []

        for declaration in project["dependencies"]:
            requirement = Requirement(declaration)

            if requirement.marker and not requirement.marker.evaluate():
                continue

            try:
                installed = version(requirement.name)
            except PackageNotFoundError:
                errors.append(f"{requirement.name} : absent")
                continue

            if not requirement.specifier.contains(installed):
                errors.append(
                    f"{requirement.name} : {installed}, attendu {requirement.specifier}"
                )

        if errors:
            raise RuntimeError(
                "Dépendances incompatibles : "
                + "; ".join(errors)
                + ". Exécuter uv sync --locked."
            )

        return {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "trl",
                "peft",
                "datasets",
                "accelerate",
            )
        }

    @staticmethod
    def require_cuda():
        """Retourner les capacités du GPU avant tout téléchargement de poids."""

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA indisponible ; utiliser la préparation seule sur CPU."
            )

        gpu = torch.cuda.get_device_properties(0)

        return {
            "gpu": gpu.name,
            "vram_gib": gpu.total_memory / 1024**3,
            "bf16": torch.cuda.is_bf16_supported(),
        }
