"""Vérifier les volumes avant de remplacer le service déjà déployé."""

import json
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

from src.api.configuration.api_settings import ApiSettings
from src.api.inference.model_catalog import ModelCatalog
from src.common.generation.base_model_cache import base_model_cache
from src.common.generation.model_version import ModelVersion
from src.supervised_fine_tuning.data.clinical_corpus import ClinicalData
from src.tracabilite.journal import AuditJournal


class DeploymentAssetsCheck:
    """Refuser un déploiement dont les trois politiques ne sont pas utilisables localement."""

    @staticmethod
    def _cached_file(model_id: str, revision: str, filename: str, *, cache_dir: Path) -> Path:
        """Interroger le cache sans téléchargement ni allocation des poids du modèle."""

        cached = try_to_load_from_cache(model_id, filename, revision=revision, cache_dir=cache_dir)

        if not isinstance(cached, str) or not Path(cached).is_file():
            raise FileNotFoundError(
                f"Fichier Base absent du cache {cache_dir} : {filename}"
            )

        return Path(cached)

    @classmethod
    def run(cls) -> None:
        """Contrôler tokenizer, adaptateurs, poids Base et GPU demandé sans générer de texte."""

        # Lire la configuration de l’API adaptée à son mode de lancement.
        settings = ApiSettings.from_environment(use_process_environment=True)

        # Initialiser la configuration d'audit sans créer de journal.
        AuditJournal(settings.audit_path, settings.audit_content_key)
        catalog = ModelCatalog(settings)

        # Préparer l’outil de découpage du texte utilisé par le modèle.
        ClinicalData.create_tokenizer()
        artifacts = [catalog.resolve(version) for version in ModelVersion]
        baseline = artifacts[0]
        cache_dir = base_model_cache(settings.root)
        cls._cached_file(baseline.model_id, baseline.revision, "config.json", cache_dir=cache_dir)

        try:
            cls._cached_file(baseline.model_id, baseline.revision, "model.safetensors", cache_dir=cache_dir)
        except FileNotFoundError:
            index = cls._cached_file(
                baseline.model_id, baseline.revision, "model.safetensors.index.json", cache_dir=cache_dir
            )

            # Transformer le texte JSON en données utilisables par le programme.
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]

            if not mapping:
                raise ValueError("Index des poids Base vide.")

            for filename in set(mapping.values()):
                cls._cached_file(baseline.model_id, baseline.revision, filename, cache_dir=cache_dir)

        if settings.device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "Le conteneur ne peut pas accéder au GPU CUDA demandé."
                )

        for artifact in artifacts:
            print(
                f"Artefacts vérifiés : {artifact.version.value}, run={artifact.run_id or 'Base'}"
            )


if __name__ == "__main__":
    DeploymentAssetsCheck.run()
