"""Chargement matériel du modèle et des seuls adaptateurs effectivement demandés."""

from ...common.generation.base_model_cache import base_model_cache
from ...supervised_fine_tuning.data.clinical_corpus import ClinicalData
from ..configuration.api_settings import ApiSettings
from ..errors.model_unavailable_error import ModelUnavailableError
from .loaded_model import LoadedModel
from .model_artifact import ModelArtifact
from .model_catalog import ModelCatalog


class ModelLoader:
    """Différer les imports lourds et les allocations GPU jusqu'au premier appel."""

    def __init__(self, settings: ApiSettings):
        self.settings = settings

    def load_base(self, artifact: ModelArtifact) -> LoadedModel:
        """Charger la révision exacte avec le tokenizer local vérifié du projet."""

        import torch
        from transformers import AutoModelForCausalLM

        catalog = ModelCatalog(self.settings)

        # Vérifier que les fichiers du modèle correspondent aux empreintes attendues.
        catalog.verify_artifact(artifact)

        device = self.settings.device

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cuda" and not torch.cuda.is_available():
            raise ModelUnavailableError(
                "CUDA indisponible ; définir API_DEVICE=cpu ou installer PyTorch CUDA."
            )

        precision = torch.float32

        if device == "cuda":
            precision = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )

        # Préparer l’outil de découpage du texte utilisé par le modèle.
        tokenizer = ClinicalData.create_tokenizer()
        model = AutoModelForCausalLM.from_pretrained(
            artifact.model_id,
            revision=artifact.revision,
            cache_dir=base_model_cache(self.settings.root),
            dtype=precision,
            attn_implementation="sdpa",
            local_files_only=self.settings.local_files_only,
        ).to(device)
        model.config.eos_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.use_cache = True
        model.requires_grad_(False)
        model.eval()

        # Vérifier que les fichiers du modèle correspondent aux empreintes attendues.
        catalog.verify_artifact(artifact)

        return LoadedModel(model, tokenizer)

    def load_adapter(self, runtime: LoadedModel, artifact: ModelArtifact) -> None:
        """Ajouter une politique au modèle Base existant, sans charger de référence DPO."""

        from peft import PeftModel

        catalog = ModelCatalog(self.settings)

        # Vérifier que les fichiers du modèle correspondent aux empreintes attendues.
        catalog.verify_artifact(artifact)

        name = artifact.version.value

        if isinstance(runtime.model, PeftModel):
            # Charger l’adaptateur qui contient les ajustements appris à l’entraînement.
            runtime.model.load_adapter(
                artifact.adapter_directory, adapter_name=name, is_trainable=False
            )
        else:
            runtime.model = PeftModel.from_pretrained(
                runtime.model,
                artifact.adapter_directory,
                adapter_name=name,
                is_trainable=False,
            )

        runtime.model.eval()
        catalog.verify_artifact(artifact)
