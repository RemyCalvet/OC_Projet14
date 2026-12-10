"""Moteur partagé et synchronisé pour Base, SFT et SFT+DPO."""

import gc
import logging
import sys
from contextlib import nullcontext
from threading import RLock

from ...common.generation.chat_generator import ChatGenerator
from ..configuration.api_settings import ApiSettings
from ..errors.model_unavailable_error import ModelUnavailableError
from ...common.generation.model_version import ModelVersion
from .base.inference_backend import InferenceBackend
from .inference_result import InferenceResult
from .loaded_model import LoadedModel
from .model_catalog import ModelCatalog
from .model_loader import ModelLoader
from ...feature_engineering.base.formatting.prompt_selector import PromptSelector

LOGGER = logging.getLogger(__name__)


class LocalQwenBackend(InferenceBackend):
    """Réutiliser un seul modèle et sérialiser sélection d'adaptateur et génération.

    Aucun téléchargement ni chargement de poids n'a lieu dans le constructeur.
    Une politique manquante échoue explicitement, sans repli silencieux sur Base.
    """

    def __init__(
        self,
        settings: ApiSettings,
        *,
        catalog: ModelCatalog | None = None,
        loader: ModelLoader | None = None,
    ):
        self.settings = settings
        self.catalog = catalog if catalog is not None else ModelCatalog(settings)
        self.loader = loader if loader is not None else ModelLoader(settings)
        self._runtime: LoadedModel | None = None
        self._loaded_adapters: set[ModelVersion] = set()

        # Partager un verrou pour empêcher deux requêtes de changer d’adaptateur en même temps.
        self._lock = RLock()

    def _prepare_policy(self, artifact):
        """Installer paresseusement la politique et garder tous les paramètres gelés."""

        try:
            if self._runtime is None:
                # Charger les poids du modèle de base avant d’appliquer un éventuel adaptateur.
                self._runtime = self.loader.load_base(
                    self.catalog.resolve(ModelVersion.BASELINE)
                )

            if artifact.version != ModelVersion.BASELINE:
                if artifact.version not in self._loaded_adapters:
                    # Charger l’adaptateur qui contient les ajustements appris à l’entraînement.
                    self.loader.load_adapter(self._runtime, artifact)
                    self._loaded_adapters.add(artifact.version)

                # Activer l’adaptateur demandé pour les prochains calculs.
                self._runtime.model.set_adapter(artifact.version.value)

                # PEFT set_adapter peut réactiver requires_grad ; l'API ne fait aucun apprentissage.
                self._runtime.model.requires_grad_(False)
                self._runtime.model.eval()
        except ModelUnavailableError:
            self.close()

            raise
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            self.close()
            LOGGER.exception(
                "Chargement impossible pour la politique %s", artifact.version.value
            )

            raise ModelUnavailableError(
                "Chargement impossible. Vérifier les poids en cache, les adaptateurs et la mémoire disponible. "
                "API_LOCAL_FILES_ONLY=false autorise le téléchargement des poids Base."
            ) from error

    def generate(
        self, question: str, version: ModelVersion, max_new_tokens: int, *, task: str = "triage"
    ) -> InferenceResult:
        """Choisir une politique et produire sa réponse sous le même verrou."""

        prompt = PromptSelector.for_task(task).strip()

        # Garder ensemble le choix du modèle et son utilisation, sans interférence entre requêtes.
        with self._lock:
            artifact = self.catalog.resolve(version)
            self._prepare_policy(artifact)
            runtime = self._runtime

            # Utiliser le modèle de base sans appliquer les ajustements de l’adaptateur.
            selection = (
                runtime.model.disable_adapter()
                if version == ModelVersion.BASELINE and self._loaded_adapters
                else nullcontext()
            )

            with selection:
                # Demander au modèle de produire la réponse et ses informations de génération.
                generation = ChatGenerator.generate(
                    runtime.model,
                    runtime.tokenizer,
                    question,
                    system_prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    max_input_tokens=self.settings.max_input_tokens,
                    capture_input=True,
                )

            return InferenceResult(
                artifact, generation, effective_system_prompt=prompt,
            )

    def close(self) -> None:
        """Libérer les poids et le cache CUDA à la fermeture de l'application."""

        with self._lock:
            self._runtime = None
            self._loaded_adapters.clear()
            gc.collect()
            torch = sys.modules.get("torch")

            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
