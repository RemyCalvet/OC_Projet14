"""Assemblage de l'API par injection des services, sans fonctions imbriquées."""

from fastapi import FastAPI
from ..tracabilite.journal import AuditJournal
from ..tracabilite.routes import AuditRoutes
from ..tracabilite.validation import AuditValidationHandler
from fastapi.exceptions import RequestValidationError

from .configuration.api_settings import ApiSettings
from .inference.local_qwen_backend import LocalQwenBackend
from .inference.vllm_backend import VllmBackend
from .inference.base.inference_backend import InferenceBackend
from .routes.ask_routes import AskRoutes
from .routes.home_routes import HomeRoutes
from .services.api_lifespan import ApiLifespan
from .services.ask_service import AskService
from .routes.robustness_routes import RobustnessRoutes
from .services.robustness_service import RobustnessService


class ApiApplication:
    """Construire une instance isolée, dont le moteur peut être remplacé pour les tests."""

    @staticmethod
    def create_container_app() -> FastAPI:
        """Lire les paramètres injectés par Compose dans le conteneur."""

        return ApiApplication.create_app(ApiSettings.from_environment(use_process_environment=True))

    @staticmethod
    def create_app(
        settings: ApiSettings | None = None, backend: InferenceBackend | None = None
    ) -> FastAPI:
        """Enregistrer les routes et le cycle de vie sans charger de poids Qwen."""

        # Lire la configuration de l’API adaptée à son mode de lancement.
        settings = settings if settings is not None else ApiSettings.from_environment()
        if backend is None:
            backend = VllmBackend(settings) if settings.backend == "vllm" else LocalQwenBackend(settings)

        # Créer l’application qui reçoit les requêtes HTTP.
        application = FastAPI(
            title="API Qwen3 — Baseline, SFT et SFT+DPO",
            description="Inférence locale du POC médical. Choisir la politique dans POST /ask.",
            version="1.0.0",
            lifespan=ApiLifespan().manage,
        )
        application.state.inference_backend = backend

        # Ajouter les routes du service à l’application HTTP.
        application.include_router(HomeRoutes().router)
        journal = AuditJournal(settings.audit_path, settings.audit_content_key)
        application.add_exception_handler(RequestValidationError, AuditValidationHandler(journal))
        ask_service = AskService(backend, journal, settings)
        application.include_router(AskRoutes(ask_service).router)
        application.include_router(RobustnessRoutes(RobustnessService(ask_service)).router)
        application.include_router(AuditRoutes(journal, settings.audit_token).router)

        return application
