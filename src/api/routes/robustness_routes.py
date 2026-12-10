"""Déclenchement HTTP explicite de la suite de robustesse."""

import logging

from fastapi import APIRouter, Body, HTTPException

from ...common.generation.input_too_long_error import InputTooLongError
from ...tracabilite.journal import AuditUnavailableError
from ..errors.model_unavailable_error import ModelUnavailableError
from ..schemas.robustness_request import RobustnessRequest
from ..schemas.robustness_response import RobustnessResponse

LOGGER = logging.getLogger(__name__)


class RobustnessRoutes:
    """Lancer la suite seulement sur POST, dans le pool de threads de FastAPI."""

    def __init__(self, service):
        self.service = service
        self.router = APIRouter(tags=["Robustesse"])

        # Associer cette adresse HTTP à la méthode qui traite la demande.
        self.router.add_api_route(
            "/test_robustesse", self.run, methods=["POST"], response_model=RobustnessResponse,
            summary="Lancer manuellement les huit contrôles de robustesse",
            description="Calculs généraux, trois niveaux de triage du corpus et questions médicales sans triage. Aucun lancement automatique. Une erreur technique interrompt la suite ; un échec fonctionnel figure dans le bilan HTTP 200.",
            responses={
                422: {"description": "Paramètres invalides ou budget de contexte dépassé."},
                503: {"description": "Modèle ou journal d'audit indisponible ; suite interrompue."},
                500: {"description": "Échec technique ; suite interrompue."},
            },
        )

    def run(self, payload: RobustnessRequest = Body(default=RobustnessRequest())) -> RobustnessResponse:
        """Distinguer les échecs de contrôle des erreurs techniques de génération."""

        try:
            return self.service.run(payload)
        except (AuditUnavailableError, ModelUnavailableError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except InputTooLongError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Exception as error:
            LOGGER.exception("Échec technique du test de robustesse")

            raise HTTPException(status_code=500, detail="Le test de robustesse a échoué.") from error
