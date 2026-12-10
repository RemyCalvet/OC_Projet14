"""Adaptation HTTP du cas d'usage /ask."""

import logging
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Response
from ...tracabilite.journal import AuditUnavailableError

from ...common.generation.input_too_long_error import InputTooLongError
from ..errors.model_unavailable_error import ModelUnavailableError
from ..schemas.ask_request import AskRequest
from ..schemas.ask_response import AskResponse
from ..services.ask_service import AskService

LOGGER = logging.getLogger(__name__)


class AskRoutes:
    """Exécuter l'inférence synchrone dans le pool de threads de FastAPI."""

    def __init__(self, service: AskService):
        self.service = service
        self.router = APIRouter(tags=["Inférence"])

        # Associer cette adresse HTTP à la méthode qui traite la demande.
        self.router.add_api_route(
            "/ask",
            self.ask,
            methods=["POST"],
            response_model=AskResponse,
            summary="Interroger Qwen Base, SFT ou SFT+DPO",
            description=(
                "Choisir un modèle dans la liste **Examples** du corps de requête, "
                "puis cliquer sur **Try it out** pour adapter la question.\n\n"
                "| `version` | Modèle |\n"
                "| --- | --- |\n"
                "| `baseline` | Qwen3-1.7B-Base, sans fine-tuning |\n"
                "| `sft` | Qwen3-1.7B après entraînement supervisé (SFT) |\n"
                "| `sft_dpo` | Qwen3-1.7B après SFT puis DPO (par défaut) |\n\n"
                "Les versions `sft` et `sft_dpo` utilisent leur export **current**. "
                "La réponse indique le run utilisé (`run_id`) et son éventuel "
                "mode essai (`trial_mode`)."
            ),
            responses={
                422: {"description": "Requête invalide ou budget de contexte dépassé."},
                503: {"description": "Version absente ou poids impossibles à charger."},
                500: {"description": "Échec interne de la génération."},
            },
        )

    def ask(
        self,
        response: Response,
        payload: AskRequest = Body(
            openapi_examples={
                version: {
                    "summary": label,
                    "value": {**AskRequest().model_dump(mode="json"), "version": version},
                }
                for version, label in (
                    ("sft_dpo", "SFT + DPO — Qwen3-1.7B (par défaut)"),
                    ("baseline", "Baseline — Qwen3-1.7B-Base"),
                    ("sft", "SFT — Qwen3-1.7B supervisé"),
                )
            }
        ),
    ) -> AskResponse:
        """Traduire les erreurs métier sans exposer une trace interne au client."""

        try:
            request_id = str(uuid4())
            response.headers["X-Request-ID"] = request_id

            return self.service.ask(payload, request_id)
        except AuditUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error), headers={"X-Request-ID": request_id}) from error
        except InputTooLongError as error:
            raise HTTPException(status_code=422, detail=str(error), headers={"X-Request-ID": request_id}) from error
        except ModelUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error), headers={"X-Request-ID": request_id}) from error
        except Exception as error:
            LOGGER.error(
                "Échec d'inférence pour la politique %s", payload.version.value
            )

            raise HTTPException(
                status_code=500, detail="La génération a échoué.", headers={"X-Request-ID": request_id}
            ) from error
