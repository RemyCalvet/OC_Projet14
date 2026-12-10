"""Tracer les rejets de validation sans recopier les données invalides."""

from uuid import uuid4

from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool

from .journal import AuditUnavailableError


class AuditValidationHandler:
    """Enregistrer les rejets de /ask avant de renvoyer une erreur générique."""

    def __init__(self, journal):
        self.journal = journal

    async def __call__(self, request, error: RequestValidationError):
        if request.url.path != "/ask":
            return await request_validation_exception_handler(request, error)

        request_id = str(uuid4())

        try:
            await run_in_threadpool(self.journal.append, request_id, "rejected", status_code=422)
        except AuditUnavailableError:
            return JSONResponse({"detail": "Journal d'audit indisponible."}, status_code=503,
                                headers={"X-Request-ID": request_id})

        # Les erreurs Pydantic contiennent l'entrée originale : ne pas la renvoyer.
        return JSONResponse({"detail": "Requête invalide."}, status_code=422,
                            headers={"X-Request-ID": request_id})
