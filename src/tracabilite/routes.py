"""Consultation paginée réservée aux détenteurs du jeton d'audit."""

import secrets
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .journal import AuditJournal, AuditUnavailableError


class AuditRoutes:
    """Protéger les endpoints d'audit avec un secret Bearer distinct."""

    def __init__(self, journal: AuditJournal, token: str | None):
        self.journal = journal
        self.token = token
        self.router = APIRouter(tags=["Traçabilité"], dependencies=[Depends(self.authorize)])

        # Associer cette adresse HTTP à la méthode qui traite la demande.
        self.router.add_api_route("/logs", self.logs, methods=["GET"])
        self.router.add_api_route("/logs/integrity", self.integrity, methods=["GET"])

    def authorize(self, credentials: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False))):
        """Refuser l'accès sans jeton configuré et identique au secret attendu."""

        if not self.token:
            raise HTTPException(503, "Configurer API_AUDIT_TOKEN pour consulter les logs.")

        if credentials is None or not secrets.compare_digest(
            credentials.credentials.encode("utf-8"), self.token.encode("utf-8")
        ):
            raise HTTPException(401, "Jeton d'audit requis.", headers={"WWW-Authenticate": "Bearer"})

    def logs(self, response: Response, request_id: str | None = None,
             after: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200),
             include_content: bool = False):
        """Tracer une consultation et retourner une page d'événements."""

        response.headers["Cache-Control"] = "no-store"

        try:
            self.journal.append(str(uuid4()), "logs_read", actor="audit_token",
                                filter_request_id=request_id, after=after, limit=limit,
                                include_content=include_content)
            events = self.journal.read(request_id=request_id, after=after, limit=limit,
                                       include_content=include_content)

            return {"items": events, "next_after": events[-1]["sequence"] if events else after}
        except AuditUnavailableError as error:
            raise HTTPException(503, str(error)) from error

    def integrity(self, response: Response):
        """Tracer le contrôle puis vérifier la chaîne complète."""

        response.headers["Cache-Control"] = "no-store"

        try:
            self.journal.append(str(uuid4()), "integrity_read", actor="audit_token")

            return self.journal.verify()
        except AuditUnavailableError as error:
            raise HTTPException(503, str(error)) from error
