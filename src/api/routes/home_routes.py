"""Page HTML de présentation de l'API et accès à Swagger."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse


class HomeRoutes:
    """Servir une présentation statique sans charger les ressources du modèle."""

    def __init__(self):
        # Lire le contenu du fichier en mémoire.
        self._html = (
            Path(__file__).resolve().parents[1] / "templates/index.html"
        ).read_text(encoding="utf-8")
        self.router = APIRouter()

        # Associer cette adresse HTTP à la méthode qui traite la demande.
        self.router.add_api_route(
            "/",
            self.index,
            methods=["GET"],
            response_class=HTMLResponse,
            include_in_schema=False,
        )

    def index(self) -> HTMLResponse:
        """Présenter le contrat d'inférence et un lien vers la documentation interactive."""

        return HTMLResponse(self._html)
