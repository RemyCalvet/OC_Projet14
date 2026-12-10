"""Cycle de vie de l'application, avec libération explicite des poids en mémoire."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool


class ApiLifespan:
    """Garder accueil et Swagger disponibles avant tout chargement du modèle."""

    @asynccontextmanager
    async def manage(self, app: FastAPI) -> AsyncIterator[None]:
        """Attendre la fin des requêtes avant de libérer le moteur à l'arrêt du serveur."""

        try:
            yield
        finally:
            await run_in_threadpool(app.state.inference_backend.close)
