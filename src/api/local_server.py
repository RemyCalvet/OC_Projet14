"""Démarrer le serveur local avec le port défini dans .env."""

import uvicorn

from .configuration.api_settings import ApiSettings


class LocalServer:
    """Configurer le lancement local indépendamment des variables du terminal."""

    @staticmethod
    def run():
        """Lire le port, afficher les adresses et démarrer un seul worker."""

        # Lire la configuration de l’API adaptée à son mode de lancement.
        settings = ApiSettings.from_environment()
        print(f"Accueil : http://127.0.0.1:{settings.port}/", flush=True)
        print(f"Swagger : http://127.0.0.1:{settings.port}/docs", flush=True)

        # Démarrer le serveur HTTP avec l’adresse et le port configurés.
        uvicorn.run("src.api.main:app", host="127.0.0.1", port=settings.port, workers=1)


if __name__ == "__main__":
    LocalServer.run()
