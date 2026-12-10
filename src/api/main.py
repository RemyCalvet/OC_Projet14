"""Point d'entrée ASGI : uvicorn src.api.main:app --host 127.0.0.1 --port 8000."""

from .application import ApiApplication

app = ApiApplication.create_app()
