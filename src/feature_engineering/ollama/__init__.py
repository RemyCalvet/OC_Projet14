"""Client local explicite, sans appel réseau à l'import."""

from .ollama_client import OllamaClient
from .ollama_error import OllamaError
from .ollama_response import OllamaResponse
from .ollama_settings import OllamaSettings

__all__ = ["OllamaClient", "OllamaError", "OllamaResponse", "OllamaSettings"]
