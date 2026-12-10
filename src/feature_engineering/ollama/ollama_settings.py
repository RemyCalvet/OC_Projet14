"""Paramètres du serveur local, sans chargement de modèle à l'import."""

import math
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class OllamaSettings:
    """Configurer une requête explicite ; aucune installation automatique."""

    model: str = "qwen3.8:27b"
    base_url: str = "http://localhost:11434"
    timeout: float = 300.0
    context_length: int = 16384
    max_new_tokens: int = 512
    think: bool = False
    keep_alive: str = "10m"

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Le nom du modèle Ollama est obligatoire.")

        if not isinstance(self.base_url, str):
            raise ValueError("Une URL de serveur Ollama est requise.")

        url = urlsplit(self.base_url)

        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "URL Ollama HTTP(S) attendue, sans identifiants, requête ni fragment."
            )

        if (
            type(self.timeout) not in (int, float)
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("Le délai Ollama doit être positif et fini.")

        for name in ("context_length", "max_new_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} doit être un entier strictement positif.")

        if self.max_new_tokens >= self.context_length:
            raise ValueError("Le contexte doit laisser de la place au prompt.")

        if type(self.think) is not bool:
            raise ValueError("think doit être un booléen.")

        if not isinstance(self.keep_alive, str) or not self.keep_alive.strip():
            raise ValueError("Une durée keep_alive est requise.")
