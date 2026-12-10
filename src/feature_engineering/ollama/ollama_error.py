"""Échec explicite du dialogue, à distinguer d'une annotation au niveau null."""


class OllamaError(RuntimeError):
    """Transport, protocole ou réponse incomplète ; ne jamais importer cet échec."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable
