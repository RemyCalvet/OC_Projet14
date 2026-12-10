"""Erreur de persistance qui interdit de livrer une réponse non tracée."""


class AuditUnavailableError(RuntimeError):
    """Aucune génération ne doit commencer sans trace durable."""
