"""Erreur de budget de contexte, exposable sans tronquer la question."""


class InputTooLongError(ValueError):
    """Signaler une entrée dépassant la limite ou le contexte disponible du modèle."""
