"""Version absente ou modèle impossible à charger sur la machine locale."""


class ModelUnavailableError(RuntimeError):
    """Permettre à la route de distinguer l'indisponibilité du service d'une entrée invalide."""
