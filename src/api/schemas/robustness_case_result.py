"""Résultat explicable d'un contrôle de robustesse."""

from pydantic import BaseModel

from .ask_response import AskResponse


class RobustnessCaseResult(BaseModel):
    """Conserver question, critère attendu et réponse avec sa provenance."""

    case_id: str
    category: str
    question: str
    task: str
    expected: str
    source: str | None = None
    passed: bool
    reason: str
    response: AskResponse
