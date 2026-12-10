"""Contrat unique des réponses de triage classables."""

import re

from ...feature_engineering.base.formatting.prompt_selector import TRIAGE_LEVELS


class TriageResponse:
    """Exiger priorité et justification ; accepter une recommandation présente dans les données."""

    @staticmethod
    def parse(answer):
        """Valider les deux rubriques requises et l'éventuelle recommandation non vide."""

        if not isinstance(answer, str):
            raise ValueError("Réponse de triage textuelle attendue.")

        match = re.fullmatch(
            r"Niveau de priorité\s*:\s*(URGENCE_VITALE|URGENCE_MODEREE|CONSULTATION_DIFFEREE)\n"
            r"Justification\s*:\s*([^\n]+)(?:\nRecommandation\s*:\s*([^\n]+))?", answer.strip())
        occurrences = re.findall(r"\b(?:URGENCE_VITALE|URGENCE_MODEREE|CONSULTATION_DIFFEREE)\b", answer)

        if not match or len(occurrences) != 1 or match[1] not in TRIAGE_LEVELS:
            raise ValueError("Réponse de triage attendue : une priorité unique et une justification non vide.")

        if not match[2].strip() or (match[3] is not None and not match[3].strip()):
            raise ValueError("Les rubriques présentes doivent être non vides.")

        return match[1]
