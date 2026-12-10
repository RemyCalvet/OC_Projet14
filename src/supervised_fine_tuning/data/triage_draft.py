"""Réutiliser une annotation FRENCH pour préremplir la réponse de triage."""

from ...feature_engineering.annotations.annotation_identity import AnnotationIdentity
from ...feature_engineering.base.processing.annotation_joiner import AnnotationJoiner


class TriageDraft:
    """Assembler les éléments existants sans appeler un modèle ni inventer de recommandation."""

    # Repérer et refuser les anciens fichiers contenant encore ce marqueur.
    MISSING_RECOMMENDATION = "À compléter lors de la revue clinique."

    @classmethod
    def build(cls, annotation, clinical_case):
        """Reprendre priorité et justification ; écarter les cas sans récit ou sans niveau."""

        level = AnnotationJoiner.PRIORITIES.get(annotation["niveau_french"])

        if level is None or not isinstance(clinical_case, str) or not clinical_case.strip():
            return None

        # Une seule ligne par rubrique conserve le contrat de réponse SFT.
        justification = " ".join(annotation["justification"].split())

        if not justification:
            return None

        return {
            "task": "triage",
            "user": clinical_case.strip(),
            "answer": f"Niveau de priorité: {level}\nJustification: {justification}",
            "niveau_urgence": level,
            "observations_verifiees": False,
            "justification_verifiee": False,
            "informations_insuffisantes": False,
            "annotation_statut_source": annotation["statut"],
            "annotation_sha256": AnnotationIdentity.fingerprint(annotation),
        }
