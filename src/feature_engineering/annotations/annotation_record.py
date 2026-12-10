"""Schéma unique pour les présaisies IA et leur vérification humaine."""

import re
from copy import deepcopy
from typing import Any

from .annotation_identity import AnnotationIdentity


class AnnotationRecord:
    """Aucun niveau d'urgence dérivé n'est stocké dans le référentiel."""

    FIELDS = {
        "dataset",
        "arborescence",
        "source_id",
        "occurrence",
        "empreinte_contenu",
        "statut",
        "niveau_french",
        "justification",
        "reference_grille",
        "commentaire_revue",
    }
    LEVELS = frozenset({"1", "2", "3A", "3B", "4", "5"})

    @classmethod
    def validate(cls, item: object) -> dict[str, Any]:
        """Retourner une copie normalisée ; lever ValueError pour un schéma invalide.

        Ce contrôle porte sur les types, la clé et la traçabilité, pas sur
        l'exactitude clinique du niveau ou de sa justification.
        """

        if not isinstance(item, dict) or set(item) != cls.FIELDS:
            raise ValueError(
                "Schéma d'annotation incorrect : " + ", ".join(sorted(cls.FIELDS))
            )

        AnnotationIdentity.key(item)

        if not isinstance(item["empreinte_contenu"], str) or not re.fullmatch(
            r"[0-9a-f]{64}", item["empreinte_contenu"]
        ):
            raise ValueError("empreinte_contenu doit être un SHA-256 hexadécimal.")

        if item["statut"] not in ("ia", "ok"):
            raise ValueError("statut doit valoir ia ou ok.")

        level = item["niveau_french"]

        if level is not None and (
            not isinstance(level, str) or level not in cls.LEVELS
        ):
            raise ValueError("Niveau FRENCH attendu : 1, 2, 3A, 3B, 4, 5 ou null.")

        for field in ("justification", "reference_grille", "commentaire_revue"):
            if not isinstance(item[field], str):
                raise ValueError(f"{field} doit être un texte.")

        if not item["justification"].strip():
            raise ValueError(
                "La justification est obligatoire, même pour un niveau null."
            )

        if level is not None and not item["reference_grille"].strip():
            raise ValueError(
                "Une rubrique et un critère de grille sont requis pour un niveau."
            )

        result = deepcopy(item)
        result["arborescence"] = AnnotationIdentity.normalize_path(item["arborescence"])

        return result

    @classmethod
    def proposed(
        cls,
        identity: dict[str, Any],
        *,
        niveau_french: str | None,
        justification: str,
        reference_grille: str = "",
    ) -> dict[str, Any]:
        """Construire une présaisie ia validée en mémoire, sans écrire le référentiel."""

        return cls.validate(
            identity
            | {
                "statut": "ia",
                "niveau_french": niveau_french,
                "justification": justification,
                "reference_grille": reference_grille,
                "commentaire_revue": "",
            }
        )
