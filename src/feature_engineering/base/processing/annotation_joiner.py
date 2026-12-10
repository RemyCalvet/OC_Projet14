"""Jointure de feature engineering ; la priorité dérivée n'est pas une annotation saisie."""

from copy import deepcopy

from ...annotations.annotation_identity import AnnotationIdentity
from ..formatting.prompt_selector import PromptSelector


class AnnotationJoiner:
    """Qualifier les sources sans fabriquer de réponse supervisée de triage."""

    PRIORITIES = {"1": "URGENCE_VITALE", "2": "URGENCE_VITALE",
                  "3A": "URGENCE_MODEREE", "3B": "URGENCE_MODEREE",
                  "4": "URGENCE_MODEREE", "5": "CONSULTATION_DIFFEREE"}

    def __init__(self, repository, *, include_ai=False):
        self.repository, self.include_ai = repository, include_ai

    def join(self, row, dataset, relative_path, *, occurrence=1):
        """Enrichir une copie de la ligne avec sa qualification retenue ; refuser une annotation obsolète."""

        # Rattacher l’enregistrement à son identité dans le corpus source.
        identity = AnnotationIdentity.from_record(dataset, relative_path, row, occurrence=occurrence)
        state = self.repository.state(identity)

        if state == "obsolete":
            raise ValueError(f"Annotation obsolète : {AnnotationIdentity.key(identity)}")

        annotation = self.repository.lookup(identity)
        accepted = annotation is not None and (state == "ok" or self.include_ai)
        level = self.PRIORITIES.get(annotation["niveau_french"]) if accepted else None

        # Choisir les consignes correspondant à la priorité de triage.
        fields = {"annotation_french": annotation, "etat_annotation": state,
                  "provenance_annotation": identity, "niveau_urgence": level,
                  "system_prompt": PromptSelector.for_level(level)}

        if set(fields) & set(row):
            raise ValueError("La jointure ne doit pas écraser des champs sources.")

        return deepcopy(row) | fields

    def iterate_records(self, datasets):
        """Parcourir les sources avec leur occurrence et produire les lignes enrichies, sans réécrire les corpus."""

        for name, dataset in datasets.items():
            for path in dataset.list_source_files():
                relative = path.resolve().relative_to(dataset.input_directory).as_posix()

                for number, row, identity in AnnotationIdentity.iterate_records(name, dataset, path):
                    try:
                        yield self.join(row, name, relative, occurrence=identity["occurrence"])
                    except ValueError as error:
                        raise ValueError(f"{path}, enregistrement {number}: {error}") from error
