"""Étapes communes des conversions de questions médicales en conversations SFT."""

from abc import abstractmethod

from .dataset_converter import DatasetConverter


class ConversationConverter(DatasetConverter):
    """Laisser au corpus ses filtres et partager la séparation prompt/réponse."""

    @abstractmethod
    def prepare_item(self, item):
        """Préparer l'enregistrement ; retourner None pour une exclusion métier."""

        raise NotImplementedError

    @abstractmethod
    def build_conversation_messages(self, item):
        """Construire les messages à partir des champs propres au corpus."""

        raise NotImplementedError

    def _convert_example_to_prompt_completion(self, item):
        """Appliquer les filtres avant de séparer le contexte de la cible assistant."""

        prepared = self.prepare_item(item)

        if prepared is None:
            return None

        messages = self.build_conversation_messages(prepared)

        return {"prompt": messages[:-1], "completion": messages[-1:]}
