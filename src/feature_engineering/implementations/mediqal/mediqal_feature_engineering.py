"""Conversion MediQAl vers les conversations SFT prompt/completion."""

import re
from typing import Any

from ...base.datasets.base.conversation_converter import ConversationConverter
from ....common.generation.chat_messages import ChatMessages


class MediQAlConverter(ConversationConverter):
    """Adapter les QCM et questions ouvertes aux règles SFT communes.

    Ne pas créer d'explications.
    """

    EXCLUDED_TERMS = (
        "est faux",
        "est fausse",
        "sont faux",
        "sont fausses",
        "est inexact",
        "est inexacte",
        "sont inexacts",
        "sont inexactes",
        "est incorrect",
        "est incorrecte",
        "sont incorrects",
        "sont incorrectes",
        "est erroné",
        "est erronée",
        "sont erronées",
        "est inexactee",
        "suivants, un seul n'est pas",
        "la réponse fausse",
    )

    # Ajouter ici les codes littéraux et leur caractère de remplacement.
    SPECIAL_CHARACTER_REPLACEMENTS = {
        r"\u00e9": "é",
        r"\u00e8": "è",
        r"\u00e0": "à",
        r"\u00e7": "ç",
        r"\u00e2": "â",
        "Cas clinique : ": "",
    }

    @classmethod
    def _replace_special_character_codes(cls, value: Any) -> Any:
        """Remplacer les codes dans les valeurs textuelles sans modifier la source.

        Le lecteur JSON décode déjà les échappements Unicode standards. Cette
        étape traite les codes restés littéraux (par exemple doublement échappés)
        et permet d'ajouter manuellement d'autres remplacements à la table.
        """

        if isinstance(value, str):
            for code, character in cls.SPECIAL_CHARACTER_REPLACEMENTS.items():
                value = value.replace(code, character)

            return value

        if isinstance(value, dict):
            return {
                key: cls._replace_special_character_codes(item)
                for key, item in value.items()
            }

        if isinstance(value, list):
            return [cls._replace_special_character_codes(item) for item in value]

        return value

    def prepare_item(
            self, item: dict[str, Any]
    ) -> dict | None:
        """Appliquer les remplacements propres à MediQAl avant le filtrage SFT."""

        item = self._replace_special_character_codes(item)
        return self._exclude_example_requesting_negative_answer(item)

    @classmethod
    def _exclude_example_requesting_negative_answer(
            cls, item: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Filtrer les questions négatives en ignorant casse et espacements."""

        if not isinstance(item, dict):
            raise ValueError("Chaque exemple doit être un objet JSON.")

        question = cls._validate_and_strip_text(item.get("question"), "question")

        if not cls.EXCLUDED_TERMS:
            return item

        # Repérer les formulations qui demandent de choisir une réponse fausse pour exclure ces questions.
        alternatives = [
            r"\s+".join(re.escape(word) for word in term.split())
            for term in cls.EXCLUDED_TERMS
        ]
        pattern = r"\b(?:" + "|".join(alternatives) + r")\b"

        return None if re.search(pattern, question, flags=re.IGNORECASE) else item

    @staticmethod
    def _remove_subject_segments(question: str) -> str:
        """Retirer chaque segment de « Matière : » au prochain double saut de ligne inclus."""

        return re.sub(r"Matière :.*?\n\n", "", question, flags=re.DOTALL)

    def build_conversation_messages(self, item: dict[str, Any]) -> list[dict[str, str]]:
        """Conserver le contexte clinique et adapter QCM, QCU ou question ouverte en conversation."""

        if not isinstance(item, dict):
            raise ValueError("Chaque exemple doit être un objet JSON.")

        question = self._validate_and_strip_text(item.get("question"), "question")
        subject = item.get("medical_subject")
        task = item.get("task")

        # Pour un QCM ou un QCU, retrouver le texte des bonnes réponses à partir de leurs lettres.
        if task in ("QCM", "QCU"):
            labels = self._validate_and_strip_text(
                item.get("correct_answers"), "correct_answers"
            )
            labels = [label.strip() for label in labels.split(",")]

            if task == "QCU" and len(labels) != 1:
                raise ValueError("Un QCU doit avoir exactement une bonne réponse.")

            letters = []

            # Vérifier chaque lettre de réponse et refuser les doublons.
            for label in labels:
                if len(label) != 1 or label.upper() not in "ABCDE":
                    raise ValueError(
                        f"Bonne réponse invalide : {label!r} (A...E attendu)."
                    )

                letter = label.upper()

                if letter in letters:
                    raise ValueError(f"Bonne réponse dupliquée : {letter}.")

                letters.append(letter)

            answers = item.get("answers")

            if answers is None:
                answers = {
                    letter: item.get(f"answer_{letter.lower()}") for letter in "ABCDE"
                }

            if not isinstance(answers, dict):
                raise ValueError(
                    "answers doit associer les lettres A à E aux réponses."
                )

            answer = ", ".join(
                self._validate_and_strip_text(answers.get(letter), f"answers[{letter}]")
                for letter in sorted(letters)
            )
        elif task is None:
            answer = self._validate_and_strip_text(item.get("answer"), "answer")
        else:
            raise ValueError(f"Type de tâche MediQAl inconnu : {task!r}.")

        user = (
            question
            if subject is None
            else (
                f"Matière : {self._validate_and_strip_text(subject, 'medical_subject')}\n\n{question}"
            )
        )

        # Construire le dialogue : consignes, question de l’utilisateur, puis réponse attendue.
        messages = ChatMessages.build(user, system_prompt=self.system_prompt, answer=answer)
        clinical_case = item.get("clinical_case")

        # Ajouter le cas clinique à la question lorsqu’il est disponible.
        if clinical_case is not None:
            context = self._validate_and_strip_text(clinical_case, "clinical_case")
            messages[1]["content"] = (
                f"Cas clinique : {context}\n\n{messages[1]['content']}"
            )

        messages[1]["content"] = self._remove_subject_segments(messages[1]["content"])
        messages[1]["content"] = self._replace_special_character_codes(
            messages[1]["content"]
        )

        return messages
