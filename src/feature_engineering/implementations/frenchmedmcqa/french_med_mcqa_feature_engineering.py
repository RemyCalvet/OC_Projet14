"""Conversion FrenchMedMCQA vers le format conversationnel prompt/completion.

Utiliser convert_example pour convertir un enregistrement en conversation.
Les entrées JSONL, JSON et Parquet peuvent contenir answers et lettres A...E
ou les colonnes brutes answer_a...answer_e et indices 0...4.
"""

import re
from typing import Any

from ...base.datasets.base.conversation_converter import ConversationConverter
from ....common.generation.chat_messages import ChatMessages


class FrenchMedMCQAConverter(ConversationConverter):
    """Conserver les bonnes réponses textuelles, sans inventer d'explication."""

    # Ajouter ici les termes entraînant l'exclusion de l'exemple entier.
    EXCLUDED_TERMS = (
        "est faux",
        "est fausse",
        "sont faux",
        "sont fausses",
        "est inexact",
        "est inexacte",
        "sont inexacts",
        "sont inexactes",
        "exactes",
        "inexacte(s)",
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
        "laquelle",
        "réponse(s) exacte(s)",
        "réponse{s) exacte{s)",
        "réponse exacte",
        "réponses exactes",
        "réponses inexactes",
        "Cocher les réponse",
        "Cocher",
        "proposition(s) exacte(s)",
        "est (sont) fausse(s)",
        "proposition(s)",
        "suivants",
        "Parmi",
        "liste suivante",
        "Quelle est la proposition exacte?",
        "proposition fausse",
    )

    @staticmethod
    def _normalize_text_for_term_matching(text: str) -> str:
        """Uniformiser casse et espaces, en séparant mots et ponctuation.

        Assimiler « exacte(s) » à « exactes » ; conserver les autres parenthèses.
        """

        text = re.sub(r"\(s\)", "s ", text, flags=re.IGNORECASE)

        return " ".join(re.findall(r"\w+|[^\w\s]", text.casefold()))

    @classmethod
    def _exclude_example_containing_terms(
            cls, item: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Exclure les questions contenant un terme normalisé, sur des mots entiers."""

        if not isinstance(item, dict):
            raise ValueError("Chaque exemple doit être un objet JSON.")

        question = cls._validate_and_strip_text(item.get("question"), "question")
        question = f" {cls._normalize_text_for_term_matching(question)} "

        # Comparer la question aux expressions exclues après avoir uniformisé les mots et les espaces.
        terms = (
            cls._normalize_text_for_term_matching(term) for term in cls.EXCLUDED_TERMS
        )
        excluded = any(term and f" {term} " in question for term in terms)

        return None if excluded else item

    @staticmethod
    def _remove_multiple_choice_instructions(question: str) -> str:
        """Retirer les consignes de QCM tout en conservant le contexte de la question."""

        introduction = r"\bparmi\s+les\s+propositions\s+suivantes\b"

        if not re.search(introduction, question, flags=re.IGNORECASE):
            return question

        positive = r"(?:exactes?|vraies?|correctes?)\b"
        instruction = (
                r"(?:une\s+seule\s+est\s+"
                + positive
                + r"(?:\s*[,;.?:]\s*laquelle\b)?"
                + r"|laquelle\s+est\s+"
                + positive
                + r"|(?:indiquer|cocher|donner|choisir|sélectionner)\s+"
                + r"(?:celle\s+qui\s+est\s+"
                + positive
                + r"|la\s+réponse\s+"
                + positive
                + r"))"
        )

        # Retirer les consignes de choix multiple tout en conservant la question médicale.
        cleaned = re.sub(
            introduction + r"\s*[,;:]?\s*", "", question, flags=re.IGNORECASE
        )
        cleaned = re.sub(
            r"\b" + instruction + r"\s*[,;.?:]?\s*", "", cleaned, flags=re.IGNORECASE
        )
        cleaned = cleaned.lstrip(" ,;:.?!\n\r\t").strip()

        if not cleaned:
            raise ValueError("La question ne contient que des consignes de QCM.")

        return cleaned

    def build_conversation_messages(self, item: dict[str, Any]) -> list[dict[str, str]]:
        """Valider les indices ou lettres puis sélectionner les textes des seules bonnes réponses."""

        if not isinstance(item, dict):
            raise ValueError("Chaque exemple doit être un objet JSON.")

        question = self._validate_and_strip_text(item.get("question"), "question")
        question = self._remove_multiple_choice_instructions(question)
        subject = item.get("subject_name")
        user = (
            question
            if subject is None
            else (
                f"Matière : {self._validate_and_strip_text(subject, 'subject_name')}\n\n{question}"
            )
        )
        answers = item.get("answers")

        if answers is None:
            answers = {
                letter: item.get(f"answer_{letter.lower()}") for letter in "ABCDE"
            }

        if not isinstance(answers, dict):
            raise ValueError("answers doit associer les lettres A à E aux réponses.")

        correct = item.get("correct_answers")

        if isinstance(correct, str):
            correct = [correct]

        if not isinstance(correct, list) or not correct:
            raise ValueError(
                "correct_answers doit être une liste non vide de lettres ou indices."
            )

        letters = []

        # Convertir les indices de 0 à 4 ou les lettres de A à E vers une même représentation.
        for label in correct:
            if type(label) is int and 0 <= label < 5:
                letter = "ABCDE"[label]
            elif (
                    isinstance(label, str) and len(label) == 1 and label.upper() in "ABCDE"
            ):
                letter = label.upper()
            else:
                raise ValueError(
                    f"Bonne réponse invalide : {label!r} (A...E ou indice 0...4 attendu)."
                )

            if letter in letters:
                raise ValueError(f"Bonne réponse dupliquée : {letter}.")

            letters.append(letter)

        # Utiliser le texte des bonnes réponses comme cible, sans ajouter d’explication inventée.
        target = ", ".join(
            self._validate_and_strip_text(answers.get(letter), f"answers[{letter}]")
            for letter in sorted(letters)
        )

        return ChatMessages.build(user, system_prompt=self.system_prompt, answer=target)

    def prepare_item(
            self, item: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Appliquer le filtre lexical propre aux questions FrenchMedMCQA."""

        return self._exclude_example_containing_terms(item)
