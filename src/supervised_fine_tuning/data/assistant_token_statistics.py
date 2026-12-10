"""Mesure de la supervision assistant après sélection des conversations de train."""

from collections import Counter


class AssistantTokenStatistics:
    """Décrire les tokens par tâche sans sélectionner, copier ou modifier les exemples."""

    @staticmethod
    def measure(rows, tokenizer):
        """Compter les tokens de la réponse finale et son marqueur de fin de tour.

        Les clés avant/après et copies_triage restent dans le bilan pour conserver
        le format des manifestes existants. Elles décrivent l'absence de répétition,
        sans effectuer d'échantillonnage ni appliquer de quotas.
        """

        tokens = Counter()

        for row in rows:
            tokens[row["task"]] += len(
                tokenizer.encode(row["messages"][-1]["content"], add_special_tokens=False)
            ) + 1

        # Conserver les clés du rapport, sans dupliquer les conversations en mémoire.
        return {
            "methode": "quotas_fixes_sans_repetition",
            "copies_triage": 1,
            "tokens_assistant_avant": dict(tokens),
            "tokens_assistant_apres": dict(tokens),
            "precision": "Les proportions portent sur les conversations, pas sur les tokens ni les gradients.",
        }
