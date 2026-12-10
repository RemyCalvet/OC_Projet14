"""Construction du dialogue partagé entre conversion et inférence."""


class ChatMessages:
    """Créer les messages sans appliquer de template ni transformer leur texte."""

    @staticmethod
    def build(question, *, system_prompt=None, answer=None):
        """Conserver la consigne optionnelle, puis la question et la réponse éventuelle."""

        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": question})

        if answer is not None:
            messages.append({"role": "assistant", "content": answer})

        return messages
