"""Conversations ChatML et validation des masques assistant de TRL."""

import unicodedata


class ConversationData:
    """Valider le contenu avant toute tokenisation et refuser les fuites exactes."""

    @staticmethod
    def serialize_messages(messages):
        """Même format que chat_template.jinja, avec les plages à superviser."""

        texte, plages = "", []

        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError("Une conversation doit se terminer par une réponse.")

        for message in messages:
            role, contenu = message["role"], message["content"]

            if (
                role not in {"system", "user", "assistant"}
                or not isinstance(contenu, str)
                or not contenu.strip()
            ):
                raise ValueError("Message invalide.")

            if "<|" in contenu:
                raise ValueError("Marqueur spécial dans le contenu.")

            texte += f"<|im_start|>{role}\n"
            debut = len(texte)
            texte += contenu + "<|im_end|>"

            if role == "assistant":
                plages.append((debut, len(texte)))

            texte += "\n"

        return texte, plages


    @staticmethod
    def validate_assistant_mask(messages, tokenizer, max_length):
        """Contrôler le masque natif utilisé par assistant_only_loss de TRL."""

        attendu, _ = ConversationData.serialize_messages(messages)

        if tokenizer.apply_chat_template(messages, tokenize=False) != attendu:
            raise ValueError("Template incompatible avec le format du nettoyage.")

        # Mettre les messages au format de dialogue attendu par le modèle.
        enc = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True
        )

        if len(enc["input_ids"]) > max_length:
            raise ValueError(
                "Séquence trop longue : refaire la préparation, sans troncature."
            )

        masque = enc.get("assistant_masks", [])

        if len(masque) != len(enc["input_ids"]) or not any(masque[1:]):
            raise ValueError(
                "Masque assistant absent : vérifier les balises generation du template."
            )

        # La fin de tour doit être apprise, sinon la génération peut ne pas s'arrêter.
        if not any(
            m and t == tokenizer.eos_token_id for t, m in zip(enc["input_ids"], masque)
        ):
            raise ValueError("Le masque assistant ne supervise pas la fin de réponse.")

        supervised = [t for t, m in zip(enc["input_ids"], masque) if m]
        expected = "".join(
            m["content"] + tokenizer.eos_token
            for m in messages if m["role"] == "assistant"
        )
        decoded = tokenizer.decode(supervised, skip_special_tokens=False)

        # Le tokenizer Qwen normalise les accents décomposés en NFC.
        if unicodedata.normalize("NFC", decoded) != unicodedata.normalize("NFC", expected):
            raise ValueError(
                "Le masque doit superviser uniquement les réponses et chaque EOS. "
                f"Longueurs décodée/attendue : {len(decoded)}/{len(expected)}."
            )

        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=True
        )["input_ids"]

        if enc["input_ids"][:len(prefix)] != prefix:
            raise ValueError("Préfixes entraînement et génération incompatibles.")

        return enc

    @staticmethod
    def validate_split_separation(partitions):
        """Refuser un prompt identique dans plusieurs splits (hors paraphrases)."""

        vus = {}

        for split, lignes in partitions.items():
            for row in lignes:
                prompt = "\n".join(
                    m["content"] for m in row["messages"] if m["role"] != "assistant"
                )
                cle = " ".join(prompt.casefold().split())

                if cle in vus and vus[cle] != split:
                    raise ValueError(f"Prompt commun à {vus[cle]} et {split}.")

                vus[cle] = split
