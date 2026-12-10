"""Génération commune aux démonstrations et au service d'inférence HTTP."""

from .generation_result import GenerationResult
from .input_too_long_error import InputTooLongError
from .chat_messages import ChatMessages
from dataclasses import replace


class ChatGenerator:
    """Appliquer le template une seule fois et décoder uniquement les nouveaux tokens.

    La sélection de l'adaptateur et la synchronisation appartiennent à l'appelant.
    Aucun texte n'est tronqué. La capture optionnelle de l'entrée est retournée
    à l'appelant, qui décide de sa journalisation.
    """

    @classmethod
    def generate(
            cls,
            model,
            tokenizer,
            question: str,
            *,
            system_prompt: str | None = None,
            max_new_tokens: int = 512,
            format_chat: bool = True,
            max_input_tokens: int | None = None,
            capture_input: bool = False,
    ) -> GenerationResult:
        """Préparer le prompt, vérifier son budget, générer puis décoder la réponse.

        Le modèle et le tokenizer sont fournis par l'appelant : cette méthode ne
        télécharge aucun poids et ne sélectionne pas elle-même d'adaptateur.
        Un dépassement de budget lève InputTooLongError avant la génération.
        """

        import torch

        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens doit être un entier positif.")

        inputs = cls._tokenize(tokenizer, question, system_prompt, format_chat)
        input_tokens = inputs["input_ids"].shape[1]

        # Vérifier que la question et la réponse demandée tiennent dans la capacité du modèle.
        cls._validate_budget(model, input_tokens, max_new_tokens, max_input_tokens)
        eos = cls._end_token(tokenizer, format_chat)
        options = dict(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1,
                       eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
        captured = None

        # Conserver l’entrée exacte du modèle seulement lorsque l’appelant demande cette trace.
        if capture_input:
            messages = ChatMessages.build(question, system_prompt=system_prompt) if format_chat else []

            config = getattr(model, 'generation_config', None)
            captured = {
                'messages': messages, 'format_chat': format_chat,
                'rendered_prompt': tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=False),
                'model_inputs': {key: value.detach().cpu().tolist() for key, value in inputs.items()},
                'generation_kwargs': options,
                'generation_config': config.to_dict() if config is not None else None,
            }

        # Placer les données sur le même processeur ou GPU que le modèle.
        inputs = inputs.to(model.device)

        # Le calcul des gradients est inutile pendant une simple prédiction.
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                **options,
            )

        # generate renvoie aussi le prompt : retirer ses tokens avant décodage.
        result = cls._result(tokenizer, output[0, input_tokens:], input_tokens, max_new_tokens, eos)

        # Rattacher la trace à la génération sans modifier les compteurs retournés.
        return replace(result, inference_input=captured)

    @staticmethod
    def _tokenize(tokenizer, question, system_prompt, format_chat):
        """Appliquer une seule fois le template, ou tokeniser le texte brut."""

        if format_chat:
            messages = ChatMessages.build(question, system_prompt=system_prompt)

            # Mettre les messages au format de dialogue attendu par le modèle.
            return tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )

        # Transformer le texte en tokens pour le modèle.
        return tokenizer(question, add_special_tokens=False, return_tensors="pt")

    @staticmethod
    def _validate_budget(model, input_tokens, max_new_tokens, max_input_tokens):
        """Réserver la place de la réponse ; ne jamais tronquer les observations."""

        if max_input_tokens is not None and input_tokens > max_input_tokens:
            raise InputTooLongError(
                f"Le prompt contient {input_tokens} tokens ; la limite est {max_input_tokens}."
            )

        context = getattr(
            getattr(model, "config", None), "max_position_embeddings", None
        )

        if isinstance(context, int) and input_tokens + max_new_tokens > context:
            raise InputTooLongError(
                "Le prompt et la réponse demandée dépassent le contexte du modèle."
            )

    @staticmethod
    def _end_token(tokenizer, format_chat):
        """Distinguer la fin de tour du dialogue de la fin du texte brut."""

        return (
            tokenizer.eos_token_id
            if format_chat
            else tokenizer.convert_tokens_to_ids("<|endoftext|>")
        )

    @staticmethod
    def _result(tokenizer, generated, input_tokens, max_new_tokens, eos):
        """Décoder les nouveaux tokens et distinguer une fin normale du plafond."""

        ended = bool(len(generated)) and int(generated[-1]) == eos

        return GenerationResult(
            answer=tokenizer.decode(generated, skip_special_tokens=True),
            input_tokens=input_tokens,
            generated_tokens=len(generated),
            limit_reached=len(generated) >= max_new_tokens and not ended,
        )
