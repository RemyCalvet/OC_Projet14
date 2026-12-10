"""Dialogue texte et JSON avec l'API HTTP Ollama, sans dépendance supplémentaire."""

import json
from collections.abc import Sequence
from copy import deepcopy
from http.client import HTTPException
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .ollama_error import OllamaError
from .ollama_response import OllamaResponse
from .ollama_settings import OllamaSettings


class OllamaClient:
    """Appeler /api/chat explicitement, sans journaliser les contenus médicaux.

    Chaque appel est indépendant : l'appelant fournit l'historique souhaité.
    Le client n'écrit aucun fichier, ne télécharge pas de modèle et ne réessaie
    pas silencieusement une requête. Les options de contexte sont transmises au
    serveur ; elles ne constituent pas un contrôle local du nombre de tokens.
    Le serveur doit accepter truncate=false et shift=false : lui seul connaît
    le tokenizer et le template du modèle réellement chargé.
    """

    def __init__(self, settings: OllamaSettings | None = None) -> None:
        self.settings = settings if settings is not None else OllamaSettings()

    def ask(self, text: str, *, system: str | None = None) -> OllamaResponse:
        """Interroger le modèle sans historique ; retourner une réponse complète."""

        return self.chat(self._messages(text, system))

    def model_digest(self) -> str:
        """Identifier les poids locaux, sans télécharger ni charger le modèle."""

        request = Request(self.settings.base_url.rstrip("/") + "/api/tags")

        try:
            # Envoyer la requête HTTP et lire la réponse du service.
            with urlopen(request, timeout=self.settings.timeout) as response:
                # Lire les données JSON du fichier ouvert.
                result = json.load(response)
        except HTTPError as error:
            error.close()

            raise OllamaError("Impossible de lire les modèles locaux Ollama.") from None
        except (URLError, OSError, HTTPException, ValueError):
            raise OllamaError("Impossible de lire les modèles locaux Ollama.") from None

        name = self.settings.model.strip()

        if not isinstance(result, dict) or not isinstance(result.get("models"), list):
            raise OllamaError("Liste des modèles Ollama invalide.")

        for model in result["models"]:
            if isinstance(model, dict) and model.get("name") in (name, name + ":latest"):
                digest = model.get("digest")

                if isinstance(digest, str) and digest:
                    return digest

        raise OllamaError("Modèle local absent ou empreinte indisponible.")

    def ask_json(
        self,
        text: str,
        *,
        schema: dict[str, Any] | None = None,
        system: str | None = None,
    ) -> dict[str, Any]:
        """Demander un objet JSON, éventuellement contraint par un schéma côté Ollama.

        Vérifier localement la syntaxe et le type objet. Le contrat métier doit
        ensuite être validé par l'appelant (par exemple AnnotationRecord.validate).
        Un JSON invalide ou une réponse interrompue lève OllamaError, jamais null.
        """

        messages = self._messages(text, system)
        response = self.chat(
            messages, response_format=schema if schema is not None else "json"
        )

        try:
            # Transformer le texte JSON en données utilisables par le programme.
            result = json.loads(response.content)
        except json.JSONDecodeError:
            raise OllamaError("La réponse Ollama n'est pas un JSON valide.", retryable=True) from None

        if not isinstance(result, dict):
            raise OllamaError("Un objet JSON était attendu dans la réponse Ollama.")

        return result

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        response_format: dict[str, Any] | Literal["json"] | None = None,
    ) -> OllamaResponse:
        """Envoyer un historique texte ; refuser erreurs et réponses tronquées.

        Les rôles system/user/assistant sont acceptés. Une entrée incorrecte
        lève ValueError avant l'appel réseau. Les erreurs HTTP, de connexion,
        de délai et de protocole sont exposées via OllamaError.
        """

        self._validate_messages(messages)

        if (
            response_format is not None
            and response_format != "json"
            and not isinstance(response_format, dict)
        ):
            raise ValueError("Le format doit être json ou un schéma JSON.")

        payload = {
            "model": self.settings.model.strip(),
            "messages": deepcopy(list(messages)),
            "stream": False,
            # Le comptage appartient au tokenizer du modèle Ollama. Refuser
            # un dépassement plutôt que couper la grille, le cas ou l'historique.
            "truncate": False,
            "shift": False,
            "think": self.settings.think,
            "keep_alive": self.settings.keep_alive,
            "options": {
                "num_ctx": self.settings.context_length,
                "num_predict": self.settings.max_new_tokens,
            },
        }

        if response_format is not None:
            payload["format"] = response_format

        result = self._post(payload)

        return self._parse_response(result)

    @staticmethod
    def _messages(text: str, system: str | None) -> list[dict[str, str]]:
        messages = []

        if system is not None:
            messages.append({"role": "system", "content": system})

        messages.append({"role": "user", "content": text})

        return messages

    @staticmethod
    def _validate_messages(messages: Sequence[dict[str, str]]) -> None:
        if not isinstance(messages, (list, tuple)) or not messages:
            raise ValueError("Un historique texte non vide est requis.")

        for message in messages:
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or not isinstance(message["content"], str)
                or not message["content"].strip()
            ):
                raise ValueError(
                    "Message Ollama invalide : rôle ou contenu texte incorrect."
                )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Convertir les données en texte JSON pour les conserver ou les transmettre.
        request = Request(
            self.settings.base_url.rstrip("/") + "/api/chat",
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            # Envoyer la requête HTTP et lire la réponse du service.
            with urlopen(request, timeout=self.settings.timeout) as response:
                # Lire les données JSON du fichier ouvert.
                result = json.load(response)
        except HTTPError as error:
            raise self._http_error(error) from None
        except URLError, OSError, HTTPException:
            raise OllamaError(
                "Serveur Ollama inaccessible ou délai de réponse dépassé.", retryable=True,
            ) from None
        except ValueError, UnicodeError:
            raise OllamaError(
                "Le serveur Ollama a renvoyé une réponse JSON illisible.", retryable=True,
            ) from None

        if not isinstance(result, dict):
            raise OllamaError("Réponse de protocole Ollama invalide.")

        return result

    def _http_error(self, error: HTTPError) -> OllamaError:
        """Distinguer un vrai dépassement de contexte sans exposer le corps du serveur."""

        status = error.code

        try:
            # Transformer le texte JSON en données utilisables par le programme.
            body = json.loads(error.read(8192))
            detail = body.get("error", "") if isinstance(body, dict) else ""
        except (ValueError, TypeError, OSError, HTTPException):
            detail = ""
        finally:
            error.close()

        if isinstance(detail, str) and "context" in detail.lower() and any(
            marker in detail.lower() for marker in ("exceed", "too long", "full", "limit")
        ):
            return OllamaError(
                f"Contexte Ollama insuffisant ({self.settings.context_length} tokens configurés). "
                "Le serveur a refusé le dépassement ; aucune réponse tronquée n'est importée. "
                "Augmenter ANNOTATION_CONTEXT_LENGTH ou --context avant de reprendre. "
                "Si le lot contient déjà des réponses, son contrôle de provenance reste applicable."
            )

        return OllamaError(
            f"Ollama a refusé la requête HTTP ({status}). Vérifier le modèle et les paramètres.",
            retryable=status == 429 or 500 <= status < 600,
        )

    @staticmethod
    def _parse_response(result: dict[str, Any]) -> OllamaResponse:
        if "error" in result:
            raise OllamaError("Ollama a signalé une erreur de génération.")

        if result.get("done") is not True or result.get("done_reason") != "stop":
            # Ne jamais inclure le contenu du modèle ni un motif arbitraire dans les logs.
            reason = result.get("done_reason")
            reason = reason if reason in ("stop", "length", "load", "unload") else "absent ou inconnu"
            count = result.get("eval_count")
            tokens = f", {count} tokens générés" if type(count) is int and count >= 0 else ""
            hint = " Limite de génération atteinte." if reason == "length" else ""

            raise OllamaError(
                f"Réponse Ollama incomplète ou interrompue (motif={reason}{tokens}).{hint} Aucun résultat importé.",
                retryable=True,
            )

        message = result.get("message")

        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
            or message.get("tool_calls")
        ):
            raise OllamaError("Réponse assistant textuelle complète attendue.")

        model = result.get("model")

        if not isinstance(model, str) or not model.strip():
            raise OllamaError("La réponse ne précise pas le modèle utilisé.")

        for field in ("prompt_eval_count", "eval_count", "total_duration"):
            value = result.get(field)

            if value is not None and (type(value) is not int or value < 0):
                raise OllamaError("Compteurs Ollama invalides.")

        return OllamaResponse(
            content=message["content"],
            model=model,
            prompt_tokens=result.get("prompt_eval_count"),
            generated_tokens=result.get("eval_count"),
            total_duration_ns=result.get("total_duration"),
        )
