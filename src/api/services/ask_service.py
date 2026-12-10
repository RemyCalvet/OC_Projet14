"""Cas d'usage d'inférence indépendant de FastAPI et de PyTorch."""

import time
import json
from uuid import uuid4

from ...tracabilite.journal import AuditJournal, digest
from ...tracabilite.provenance import source_fingerprint
from ...feature_engineering.base.formatting.prompt_selector import PromptSelector
from ...supervised_fine_tuning.data.clinical_corpus import CHAT_TEMPLATE
from ..configuration.api_settings import ApiSettings
from ..inference.base.inference_backend import InferenceBackend
from ..schemas.ask_request import AskRequest
from ..schemas.ask_response import AskResponse


class AskService:
    """Déléguer l'inférence puis présenter le résultat selon le contrat public."""

    def __init__(self, backend: InferenceBackend, journal: AuditJournal, settings: ApiSettings):
        self.backend = backend
        self.journal = journal
        self.settings = settings

        # Identifier précisément le code source utilisé grâce à son empreinte.
        self.source_sha256 = source_fingerprint(settings.root)

    def ask(self, payload: AskRequest, request_id: str | None = None) -> AskResponse:
        """Identifier la politique réellement utilisée, y compris les runs en mode essai."""

        # Donner un identifiant à la requête pour relier ses événements dans les journaux.
        request_id = request_id or str(uuid4())

        # Utiliser l’horloge de mesure pour calculer la durée du traitement.
        started = time.perf_counter()

        # Protéger le contenu avant de l’ajouter au journal d’audit.
        self.journal.append(
            request_id, "started", actor="anonymous", version=payload.version.value,
            task=payload.task, max_new_tokens=payload.max_new_tokens,
            max_input_tokens=self.settings.max_input_tokens,
            application_revision=self.settings.application_revision,
            application_source_sha256=self.source_sha256,
            question=self.journal.protect(payload.question),
        )

        try:
            # Produire la réponse et récupérer l’identité des modèles et des entrées réellement utilisés.
            response, provenance = self._generate(payload)

        # Journaliser l’échec avant de transmettre l’erreur au traitement appelant.
        except BaseException as error:
            # Conserver le type d’erreur et le temps écoulé sans exposer de contenu privé.
            self.journal.append(request_id, "failed", error_type=type(error).__name__,
                                duration_seconds=time.perf_counter() - started)

            raise

        # Mesurer le service jusqu'à la réponse préparée. Le client mesure en plus
        # le transport HTTP et la réception complète, avec sa propre horloge.
        duration = time.perf_counter() - started

        # Protéger le contenu avant de l’ajouter au journal d’audit.
        self.journal.append(
            request_id, "completed", duration_seconds=duration,
            inference_input=provenance.pop('inference_input'),
            answer=self.journal.protect(response.answer),
            result=response.model_dump(mode="json", exclude={"answer", "request_id", "duration_seconds"}),
            provenance=provenance,
        )

        return response.model_copy(update={"request_id": request_id, "duration_seconds": duration, "task": payload.task})

    def _generate(self, payload):
        """Tracer l'entrée capturée par le générateur et la provenance des poids."""

        if payload.task == "triage":
            result = self.backend.generate(payload.question, payload.version, payload.max_new_tokens)
        else:
            result = self.backend.generate(payload.question, payload.version, payload.max_new_tokens, task=payload.task)

        # Choisir les consignes correspondant à la tâche demandée.
        base_prompt = result.artifact.system_prompt if payload.task == "triage" else PromptSelector.for_task(payload.task).strip()
        prompt = result.effective_system_prompt if result.effective_system_prompt is not None else base_prompt
        captured = result.generation.inference_input

        # Convertir les données en texte JSON pour les conserver ou les transmettre.
        serialized = json.dumps(captured, ensure_ascii=False, sort_keys=True, default=str) if captured is not None else None

        # Conserver les empreintes des fichiers et des consignes pour pouvoir expliquer comment la réponse a été obtenue.
        provenance = {
            "adapter_files": result.artifact.file_hashes,
            "system_prompt_sha256": digest(prompt),
            "base_system_prompt_sha256": digest(base_prompt),
            "inference_input": self.journal.protect(serialized, retain=True) if serialized is not None else None,
            "training_system_prompt_sha256": digest(result.artifact.system_prompt),
            "chat_template_sha256": digest(CHAT_TEMPLATE),
            "do_sample": False, "repetition_penalty": 1.1,
        }

        # Préparer les champs publics de la réponse HTTP.
        response = AskResponse(
            version=result.artifact.version,
            answer=result.generation.answer,
            model_id=result.artifact.model_id,
            revision=result.artifact.revision,
            run_id=result.artifact.run_id,
            trial_mode=result.artifact.trial_mode,
            inference_input_sha256=digest(serialized) if serialized is not None else None,
            system_prompt_sha256=digest(prompt),
            input_tokens=result.generation.input_tokens,
            generated_tokens=result.generation.generated_tokens,
            limit_reached=result.generation.limit_reached,
            task=payload.task,
        )

        return response, provenance
