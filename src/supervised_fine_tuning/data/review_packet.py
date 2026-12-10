"""Préparer des brouillons relisibles depuis un lot d'annotation existant."""

import hashlib
from copy import deepcopy

from ...feature_engineering.implementations.mediqal.mediqal_feature_engineering import MediQAlConverter
from ...feature_engineering.implementations.frenchmedmcqa.french_med_mcqa_feature_engineering import FrenchMedMCQAConverter
from ...feature_engineering.annotations.annotation_identity import AnnotationIdentity
from .triage_draft import TriageDraft
from .grouped_splitter import GroupedSplitter


class ReviewPacket:
    """Ne jamais attribuer automatiquement le statut humain ok."""

    @classmethod
    def build(cls, jobs, repository, *, privacy):
        """Construire des brouillons SFT désidentifiés, au statut ia et à revoir humainement."""

        return [privacy.redact(row) for row in cls.unredacted(jobs, repository)]

    @classmethod
    def unredacted(cls, jobs, repository):
        """Assembler en mémoire les données sources ; Presidio est requis avant tout export."""

        sft = []
        converters = {"MediQAl": MediQAlConverter(), "FrenchMedMCQA": FrenchMedMCQAConverter()}

        for job in jobs:
            identity, raw = job["identite"], job["enregistrement"]

            if identity["dataset"] == "UltraMedical-Preference":
                continue

            if identity != AnnotationIdentity.from_record(identity["dataset"], identity["arborescence"], raw, occurrence=identity["occurrence"]):
                raise ValueError("Contenu du lot incohérent.")

            case = raw.get("clinical_case") or raw.get("question") or raw.get("prompt")

            # Calculer une empreinte pour identifier ce contenu.
            group = hashlib.sha256(GroupedSplitter.normalize_patient(str(case)).encode("utf-8")).hexdigest()
            parts = identity["arborescence"].replace(".", "/").split("/")
            split = next((part for part in ("test", "validation", "dev", "train") if any(p == part or p.startswith(part + "-") for p in parts)), None)
            split = "validation" if split == "dev" else split
            base = {"identity": deepcopy(identity), "group_id": group, "split": split, "statut": "ia"}
            name = identity["dataset"]

            if name == "MedQuAD":
                user, answer = raw["question"], raw["answer"]
            else:
                converted = converters[name].convert_example(raw)
                user = "\n".join(m["content"] for m in converted["prompt"] if m["role"] == "user") if converted is not None else None
                answer = "\n".join(m["content"] for m in converted["completion"]) if converted is not None else None

            qcm = name == "FrenchMedMCQA" or (name == "MediQAl" and raw.get("task") in ("QCM", "QCU"))

            if isinstance(user, str) and user.strip() and isinstance(answer, str) and answer.strip():
                sft.append(base | {"task": "medical_question", "question_type": "qcm" if qcm else "question_ouverte",
                                   "user": user, "answer": answer})

            clinical_case = raw.get("clinical_case")
            annotation = repository.lookup(identity)

            if annotation is not None and repository.state(identity) == "obsolete":
                raise ValueError("Annotation obsolète : impossible de réutiliser sa justification.")

            analysis = cls._clinical_analysis(clinical_case, user, answer, annotation)

            if analysis is not None:
                sft.append(base | analysis)

            if annotation is not None:
                draft = TriageDraft.build(annotation, clinical_case)

                if draft is not None:
                    sft.append(base | draft)

        return sft

    @staticmethod
    def _clinical_analysis(clinical_case, user, answer, annotation):
        """Reprendre la réponse au cas et la justification annotée, sans générer de raisonnement."""

        if not all(isinstance(text, str) and text.strip() for text in (clinical_case, user, answer)):
            return None

        # Garder la question : une bonne réponse QCM seule ne décrit pas tout le cas.
        response = "Réponse source : " + answer.strip()
        result = {"task": "clinical_analysis", "user": user, "answer": response,
                  "observations_verifiees": False, "justification_verifiee": False}

        if annotation is not None:
            justification = " ".join(annotation["justification"].split())

            if justification:
                result["answer"] += "\nJustification du triage (annotation FRENCH) : " + justification
                result["annotation_sha256"] = AnnotationIdentity.fingerprint(annotation)
                result["annotation_statut_source"] = annotation["statut"]

        return result
