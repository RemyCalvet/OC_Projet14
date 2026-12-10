"""Corpus SFT validé : conversations relues issues des trois sources SFT."""

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...common.files.file_fingerprint import FileFingerprint
from ...feature_engineering.annotations.annotation_identity import (
    AnnotationIdentity,
)
from ...feature_engineering.annotations.annotation_repository import (
    AnnotationRepository,
)
from ...feature_engineering.base.formatting.prompt_selector import (
    TRIAGE_LEVELS,
    TRIAGE_SYSTEM,
    PromptSelector,
)
from ...feature_engineering.base.processing.annotation_joiner import AnnotationJoiner
from ...feature_engineering.privacy.privacy_preparation import PrivacyPreparation
from .clinical_corpus import ClinicalData
from .conversation_data import ConversationData
from .grouped_splitter import GroupedSplitter
from .source_provenance import SourceProvenance
from .assistant_token_statistics import AssistantTokenStatistics
from .triage_response import TriageResponse
from .triage_draft import TriageDraft
from .sft_dataset_selector import SftDatasetSelector
from .stratified_sft_selector import StratifiedSftSelector
from ..configuration.sft_dataset_plan import SftDatasetPlan

Example = dict[str, Any]
Partitions = dict[str, list[Example]]


class ProjectCorpus:
    """Refuser les entrées sans revue et les fuites de groupes entre partitions.

    sft.jsonl : identity, split, group_id, task, user, answer, statut,
    observations_verifiees, niveau_urgence, justification_verifiee.
    Le texte user est préparé/relu à l'instant de triage ; jamais inféré du QCM.
    """

    NAME = "project-medical-triage"

    @classmethod
    def validate_sft_candidates(cls, root, rows, *, max_length=2048, allow_ai=False, allow_repartition=False):
        """Contrôler les candidats sélectionnés avant export, sans exiger le fichier DPO."""

        root = Path(root)
        sources = SourceProvenance.validate(root, rows, allow_repartition=allow_repartition)

        # Préparer la désidentification à partir de la configuration du projet.
        privacy = PrivacyPreparation.from_root(root)

        # Préparer l’outil de découpage du texte utilisé par le modèle.
        tokenizer = ClinicalData.create_tokenizer()

        # Ouvrir le référentiel des annotations existantes.
        repository = AnnotationRepository(root / "data/processed_annotations/annotations.jsonl")
        owners = {}

        for row in rows:
            if row.get("statut") not in (("ia", "ok") if allow_ai else ("ok",)) or row.get("split") not in ("train",
                                                                                                            "validation",
                                                                                                            "test"):
                raise ValueError("Conversation relue et partition explicite requises.")

            privacy.validate(row)
            identity = row["identity"]
            key = AnnotationIdentity.key(identity)
            user = cls.text(row, "user")
            cls._register_partition(row, key, user, row["split"], owners, sources)
            cls._prepare_sft(row, identity, user, repository, tokenizer, max_length, allow_ai=allow_ai)

        if {row["task"] for row in rows if row["split"] == "train"} != {"triage", "clinical_analysis",
                                                                        "medical_question"}:
            raise ValueError("Le train sélectionné doit conserver les trois tâches SFT.")

    @staticmethod
    def text(row: Mapping[str, Any], field: str) -> str:
        """Lire un texte obligatoire sans marqueur de contrôle ; lever ValueError sinon."""

        value = row.get(field)

        if not isinstance(value, str) or not value.strip() or "<|" in value:
            raise ValueError(f"Texte invalide : {field}")

        return value.strip()

    @classmethod
    def prepare_sft(
            cls,
            root: str | Path,
            directory: str | Path,
            *,
            max_length: int = 2048,
            seed: int = 42,
    ) -> tuple[Partitions, Example]:
        """Lire le SFT revu et retourner ses partitions et son rapport.

        Seules les trois sources SFT sont acceptées. Les sources et métadonnées du tokenizer sont lues sous root. Aucun fichier
        n’est écrit. Une revue absente, une provenance invalide, une fuite entre
        partitions ou une annotation incohérente lève ValueError ; les erreurs
        de lecture sont propagées. Presidio et le tokenizer sont requis.
        """

        directory, root = Path(directory), Path(root)

        # Préparer la désidentification à partir de la configuration du projet.
        privacy = PrivacyPreparation.from_root(root)

        # Préparer l’outil de découpage du texte utilisé par le modèle.
        tokenizer = ClinicalData.create_tokenizer()

        # Ouvrir le référentiel des annotations existantes.
        repository = AnnotationRepository(
            root / "data/processed_annotations/annotations.jsonl"
        )
        sft = {s: [] for s in ("train", "validation", "test")}
        owners, sources, counts = {}, set(), Counter()
        files = {"sft": directory / "sft.jsonl"}
        seen = set()

        # Lire les cas enregistrés au format JSONL.
        records = {
            kind: list(ClinicalData.read_jsonl(path)) for kind, path in files.items()
        }

        # Vérifier que les données correspondent à la sélection enregistrée.
        fixed_quotas = cls.validate_selection_manifest(directory, records["sft"])
        selection = directory / "selection_sft.json"

        # Transformer le texte JSON en données utilisables par le programme.
        allow_ai = fixed_quotas and json.loads(selection.read_text(encoding="utf-8")).get(
            "annotations_ia_acceptees") is True
        raw_sources = SourceProvenance.validate(
            root, [row for rows in records.values() for row in rows],
            allow_repartition=fixed_quotas and json.loads(selection.read_text(encoding="utf-8")).get(
                "repartition_stratifiee") is True,
        )

        for kind, rows in records.items():
            for row in rows:
                privacy.validate(row)
                identity = row["identity"]
                key = AnnotationIdentity.key(identity)
                signature = (kind, key, row.get("task"))

                if signature in seen:
                    raise ValueError("Exemple source dupliqué dans une tâche.")

                seen.add(signature)
                split = row["split"]

                if split not in sft or row.get("statut") not in (("ia", "ok") if allow_ai else ("ok",)):
                    raise ValueError(
                        "Partition inconnue ou exemple non vérifié humainement."
                    )

                user = cls.text(row, "user")
                cls._register_partition(
                    row, key, user, split, owners, raw_sources
                )
                sources.add(identity["dataset"])
                example = cls._prepare_sft(
                    row, identity, user, repository, tokenizer, max_length, allow_ai=allow_ai
                )
                sft[split].append(example)
                counts[f"{split}:{example['task']}:{row.get('niveau_urgence')}"] += 1

        sft, origins, token_statistics = cls._finalize_sft(
            sft, sources, tokenizer
        )
        report = cls._build_report(
            root,
            max_length,
            seed,
            sft,
            counts,
            token_statistics,
            origins,
            files,
            repository,
            privacy,
        )

        return sft, report

    @staticmethod
    def validate_selection_manifest(directory, rows):
        """Reconnaître une sélection exacte et refuser un fichier retouché après son contrôle."""

        path = directory / "selection_sft.json"

        if not path.exists():
            return False

        # Transformer le texte JSON en données utilisables par le programme.
        report = json.loads(path.read_text(encoding="utf-8"))

        if report.get("validation_technique") is not True or report.get("sft_sha256") != FileFingerprint.compute_sha256(
                directory / "sft.jsonl"):
            raise ValueError("Sélection SFT incomplète ou fichier modifié après sélection.")

        weights = report.get("priority_weights")

        if not weights:
            raise ValueError("Poids de priorités absents : régénérer le manifeste avec le pipeline actuel.")

        plan = SftDatasetPlan(report["total"], report["seed"], report["percentages"], weights)

        if report.get("stratification_approximative") is True:
            # Contrôler les exemples retenus avant de les utiliser.
            StratifiedSftSelector(plan).validate_selected(rows, drafts=report.get("annotations_ia_acceptees") is True)
        elif report.get("proportions_par_partition") is True:
            raise ValueError("Ancienne sélection à proportions exactes : régénérer avec le pipeline stratifié actuel.")
        else:
            # Contrôler les exemples retenus avant de les utiliser.
            SftDatasetSelector(plan).validate_selected(rows, drafts=report.get("annotations_ia_acceptees") is True,
                                                       allow_partial=report.get(
                                                           "selection_partielle_autorisee") is True)

        if "conversations_selectionnees" in report and len(rows) != report["conversations_selectionnees"]:
            raise ValueError("Effectif différent du manifeste de sélection.")

        return True

    @classmethod
    def _register_partition(
            cls, row, key, user, split, owners, raw_sources
    ) -> None:
        """Refuser qu’une source, un cas ou un texte patient traverse les partitions."""

        group = cls.text(row, "group_id")

        # Les mêmes sources, cas et variantes déclarées restent ensemble.
        links = (
            ("group", group),
            ("identity", key),
            ("user", GroupedSplitter.normalize_patient(user)),
        )
        case = raw_sources[key].get("clinical_case")

        if isinstance(case, str) and case.strip():
            links += (("case", GroupedSplitter.normalize_patient(case)),)

        for link in links:
            if owners.setdefault(link, split) != split:
                raise ValueError(
                    "Fuite entre partitions : groupe, source ou texte partagé."
                )

    @classmethod
    def _prepare_sft(
            cls, row, identity, user, repository, tokenizer, max_length, *, allow_ai=False
    ) -> Example:
        """Valider une conversation SFT et son annotation avant formatage."""

        task = row["task"]
        ai_row = allow_ai and row.get("statut") == "ia"

        if identity["dataset"] == "UltraMedical-Preference":
            raise ValueError("UltraMedical-Preference est réservé au DPO.")

        answer = cls.text(row, "answer")

        if task == "triage":
            if row.get("recommandation_a_completer") is True or TriageDraft.MISSING_RECOMMENDATION in answer:
                raise ValueError("La recommandation du brouillon doit être complétée avant entraînement.")

            if not ai_row and not cls._clinical_review_complete(row):
                raise ValueError("Entrée temporelle et réponse de triage à vérifier.")

            annotation = repository.lookup(identity)

            if repository.state(identity) not in (("ia", "ok") if ai_row else ("ok",)):
                raise ValueError("Annotation FRENCH humaine et à jour requise.")

            if ai_row and row.get("annotation_sha256") != AnnotationIdentity.fingerprint(annotation):
                raise ValueError("Le brouillon ne correspond plus à son annotation source.")

            level = AnnotationJoiner.PRIORITIES.get(annotation["niveau_french"])

            if row.get("niveau_urgence") != level:
                raise ValueError("Priorité incohérente avec le référentiel FRENCH.")

            if level is None:
                explicit_uncertainty = (
                        row.get("informations_insuffisantes") is True
                        and "Évaluation incertaine" in answer
                        and "?" in answer
                )

                if not explicit_uncertainty:
                    raise ValueError(
                        "Un null n'est pas automatiquement un exemple d'incertitude."
                    )

                if any(label in answer for label in TRIAGE_LEVELS):
                    raise ValueError(
                        "Ne pas forcer de priorité pour un exemple incertain."
                    )
            elif TriageResponse.parse(answer) != level:
                raise ValueError("La réponse doit contenir la priorité validée.")
        elif task not in ("medical_question", "clinical_analysis"):
            raise ValueError("Tâche SFT inconnue.")

        if task == "clinical_analysis" and not ai_row and not cls._clinical_review_complete(row):
            raise ValueError(
                "Les observations et le raisonnement de l'analyse clinique doivent être revus."
            )

        # Choisir les consignes correspondant à la tâche demandée.
        messages = [
            {"role": "system", "content": PromptSelector.for_task(task).strip()},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]

        # Vérifier que seules les réponses attendues servent au calcul de la perte.
        ConversationData.validate_assistant_mask(messages, tokenizer, max_length)

        return {"messages": messages, "task": task}

    @staticmethod
    def _clinical_review_complete(row: Mapping[str, Any]) -> bool:
        """Exiger les deux validations humaines, sans accepter de valeur équivalente à True."""

        return (
                row.get("observations_verifiees") is True
                and row.get("justification_verifiee") is True
        )

    @classmethod
    def _finalize_sft(cls, sft, sources, tokenizer):
        """Contrôler la couverture puis suréchantillonner uniquement le train."""

        required_sources = set(AnnotationIdentity.ID_FIELDS) - {"UltraMedical-Preference"}

        if sources != required_sources:
            raise ValueError("Les trois corpus SFT doivent être représentés.")

        if not all(sft.values()):
            raise ValueError("Partitions SFT vides.")

        required_tasks = {"triage", "medical_question", "clinical_analysis"}

        if {row["task"] for row in sft["train"]} != required_tasks:
            raise ValueError(
                "Le train SFT doit couvrir triage, medical_question et clinical_analysis."
            )

        # Vérifier que les mêmes cas ne passent pas d’une partition à une autre.
        ConversationData.validate_split_separation(sft)

        # Mesurer la supervision sans modifier la sélection ni la répartition des tâches.
        token_statistics = AssistantTokenStatistics.measure(sft["train"], tokenizer)
        origins = {split: [row["task"] for row in rows] for split, rows in sft.items()}

        # Ne transmettre à l'entraîneur que les messages, dans leur ordre d'origine.
        sft = {
            split: [{"messages": row["messages"]} for row in rows]
            for split, rows in sft.items()
        }

        return sft, origins, token_statistics

    @classmethod
    def _build_report(
            cls,
            root,
            max_length,
            seed,
            sft,
            counts,
            token_statistics,
            origins,
            files,
            repository,
            privacy,
    ) -> Example:
        """Décrire les volumes et empreintes sans écrire les corpus ni les annotations."""

        tokenizer_metadata = root / "data/tokenizer/qwen3-base.metadata.json"

        # Calculer une empreinte pour pouvoir détecter une modification du fichier.
        return {
            "corpus": cls.NAME,
            "root": str(root.resolve()),
            "max_length": max_length,
            "system_prompt": TRIAGE_SYSTEM.strip(),
            "seed": seed,
            "sft": {split: len(rows) for split, rows in sft.items()},
            "repartition": dict(counts),
            # Cette clé est conservée pour la compatibilité des manifestes enregistrés.
            "echantillonnage": token_statistics,
            "origines_sft": origins,
            "taches_par_partition": {split: dict(Counter(tasks)) for split, tasks in origins.items()},
            "partitionnement": {
                "methode": "partitions_revues_groupes_sources_textes",
                "seed": seed,
            },
            "fichiers": {
                kind: {
                    "path": str(path),
                    "sha256": FileFingerprint.compute_sha256(path),
                }
                for kind, path in files.items()
            },
            "annotations_sha256": FileFingerprint.compute_sha256(repository.path),
            "presidio_configuration_sha256": privacy.config_hash,
            "tokenizer": json.loads(tokenizer_metadata.read_text(encoding="utf-8")),
        }
