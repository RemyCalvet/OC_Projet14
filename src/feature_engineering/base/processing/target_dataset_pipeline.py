"""Transformation des corpus vers le dataset cible, annotations existantes en lecture seule."""

from collections import Counter
from pathlib import Path

from ...annotations.annotation_identity import AnnotationIdentity
from ...annotations.annotation_repository import AnnotationRepository
from ...annotations.annotation_sources import AnnotationSources
from ...annotations.source_identity_audit import SourceIdentityAudit
from ..datasets.dataset_writer import DatasetWriter
from ...privacy.privacy_preparation import PrivacyPreparation
from ....common.files.file_fingerprint import FileFingerprint
from ....supervised_fine_tuning.data.grouped_splitter import GroupedSplitter
from ....common.partitioning.partition_priority import PartitionPriority
from ....supervised_fine_tuning.data.review_packet import ReviewPacket
from ....supervised_fine_tuning.data.sft_dataset_selector import SftDatasetSelector
from ....supervised_fine_tuning.data.stratified_sft_selector import StratifiedSftSelector
from ....supervised_fine_tuning.data.clinical_corpus import ClinicalData
from ....supervised_fine_tuning.data.project_corpus import ProjectCorpus


class TargetDatasetPipeline:
    """Appliquer les quotas aux brouillons, désidentifier et exposer ce qui reste à revoir.

    Les sources sont relues directement : la création SFT ne dépend pas de la
    liste historique des lots d'annotation. UltraMedical reste réservé au DPO.
    Ce parcours n'appelle pas Ollama et ne modifie aucun référentiel d'annotation.
    """

    def __init__(self, root, plan):
        self.root = Path(root).resolve()
        self.plan = plan

    def inspect(self):
        """Vérifier l'audit existant et décrire les entrées sans lancer de transformation."""

        # Préparer le contrôle de l’identité et du contenu des fichiers sources.
        audit = SourceIdentityAudit(AnnotationSources.create(self.root / "data/datasets"))
        report = audit.verify(self.root / "data/processed_annotations/audit_sources.json")

        # Ouvrir le référentiel des annotations existantes.
        repository = AnnotationRepository(self.root / "data/processed_annotations/annotations.jsonl")
        imported = Counter(record["dataset"] for record in repository.records.values())
        datasets = {}

        for source in report["fichiers"]:
            name = source["dataset"]

            if name == "UltraMedical-Preference":
                continue

            item = datasets.setdefault(name, {"dataset": name, "enregistrements": 0,
                                              "annotations_importees": imported[name], "destination": "SFT"})
            item["enregistrements"] += source["enregistrements"]

        return {"plan": self.plan.describe(), "sources": list(datasets.values()),
                "annotation_ia_executee": False, "annotations_modifiees": False}

    def select_reviewed(self, reviewed, output, *, max_length=2048, from_drafts=False, allow_partial=False):
        """Sélectionner et valider le SFT final avec les mêmes règles depuis le notebook ou le CLI."""

        reviewed, output = Path(reviewed), Path(output)

        # Protéger les fichiers déjà présents pour ne pas écraser une revue existante.
        if output.exists() and not (allow_partial and output.is_dir() and
                                    all(path.name == "selection_sft.json" for path in output.iterdir())):
            raise FileExistsError("Choisir une nouvelle sortie pour conserver les revues.")

        # Vérifier que la sortie ne risque pas d’écraser un fichier source.
        SourceIdentityAudit(AnnotationSources.create(self.root / "data/datasets")).require_external(output)

        # Préparer une sélection qui répartit les catégories entre les partitions.
        selector = StratifiedSftSelector(self.plan)
        selected, report = selector.select(ClinicalData.read_jsonl(reviewed), drafts=from_drafts)

        report["annotations_ia_acceptees"] = from_drafts
        report.update(selection_partielle_autorisee=allow_partial, conversations_selectionnees=len(selected))

        # Créer le dossier de sortie s’il n’existe pas encore.
        output.mkdir(parents=True, exist_ok=True)

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([report], output / "selection_sft.json")

        # Conserver le bilan mais ne pas créer un dataset vide présenté comme prêt à entraîner.
        if not selected:
            print("Sélection incomplète : aucun sft.jsonl final créé. Consulter selection_sft.json.")

            return report

        if from_drafts:
            # Reprendre aussi les anciens brouillons produits avec un seul passage Presidio.
            privacy = PrivacyPreparation.from_root(self.root)
            before_redaction = selected

            # Masquer les données personnelles avant de conserver ou d’utiliser le texte.
            selected = [privacy.redact(row, language=row.get("desidentification", {}).get("langue"))
                        if row.get("statut") == "ia" else row for row in selected]
            report["presidio"] = PrivacyPreparation.summarize(before_redaction, selected)

            # Refaire le regroupement stratifié si le masquage rapproche des conversations.
            selected, updated = selector.select(selected, drafts=True)

            report.update(updated, conversations_selectionnees=len(selected))

        ProjectCorpus.validate_sft_candidates(self.root, selected, max_length=max_length, allow_ai=from_drafts,
                                              allow_repartition=report.get("repartition_stratifiee") is True)

        if "presidio" in report:
            report["presidio"].update(conversations_controlees=len(selected), controle_export="réussi")

        destination = output / "sft.jsonl"

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl(selected, destination)

        # Calculer une empreinte pour pouvoir détecter une modification du fichier.
        report.update(sft_sha256=FileFingerprint.compute_sha256(destination), validation_technique=True)

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([report], output / "selection_sft.json")

        return report

    def build_training_dataset(self, reviewed, output, *, max_length=2048, from_drafts=False):
        """Sélectionner les quotas puis publier le SFT, directement depuis les brouillons si demandé.

        Une entrée manquante, vide ou une validation échouée interrompt l'export.
        Les quotas sont des objectifs : leur déficit reste indiqué dans le bilan.
        """

        if not Path(reviewed).is_file():
            raise FileNotFoundError(
                f"Vivier SFT relu absent ou fichier de brouillons absent : {reviewed}. "
                "Préparer les brouillons à l'étape 2 ou corriger le chemin d'entrée.")

        selection = self.select_reviewed(reviewed, output, max_length=max_length, from_drafts=from_drafts,
                                         allow_partial=True)

        if not selection["conversations_selectionnees"]:
            raise ValueError("Quotas SFT incomplets : consulter selection_sft.json ; aucun dataset prêt à entraîner.")

        report = self.finalize_target(output, max_length=max_length)
        report.update(conversations_disponibles=selection["conversations_selectionnees"],
                      conversations_cibles=self.plan.total, quotas_atteints=selection["complet"],
                      manquants=selection["manquants"])
        report["presidio"] = selection.get("presidio", {})
        report["repartition_par_partition"] = selection.get("partitions", {})
        report["proportions_par_partition"] = selection.get("proportions_par_partition", False)
        report["repartition_stratifiee"] = selection.get("repartition_stratifiee", False)
        report["ratios_partitions"] = selection.get("ratios_partitions", {})
        report["stratification_approximative"] = selection.get("stratification_approximative", False)
        report["preference_reponses_courtes"] = selection.get("preference_reponses_courtes", {})

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([report], Path(output) / "bilan_dataset_cible.json")

        return report

    def finalize_target(self, directory, *, max_length=2048):
        """Contrôler le SFT seul et exporter ses partitions conversationnelles validées."""

        directory = Path(directory).resolve()
        outputs = [directory / f"sft_{split}.jsonl" for split in ("train", "validation", "test")]
        report_path = directory / "bilan_dataset_cible.json"

        if any(path.exists() for path in [*outputs, report_path]):
            raise FileExistsError("La cible est déjà finalisée ; choisir une nouvelle sélection.")

        # Préparer le contrôle de l’identité et du contenu des fichiers sources.
        audit = SourceIdentityAudit(AnnotationSources.create(self.root / "data/datasets"))

        # Vérifier que la sortie ne risque pas d’écraser un fichier source.
        audit.require_external(directory)

        # Le manifeste fige le quota exact et interdit le suréchantillonnage historique.
        rows = list(ClinicalData.read_jsonl(directory / "sft.jsonl"))

        if not ProjectCorpus.validate_selection_manifest(directory, rows):
            raise ValueError("Manifeste selection_sft.json validé requis pour finaliser la cible.")

        # Préparer les conversations et vérifier leur répartition pour l’entraînement SFT.
        conversations, report = ProjectCorpus.prepare_sft(
            self.root, directory, max_length=max_length, seed=self.plan.seed)
        exports = {}

        # Exporter séparément les données d’entraînement, de validation et de test.
        for split, path in zip(("train", "validation", "test"), outputs):
            # Enregistrer les exemples au format JSONL : un exemple par ligne.
            DatasetWriter.write_converted_examples_to_jsonl(conversations[split], path)

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            exports[split] = {"path": str(path), "sha256": FileFingerprint.compute_sha256(path)}

        report.update(pret_entrainement=True, etape="sft_finalise", exports_conversations=exports)

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([report], report_path)

        return report

    def _collect(self, repository, audit):
        """Assembler les questions, analyses et triages avec la même logique que draft."""

        path = self.root / "data/processed_annotations/audit_sources.json"
        audit.verify(path)

        # Assembler les conversations à partir des sources et des annotations existantes.
        candidates = ReviewPacket.unredacted(self._jobs(audit), repository)
        audit.verify(path)

        return candidates

    @staticmethod
    def _jobs(audit):
        """Lire les sources par lots, avec les mêmes identités que le référentiel."""

        for name, dataset, source, _ in audit.files():
            if name == "UltraMedical-Preference":
                continue

            for _, raw, identity in AnnotationIdentity.iterate_records(name, dataset, source):
                yield {"identite": identity, "enregistrement": raw}

    @classmethod
    def _without_partition_conflicts(cls, rows):
        """Conserver chaque groupe dans sa partition prioritaire : test, validation, train."""

        kept = []

        # Un lien indirect entre deux cas suffit pour protéger leur partition commune.
        for group in GroupedSplitter.connected_groups(rows, GroupedSplitter.conversation_keys):
            # En cas de conflit, protéger d’abord le test, puis la validation, avant l’entraînement.
            preferred = PartitionPriority.preferred(row["split"] for row in group)
            kept.extend(row for row in group if row["split"] == preferred)

        return kept

    def build_drafts(self, output):
        """Remplacer les brouillons et leur bilan après préparation, sans toucher aux autres fichiers."""

        output = Path(output).resolve()

        # Préparer le contrôle de l’identité et du contenu des fichiers sources.
        audit = SourceIdentityAudit(AnnotationSources.create(self.root / "data/datasets"))

        # Vérifier que la sortie ne risque pas d’écraser un fichier source.
        audit.require_external(output)

        # Ouvrir le référentiel des annotations existantes.
        repository = AnnotationRepository(self.root / "data/processed_annotations/annotations.jsonl")
        print("Préparation SFT : lecture des sources et réutilisation des annotations…", flush=True)
        candidates = self._collect(repository, audit)
        clean = self._without_partition_conflicts(candidates)

        # Préparer la sélection des exemples selon les quotas du projet.
        selector = SftDatasetSelector(self.plan)
        selected, initial = selector.select(clean, drafts=True)

        # Préparer la désidentification à partir de la configuration du projet.
        privacy = PrivacyPreparation.from_root(self.root)
        print(f"Désidentification de {len(selected)} brouillons sélectionnés…", flush=True)

        # Masquer les données personnelles avant de conserver ou d’utiliser le texte.
        redacted = [privacy.redact(row) for row in selected]
        presidio_report = PrivacyPreparation.summarize(selected, redacted)

        # Le masquage peut rendre identiques deux conversations : contrôler à nouveau.
        redacted_clean = self._without_partition_conflicts(redacted)
        final_rows, report = selector.select(redacted_clean, drafts=True)
        report.update(etape="brouillons_a_revoir", pret_entrainement=False,
                      presidio=presidio_report,
                      disponibles_avant_presidio=initial["disponibles"],
                      exclus_conflits_partition=len(candidates) - len(clean),
                      politique_partitions="test > validation > train ; partitions sources conservées",
                      exclus_conflits_apres_presidio=len(redacted) - len(redacted_clean),
                      brouillons=len(final_rows),
                      taches_exportees=dict(Counter(row["task"] for row in final_rows)),
                      recommandations_a_completer=sum(
                          row.get("recommandation_a_completer") is True for row in final_rows),
                      analyses_a_rediger=sum(
                          row["task"] == "clinical_analysis" and not row["answer"].strip() for row in final_rows))

        # Créer le dossier de sortie s’il n’existe pas encore.
        output.mkdir(parents=True, exist_ok=True)

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl(final_rows, output / "sft_brouillons.jsonl")
        DatasetWriter.write_converted_examples_to_jsonl([report], output / "preparation_sft.json")
        print(f"Brouillons SFT : {output / 'sft_brouillons.jsonl'}", flush=True)
        print("Réponses sources et justifications reprises. Vérifier les conversations avant validation.", flush=True)

        return report
