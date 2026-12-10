"""Lecture des exports UltraMedical originaux, sans annotation ni tokenisation."""

import json
from pathlib import Path

from ...common.files.file_fingerprint import FileFingerprint
from ...feature_engineering.base.processing.dpo_dataset_pipeline import DpoDatasetPipeline
from .clinical_corpus import ClinicalData
from ...feature_engineering.privacy.dpo_privacy_preparation import DpoPrivacyPreparation
from ...common.files.process_file_lock import ProcessFileLock
from ...feature_engineering.base.processing.dpo_partition_guard import DpoPartitionGuard


class DpoCorpus:
    """Vérifier les exports figés avant de charger les poids."""

    @staticmethod
    def load(directory):
        """Contrôler les empreintes et retourner les trois partitions complètes."""

        directory = Path(directory)

        # Empêcher deux processus de modifier ces fichiers en même temps.
        with ProcessFileLock(directory / '.dpo.lock'):
            return DpoCorpus._load(directory)

    @staticmethod
    def _load(directory):
        """Lire les partitions pendant que le verrou empêche leur remplacement."""

        directory = Path(directory)

        # Transformer le texte JSON en données utilisables par le programme.
        report = json.loads((directory / "preparation_dpo.json").read_text(encoding="utf-8"))

        if report.get("mode") != DpoDatasetPipeline.MODE:
            raise ValueError(
                "Régénérer le DPO depuis UltraMedical-Preference avec Presidio et séparation des contextes.")

        privacy = report.get("presidio", {})

        if (privacy.get("moteur") != "presidio" or not privacy.get("configuration_sha256")
                or privacy.get("paires_traitees") != report["paires_exportees"] + sum(
                    report.get("exclusions", {}).values())):
            raise ValueError("Passage Presidio DPO obligatoire.")

        partitions = {}

        for split in ("train", "validation", "test"):
            name = f"dpo_{split}"
            path = directory / f"{name}.jsonl"

            if FileFingerprint.compute_sha256(path) != report["fichiers"][name]["sha256"]:
                raise ValueError(f"Export DPO modifié : {name}")

            # Lire les cas enregistrés au format JSONL.
            rows = list(ClinicalData.read_jsonl(path))

            if not rows or len(rows) != report["partitions"][split]:
                raise ValueError(f"Effectif DPO incorrect : {split}")

            for row in rows:
                pair = DpoDatasetPipeline.prepare_pair({
                    field: row["prompt"] + row[field] for field in ("chosen", "rejected")})

                # Vérifier la preuve de désidentification associée au contenu.
                DpoPrivacyPreparation.verify_proof(row, privacy["configuration_sha256"])

                if pair != {k: row[k] for k in DpoPrivacyPreparation.FIELDS}:
                    raise ValueError("Format DPO exporté incorrect.")

            partitions[split] = [{k: row[k] for k in DpoPrivacyPreparation.FIELDS} for row in rows]

        if sum(map(len, partitions.values())) != report["paires_exportees"]:
            raise ValueError("Effectif total DPO incorrect.")

        DpoPartitionGuard.validate(partitions)
        return partitions, report
