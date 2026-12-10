"""Vérifier les empreintes et la préparation des runs du pipeline actuel."""

import json
from pathlib import Path

from ...common.files.file_fingerprint import FileFingerprint


class ClinicalRunAudit:
    """Revérifier le corpus projet sans charger les poids d'un modèle."""

    @staticmethod
    def audit_saved_run(run: Path) -> dict:
        """Contrôler les sources et annotations du SFT courant sans les modifier."""

        # Transformer le texte JSON en données utilisables par le programme.
        manifest = json.loads((Path(run) / "manifest.json").read_text(encoding="utf-8"))

        if manifest.get("corpus") != "project-medical-triage":
            raise ValueError("Seuls les runs du pipeline projet actuel sont acceptés.")

        return ClinicalRunAudit._audit_project(manifest)

    @staticmethod
    def _audit_project(manifest_audit: dict) -> dict:
        """Revérifier les empreintes et reconstruire la préparation du corpus projet."""

        from ..data.project_corpus import ProjectCorpus

        preparation = manifest_audit["preparation"]

        for name, metadata in manifest_audit["preparation"]["fichiers"].items():
            if FileFingerprint.compute_sha256(Path(metadata["path"])) != metadata["sha256"]:
                raise ValueError(f"Source préparée modifiée : {name}")

        directory = Path(preparation["fichiers"]["sft"]["path"]).parent

        # Préparer les conversations et vérifier leur répartition pour l’entraînement SFT.
        _, current = ProjectCorpus.prepare_sft(
            Path(preparation["root"]),
            directory,
            max_length=preparation["max_length"],
            seed=preparation["seed"],
        )

        if current["annotations_sha256"] != preparation["annotations_sha256"]:
            raise ValueError("Le référentiel d'annotations a changé.")

        return current
