"""Figer les artefacts et vérifier leur filiation avant toute génération finale."""

import json
from pathlib import Path

from ...common.generation.model_version import ModelVersion
from ...common.files.file_fingerprint import FileFingerprint
from ..data.project_corpus import ProjectCorpus
from ..training.run_directory import RunDirectory


class EvaluationLineage:
    """Les mêmes noms de modèle ne suffisent pas à rendre deux runs comparables."""

    @staticmethod
    def freeze(root, backend, preparation):
        """Contrôler la filiation Base/SFT/DPO et figer les empreintes comparables avant la génération finale."""

        artifacts = {version: backend.catalog.resolve(version) for version in ModelVersion}
        baseline = artifacts[ModelVersion.BASELINE]
        frozen, manifests = {}, {}

        for version, artifact in artifacts.items():
            if artifact.model_id != baseline.model_id or artifact.revision != baseline.revision:
                raise ValueError("Révision ou prompt incohérent dans la comparaison finale.")

            descriptor = {"model_id": artifact.model_id, "revision": artifact.revision, "run_id": artifact.run_id}

            if version != ModelVersion.BASELINE:
                if artifact.trial_mode:
                    raise ValueError("Un run d'essai ne peut servir d'évaluation finale.")

                run = Path(artifact.adapter_directory).resolve().parent

                # Transformer le texte JSON en données utilisables par le programme.
                manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
                prepared = manifest["preparation"]

                if prepared.get("presidio_configuration_sha256") != preparation.get("presidio_configuration_sha256"):
                    raise ValueError("Configuration Presidio différente du jeu évalué.")

                if manifest.get("corpus") != ProjectCorpus.NAME or prepared.get("annotations_sha256") != preparation["annotations_sha256"]:
                    raise ValueError("Corpus ou annotations différents du jeu évalué.")

                if {k: v["sha256"] for k, v in prepared["fichiers"].items()} != {k: v["sha256"] for k, v in preparation["fichiers"].items()}:
                    raise ValueError("Les données évaluées ne correspondent pas aux données du run.")

                if manifest.get("model") != baseline.model_id or manifest.get("revision") != baseline.revision or prepared.get("system_prompt") != artifact.system_prompt:
                    raise ValueError("Manifeste de run incompatible avec la comparaison.")

                files = [run / "manifest.json", *sorted(Path(artifact.adapter_directory).rglob("*"))]

                # Calculer une empreinte pour pouvoir détecter une modification du fichier.
                descriptor.update(directory=str(run), sha256={p.relative_to(run).as_posix(): FileFingerprint.compute_sha256(p) for p in files if p.is_file()})
                manifests[version] = (run, manifest)

            frozen[version.value] = descriptor

        try:
            parent = RunDirectory.sft_reference(manifests[ModelVersion.SFT_DPO][1], root)
        except FileNotFoundError as error:
            # Un parent absent invalide la comparaison avant toute génération.
            # Conserver la cause pour retrouver le chemin recherché lors du diagnostic.
            raise ValueError("Le parent SFT du DPO sélectionné est introuvable.") from error

        if (Path(root) / parent).resolve() != manifests[ModelVersion.SFT][0]:
            raise ValueError("Le SFT comparé n'est pas le parent du DPO sélectionné.")

        return frozen
