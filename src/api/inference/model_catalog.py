"""Résolution des expériences locales et vérification de leur compatibilité."""

import json
from pathlib import Path

from ...feature_engineering.base.formatting.prompt_selector import SYSTEM
from ...supervised_fine_tuning.data.clinical_corpus import CHAT_TEMPLATE, CORPUS, MODEL
from ..configuration.api_settings import ApiSettings
from ..errors.model_unavailable_error import ModelUnavailableError
from ...common.generation.model_version import ModelVersion
from .model_artifact import ModelArtifact
from ...common.files.file_fingerprint import FileFingerprint


class ModelCatalog:
    """Figer les artefacts à leur première utilisation, sans charger de poids.

    Les chemins explicites priment. Sinon, seul current est utilisé ; aucune
    archive ni expérience incomplète ne peut remplacer le dernier export.
    Un adaptateur DPO contient déjà la politique SFT+DPO : sa référence SFT n'est
    pas nécessaire à l'inférence.
    """

    def __init__(self, settings: ApiSettings):
        self.settings = settings
        self._artifacts: dict[ModelVersion, ModelArtifact] = {}

    @staticmethod
    def _file_hash(path: Path) -> str:
        """Utiliser la même lecture par blocs que les manifestes d'entraînement."""

        return FileFingerprint.compute_sha256(path)

    @staticmethod
    def _read_json(path: Path) -> dict:
        """Refuser les fichiers absents ou mal formés plutôt qu'utiliser un autre modèle."""

        try:
            # Transformer le texte JSON en données utilisables par le programme.
            result = json.loads(path.read_text(encoding="utf-8"))

            if not isinstance(result, dict):
                raise ValueError("Objet JSON attendu.")

            return result
        except (OSError, ValueError) as error:
            raise ModelUnavailableError(
                f"Fichier de configuration absent ou invalide : {path.name}."
            ) from error

    @staticmethod
    def _is_completed_run(run: Path) -> bool:
        return all(
            (run / file).is_file()
            for file in ("manifest.json", "bilan.json", "LORA/adapter_config.json")
        ) and any(
            (run / "LORA" / name).is_file()
            for name in ("adapter_model.safetensors", "adapter_model.bin")
        )

    def _select_run(self, version: ModelVersion) -> Path:
        explicit = (
            self.settings.sft_run
            if version == ModelVersion.SFT
            else self.settings.dpo_run
        )
        variable = "API_SFT_RUN" if version == ModelVersion.SFT else "API_DPO_RUN"

        if explicit is not None:
            if not self._is_completed_run(explicit):
                raise ModelUnavailableError(
                    f"{variable} doit désigner un run terminé avec un adaptateur exporté."
                )

            return explicit

        family = (
            "clinical_triage_sft"
            if version == ModelVersion.SFT
            else "clinical_triage_dpo"
        )
        current = self.settings.root / "runs" / family / "current"

        if not self._is_completed_run(current):
            raise ModelUnavailableError(
                f"Aucun adaptateur {version.value} terminé dans {current}. "
                "Terminer et exporter l'entraînement, puis actualiser le volume runs sous Docker."
            )

        return current

    def resolve(self, version: ModelVersion) -> ModelArtifact:
        """Vérifier modèle, révision, prompt et template avant de sélectionner une politique."""

        if version in self._artifacts:
            return self._artifacts[version]

        if version == ModelVersion.BASELINE:
            metadata = self._read_json(
                self.settings.root / "data/tokenizer/qwen3-base.metadata.json"
            )
            revision = metadata.get("revision")

            if (
                    metadata.get("repo_id") != MODEL
                    or not isinstance(revision, str)
                    or not revision.strip()
            ):
                raise ModelUnavailableError(
                    "Les métadonnées locales doivent identifier Qwen3 Base et sa révision."
                )

            tokenizer_directory = self.settings.root / "data/tokenizer"
            artifact = ModelArtifact(
                version, MODEL, revision, SYSTEM.strip(),
                file_hashes={
                    "tokenizer/" + path.name: self._file_hash(path)
                    for path in tokenizer_directory.iterdir() if path.is_file()
                },
            )
        else:
            baseline = self.resolve(ModelVersion.BASELINE)
            run = self._select_run(version)
            manifest = self._read_json(run / "manifest.json")
            config = self._read_json(run / "LORA/adapter_config.json")

            if (
                    manifest.get("corpus") != CORPUS
                    or manifest.get("model") != baseline.model_id
                    or manifest.get("revision") != baseline.revision
            ):
                raise ModelUnavailableError(
                    "L'adaptateur ne correspond pas au corpus clinique et à la révision Base locale."
                )

            preparation = manifest.get("preparation")
            prompt = (
                preparation.get("system_prompt")
                if isinstance(preparation, dict)
                else None
            )

            if not isinstance(prompt, str) or not prompt.strip():
                raise ModelUnavailableError(
                    f"Le système d'entraînement est absent ou invalide : "
                    f"version={version.value}, run={run.name}, chemin={run}. "
                    "Le manifeste doit conserver son prompt d'entraînement. "
                    "Sous Docker, actualiser le volume runs après l'export "
                    "avec docker_deployment/prepare_volumes.ps1 -RefreshExisting ; "
                    "vérifier aussi API_SFT_RUN et API_DPO_RUN."
                )

            if version == ModelVersion.SFT_DPO and not manifest.get("sft_run"):
                raise ModelUnavailableError(
                    "Le manifeste DPO doit identifier son expérience SFT d'origine."
                )

            if (
                    config.get("base_model_name_or_path") != MODEL
                    or config.get("peft_type") != "LORA"
            ):
                raise ModelUnavailableError(
                    "Un adaptateur LoRA du même modèle Qwen3 Base est requis."
                )

            for template in (
                    run / "chat_template.jinja",
                    run / "LORA/chat_template.jinja",
            ):
                if (
                        template.is_file()
                        and template.read_text(encoding="utf-8") != CHAT_TEMPLATE
                ):
                    raise ModelUnavailableError(
                        "Le template de l'adaptateur est incompatible avec le format de l'API."
                    )

            artifact = ModelArtifact(
                version,
                baseline.model_id,
                baseline.revision,
                prompt.strip(),
                adapter_directory=run / "LORA",
                run_id=manifest.get("training_date", run.name),
                trial_mode=bool(manifest.get("mode_essai", False)),
                file_hashes={
                    **baseline.file_hashes,
                    **{
                        str(path.relative_to(run)): self._file_hash(path)
                        for path in (
                            run / "manifest.json",
                            run / "LORA/adapter_config.json",
                            run / "LORA/adapter_model.safetensors",
                            run / "LORA/adapter_model.bin",
                        )
                        if path.is_file()
                    },
                },
            )

        self._artifacts[version] = artifact

        return artifact

    def verify_artifact(self, artifact: ModelArtifact) -> None:
        """Refuser un chargement si les fichiers ont changé depuis leur résolution."""

        for name, expected in artifact.file_hashes.items():
            relative = Path(name)
            path = (self.settings.root / "data" / relative if name.startswith("tokenizer/") else
                    artifact.adapter_directory.parent / relative)

            if not path.is_file() or self._file_hash(path) != expected:
                raise ModelUnavailableError("Artefact modifié depuis sa résolution ; redémarrer l'API.")
