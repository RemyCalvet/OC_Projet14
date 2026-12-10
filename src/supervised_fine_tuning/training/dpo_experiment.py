"""Étapes de poursuite DPO : données, filiation SFT, référence figée et export."""

from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from IPython.display import display
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig

from ..configuration.dpo_settings import DpoSettings
from ...common.generation.base_model_cache import base_model_cache
from ..data.clinical_corpus import CHAT_TEMPLATE, MODEL
from ..data.project_corpus import ProjectCorpus
from ..data.dpo_corpus import DpoCorpus
from .stable_dpo_trainer import StableDpoTrainer
from .base.training_experiment import TrainingExperiment
from .token_head_compatibility import ensure_token_head_bias
from ...common.files.json_file import JsonFile


class DpoExperiment(TrainingExperiment):
    """Poursuivre l'adaptateur SFT en préservant son système et sa révision."""

    def __init__(self, settings: DpoSettings):
        if version("trl") != "1.17.1":
            raise RuntimeError("Utiliser TRL 1.17.1 défini dans pyproject.toml.")

        super().__init__(settings)

    def prepare_data(self):
        """Charger UltraMedical original et conserver la provenance du SFT."""

        # Transformer le texte JSON en données utilisables par le programme.
        manifest = JsonFile.read(Path(self.settings.sft_run) / "manifest.json")

        if manifest.get("corpus") != ProjectCorpus.NAME:
            raise ValueError("Le parent SFT doit provenir du pipeline projet actuel.")

        # Les sources et partitions SFT décrivent l'entraînement passé.
        # Leur fichier courant n'est pas une entrée de l'entraînement DPO.
        self.preparation_report = deepcopy(manifest["preparation"])
        self.preparation_report["corpus"] = manifest["corpus"]
        self.preparation_report["max_length"] = self.settings.max_length

        # system_prompt décrit le SFT parent ; UltraMedical ne reçoit aucun système ajouté.
        self.preparation_report['dpo_format'] = {
            'system_prompt_added': False, 'tokenization': 'separate_prompt_completion_v1'}
        self.preparation_report["tokenizer"] = JsonFile.read(
            self.settings.root / "data/tokenizer/qwen3-base.metadata.json")
        dpo_directory = self.settings.data_directory or self.settings.root / "data/processed_training/dpo"
        self.preferences, dpo_report = DpoCorpus.load(dpo_directory)
        dpo_report["directory"] = str(Path(dpo_directory).resolve())

        for name, metadata in dpo_report["fichiers"].items():
            metadata["path"] = str((Path(dpo_directory) / f"{name}.jsonl").resolve())

        self.preparation_report["dpo_dataset"] = dpo_report
        self.preparation_report["dpo"] = {split: len(rows) for split, rows in self.preferences.items()}
        self.train_dataset = Dataset.from_list(self.preferences["train"])
        self.validation_dataset = Dataset.from_list(self.preferences["validation"])

    def load_sft_adapter(self):
        """Vérifier la filiation du run puis charger sa politique LoRA entraînable."""

        if self.settings.sft_run is None:
            raise ValueError(
                "Renseigner SFT_RUN avec le dossier SFT terminé, contenant manifest.json et LORA/."
            )

        self.settings.sft_run = Path(self.settings.sft_run).resolve()

        # Transformer le texte JSON en données utilisables par le programme.
        self.sft_manifest = JsonFile.read(self.settings.sft_run / "manifest.json")

        if (
                self.sft_manifest.get("corpus") != self.preparation_report["corpus"]
                or self.sft_manifest.get("model") != MODEL
        ):
            raise ValueError(
                "Le run SFT ne correspond pas au corpus et au modèle de cette expérience."
            )

        self._validate_sft_annotations()

        if (
                self.sft_manifest["preparation"]["system_prompt"]
                != self.preparation_report["system_prompt"]
        ):
            raise ValueError(
                "Le prompt système doit rester identique entre SFT et DPO."
            )

        if (
                self.sft_manifest["revision"]
                != self.preparation_report["tokenizer"]["revision"]
        ):
            raise ValueError("Révision modèle/tokenizer différente du SFT.")

        if not torch.cuda.is_available():
            raise RuntimeError("GPU CUDA requis pour charger cette configuration.")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.settings.sft_run / "LORA", local_files_only=True
        )

        if self.tokenizer.chat_template != CHAT_TEMPLATE:
            raise ValueError("Template SFT incompatible avec les données DPO.")

        self.bf16 = torch.cuda.is_bf16_supported()
        self.base_model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=self.sft_manifest["revision"],
            cache_dir=base_model_cache(self.settings.root),
            local_files_only=True,
            dtype=torch.bfloat16 if self.bf16 else torch.float16,
            attn_implementation="sdpa",
        )
        self.model = PeftModel.from_pretrained(
            self.base_model, self.settings.sft_run / "LORA", is_trainable=True
        )
        self.configure_model_dialogue()

    def _validate_sft_annotations(self):
        """Exiger le pipeline actuel ; conserver la filiation SFT."""

        if self.sft_manifest.get("corpus") != ProjectCorpus.NAME:
            raise ValueError("Le parent SFT doit provenir du pipeline projet actuel.")

    def create_trainer(self):
        """Construire une référence SFT figée et enregistrer la configuration DPO."""

        # Trainer peut créer output_dir à son initialisation. Réserver le dossier
        # avant son appel garantit à la fois sa nouveauté et un manifeste inscriptible.
        self.run_directory.create()

        # Définir les réglages de l’apprentissage à partir des réponses préférées.
        self.training_config = DPOConfig(
            **self.common_training_arguments(),
            beta=self.settings.beta,
            loss_type="sigmoid",
            max_steps=2 if self.settings.trial_mode else -1,
            eval_strategy="epoch",
            eval_steps=1 if self.settings.trial_mode else 50,
            save_strategy="epoch",
            save_steps=1 if self.settings.trial_mode else 50,
        )
        self.trainer = StableDpoTrainer(
            model=self.model,
            ref_model=None,
            args=self.training_config,
            train_dataset=self.train_dataset,
            eval_dataset=self.validation_dataset,
            processing_class=self.tokenizer,
        )
        ensure_token_head_bias(self.trainer.model)

        if "ref" not in self.trainer.model.peft_config:
            raise RuntimeError("La référence doit être une copie figée du SFT.")

        # TRL 1.17.1 copie les noms contenant '.default.' ; les paramètres
        # TrainableTokens finissent par '.default' et doivent être copiés aussi.
        with torch.no_grad():
            for name, parameter in self.trainer.model.named_parameters():
                if name.endswith(".token_adapter.trainable_tokens_delta.default"):
                    reference = self.trainer.model.get_parameter(name.removesuffix(".default") + ".ref")
                    reference.copy_(parameter)
                    reference.requires_grad_(False)

        if any(
                (
                        p.requires_grad
                        for nom, p in self.trainer.model.named_parameters()
                        if ".ref." in nom or nom.endswith(".ref")
                )
        ):
            raise RuntimeError(
                "L'adaptateur de référence ne doit pas être entraînable."
            )

        # Figer la filiation SFT et les paramètres de ce nouvel entraînement DPO.
        self.save_document(
            "manifest.json",
            {
                "training_date": self.run_directory.training_date,
                "corpus": self.preparation_report["corpus"],
                "sft_run": str(self.settings.sft_run),
                "sft_run_id": self.sft_manifest.get("training_date", self.settings.sft_run.name),
                "preparation": self.preparation_report,
                "model": MODEL,
                "revision": self.sft_manifest["revision"],
                "mode_essai": self.settings.trial_mode,
                "dpo_config": self.training_config.to_dict(),
            },
            default=str,
        )

    def train_and_export(self):
        """Entraîner, évaluer et exporter uniquement la politique apprise."""

        # Lancer l’entraînement du modèle avec la configuration préparée.
        self.training_result = self.trainer.train()
        self.trainer.save_metrics("train", self.training_result.metrics)
        self.validation_metrics = self.trainer.evaluate()
        self.trainer.save_metrics("validation", self.validation_metrics)
        self.trainer.save_state()
        adaptateur_dpo = self.settings.output / "LORA"

        # Enregistrer les éléments appris pour pouvoir les recharger plus tard.
        self.trainer.model.save_pretrained(
            adaptateur_dpo, selected_adapters=["default"]
        )
        self.tokenizer.save_pretrained(adaptateur_dpo)

        # Publier seulement lorsque les poids et le bilan de validation sont sauvegardés.
        self.save_document(
            "bilan.json",
            {
                "corpus": self.preparation_report["corpus"],
                "validation": self.validation_metrics,
                "meilleur_checkpoint": self.trainer.state.best_model_checkpoint,
                "historique": self.trainer.state.log_history,
            },
        )
        self.publish_run()

        # Afficher les résultats dans le notebook.
        display(pd.DataFrame(self.trainer.state.log_history))
        print("Adaptateur SFT + DPO :", self.settings.output / "LORA")
