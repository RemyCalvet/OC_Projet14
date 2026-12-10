"""Cycle commun des expériences, sans imposer l'objectif SFT ou DPO."""

from abc import ABC, abstractmethod

from transformers import set_seed

from ....common.files.json_file import JsonFile
from ..run_directory import RunDirectory


class TrainingExperiment(ABC):
    """Partager les réglages techniques et la publication des runs terminés."""

    def __init__(self, settings):
        # Préparer une destination de travail ; current reste intact jusqu'à la publication.
        self.run_directory = RunDirectory(settings.output)
        settings.output = self.run_directory.work
        self.settings = settings

        set_seed(settings.seed)

    @abstractmethod
    def prepare_data(self):
        """Charger et contrôler les données propres à l'objectif d'entraînement."""

        raise NotImplementedError

    @abstractmethod
    def create_trainer(self):
        """Construire l'entraîneur avec les garanties spécifiques de l'expérience."""

        raise NotImplementedError

    def common_training_arguments(self):
        """Partager le matériel et la reproductibilité, sans choisir le rythme d'évaluation."""

        return {
            "output_dir": str(self.settings.output),
            "max_length": self.settings.max_length,
            "num_train_epochs": self.settings.epochs,
            "per_device_train_batch_size": self.settings.batch_size,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": self.settings.accumulation,
            "learning_rate": self.settings.learning_rate,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "bf16": self.bf16,
            "fp16": not self.bf16,
            "optim": "adamw_torch",
            "save_total_limit": 2,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "logging_steps": 1,
            "report_to": "none",
            "seed": self.settings.seed,
            "data_seed": self.settings.seed,
        }

    def configure_model_dialogue(self):
        """Utiliser les mêmes marqueurs de dialogue pour les deux entraînements."""

        self.model.config.use_cache = False
        self.model.config.eos_token_id = self.tokenizer.eos_token_id
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def save_document(self, name, content, *, default=None):
        """Enregistrer un bilan ou manifeste dans le run en cours."""

        JsonFile.write(self.settings.output / name, content, default=default)

    def publish_run(self):
        """Basculer vers le run complet et actualiser la destination de l'entraîneur."""

        self.settings.output = self.run_directory.publish()
        self.trainer.args.output_dir = str(self.settings.output)
