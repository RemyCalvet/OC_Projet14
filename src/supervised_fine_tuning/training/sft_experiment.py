"""Expérience SFT réutilisable depuis le CLI et les notebooks."""

import math
import random

import matplotlib.pyplot as plt
import pandas as pd
import torch
from datasets import Dataset
from IPython.display import display
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from ..callbacks.loss_curve import CourbeLogLoss
from ..audit.sft_termination_audit import SftTerminationAudit
from ..callbacks.early_stopping import ArretAnticipe
from ..configuration.runtime_environment import RuntimeEnvironment
from ..configuration.sft_settings import SftSettings
from ...common.generation.base_model_cache import base_model_cache
from ..data.clinical_corpus import CHAT_TEMPLATE, MODEL, ClinicalData
from ..data.conversation_data import ConversationData
from ..data.project_corpus import ProjectCorpus
from ...common.files.file_fingerprint import FileFingerprint
from ...common.files.json_file import JsonFile
from .base.training_experiment import TrainingExperiment
from .token_head_compatibility import ensure_token_head_bias


class SftExperiment(TrainingExperiment):
    """Coordonner des étapes explicites ; aucune exécution lors de l’import.

    Les services de corpus assurent les contrôles de données. TRL construit les
    labels. Le notebook choisit les paramètres et l’ordre des étapes publiques.
    """

    def __init__(self, settings: SftSettings):
        super().__init__(settings)
        self.data_directory = settings.data_directory or settings.root / "data/processed_training/sft_stratifie"

        # Vérifier les versions des bibliothèques nécessaires au traitement.
        self.versions = RuntimeEnvironment.validate_dependencies(settings.root)
        self.stopping_report = {"arret_anticipe": False, "actif": False}
        self.test_metrics = None

    def prepare_data(self):
        """Charger le SFT du pipeline actuel et fixer la validation reproductible."""

        self.data_directory = self.settings.data_directory or self.settings.root / "data/processed_training/sft_stratifie"

        # Préparer les conversations et vérifier leur répartition pour l’entraînement SFT.
        self.conversations, self.preparation_report = ProjectCorpus.prepare_sft(
            self.settings.root, self.data_directory, max_length=self.settings.max_length,
            seed=self.settings.seed)
        self.source_paths = {"sft": self.data_directory / "sft.jsonl"}
        self.datasets = {split: Dataset.from_list(rows) for split, rows in self.conversations.items()}

        # Préparer un tirage aléatoire reproductible à partir de la graine choisie.
        self.validation_indices = sorted(random.Random(self.settings.seed).sample(
            range(len(self.datasets["validation"])),
            min(self.settings.eval_size, len(self.datasets["validation"]))))
        self.train_dataset = self.datasets["train"]
        self.validation_dataset = self.datasets["validation"].select(self.validation_indices)
        self.test_dataset = self.datasets["test"]
        self.revision = self.settings.revision or self.preparation_report["tokenizer"]["revision"]

        # Préparer l’outil de découpage du texte utilisé par le modèle.
        self.tokenizer = ClinicalData.create_tokenizer()

    def save_loss_curve(self):
        """Reconstruire la figure depuis les métriques sauvegardées, sans réentraîner."""

        curve = CourbeLogLoss()

        try:
            curve.tracer(self.trainer.state.log_history)

            # Enregistrer le graphique pour pouvoir le consulter après l’exécution.
            curve.figure.savefig(
                self.settings.output / "log_loss.png", dpi=150, bbox_inches="tight"
            )
        finally:
            plt.close(curve.figure)

    def save_preparation_manifest(self):
        """Tracer une vérification CPU sans construire de Trainer ni charger de poids."""

        from dataclasses import asdict

        self.run_directory.create()

        # Enregistrer le texte dans le fichier de sortie.
        (self.settings.output / "chat_template.jinja").write_text(
            CHAT_TEMPLATE, encoding="utf-8"
        )

        # Calculer une empreinte pour pouvoir détecter une modification du fichier.
        manifest = {
            "training_date": self.run_directory.training_date,
            "corpus": self.preparation_report["corpus"],
            "model": MODEL,
            "revision": self.revision,
            "preparation": self.preparation_report,
            "arguments": asdict(self.settings),
            "versions": self.versions,
            "indices_validation": self.validation_indices,
            "fichiers": {
                split: {"path": str(path), "sha256": FileFingerprint.compute_sha256(path)}
                for split, path in self.source_paths.items()
            },
            "template_sha256": FileFingerprint.compute_sha256(self.settings.output / "chat_template.jinja"),
            "effectifs": {split: len(rows) for split, rows in self.datasets.items()},
        }

        # Enregistrer le texte dans le fichier de sortie.
        self.save_document('manifest.json', manifest, default=str)

    def display_assistant_mask(self):
        """Illustrer les tokens supervisés ; les masques réels sont déjà validés à la préparation."""

        for split, lignes in self.conversations.items():
            for row in lignes:
                # Vérifier que seules les réponses attendues servent au calcul de la perte.
                ConversationData.validate_assistant_mask(
                    row["messages"], self.tokenizer, self.settings.max_length
                )

            print(f"{split} : {len(lignes)} conversations vérifiées")

        exemple = [
            {"role": "user", "content": "Combien font deux plus deux ?"},
            {"role": "assistant", "content": "Quatre."},
        ]

        # Vérifier que seules les réponses attendues servent au calcul de la perte.
        enc = ConversationData.validate_assistant_mask(
            exemple, self.tokenizer, self.settings.max_length
        )

        for token_id, masque in zip(enc["input_ids"], enc["assistant_masks"]):
            print(repr(self.tokenizer.decode([token_id])), "→", masque)

    def load_model(self):
        """Charger Qwen Base à la révision enregistrée et désactiver son cache de calcul."""

        # Vérifier qu’un GPU compatible CUDA est disponible.
        self.bf16 = RuntimeEnvironment.require_cuda()["bf16"]
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=self.revision,
            cache_dir=base_model_cache(self.settings.root),
            local_files_only=True,
            dtype=torch.bfloat16 if self.bf16 else torch.float16,
            attn_implementation="sdpa",
        )
        self.configure_model_dialogue()

    def configure_lora(self):
        """Entraîner LoRA et les deux tokens ChatML, avec tête de sortie liée."""

        dialogue_tokens = self.tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])

        if len(set(dialogue_tokens)) != 2 or dialogue_tokens[-1] != self.tokenizer.eos_token_id:
            raise ValueError("Tokens ChatML ou EOS incompatibles avec le SFT.")

        # Définir les réglages de l’adaptateur LoRA à entraîner.
        self.lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.settings.lora_rank,
            lora_alpha=2 * self.settings.lora_rank,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
            trainable_token_indices=dialogue_tokens,
            ensure_weight_tying=True,
        )

    def configure_training(self):
        """Configurer TRL avec supervision assistant et sélection du meilleur checkpoint."""

        self.training_config = SFTConfig(
            **self.common_training_arguments(),
            assistant_only_loss=True,
            packing=False,
            eos_token=self.tokenizer.eos_token,
            max_steps=self.settings.max_steps,
            warmup_steps=0.03,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            eval_strategy="steps",
            eval_steps=self.settings.eval_steps,
            save_strategy="steps",
            save_steps=self.settings.eval_steps,
            prediction_loss_only=True,
        )

    def create_trainer(self):
        """Enregistrer le manifeste et retirer le test des évaluations automatiques."""

        self.run_directory.create()

        # Enregistrer le texte dans le fichier de sortie.
        (self.settings.output / "chat_template.jinja").write_text(
            CHAT_TEMPLATE, encoding="utf-8"
        )

        # Calculer une empreinte pour pouvoir détecter une modification du fichier.
        self.manifest = {
            "training_date": self.run_directory.training_date,
            "corpus": self.preparation_report["corpus"],
            "preparation": self.preparation_report,
            "model": MODEL,
            "revision": self.revision,
            "versions": self.versions,
            "mode_essai": self.settings.trial_mode,
            "seed": self.settings.seed,
            "fichiers": {
                split: {"path": str(path), "sha256": FileFingerprint.compute_sha256(path)}
                for split, path in self.source_paths.items()
            },
            "template_sha256": FileFingerprint.compute_sha256(self.settings.output / "chat_template.jinja"),
            "effectifs": {
                split: len(dataset) for split, dataset in self.datasets.items()
            },
            "indices_validation": self.validation_indices,
            "sft_config": self.training_config.to_dict(),
            "lora_config": self.lora.to_dict(),
            "arret_anticipe": {
                "active": self.settings.early_stopping,
                **self.settings.stopping_parameters,
            },
        }

        # Enregistrer le texte dans le fichier de sortie.
        self.save_document('manifest.json', self.manifest, default=str)
        evaluations = {"validation": self.validation_dataset}

        if not self.settings.trial_mode:
            evaluations["test"] = self.test_dataset

        # Préparer l’entraîneur avec le modèle, les données et les réglages SFT.
        self.trainer = SFTTrainer(
            model=self.model,
            args=self.training_config,
            train_dataset=self.train_dataset,
            eval_dataset=evaluations,
            processing_class=self.tokenizer,
            peft_config=self.lora,
        )
        ensure_token_head_bias(self.trainer.model)
        self.prepared_validation = self.trainer.eval_dataset["validation"]
        self.prepared_test = self.trainer.eval_dataset.get("test")
        self.trainer.eval_dataset = self.prepared_validation
        self.termination_audit = {
            split: SftTerminationAudit.audit_labels(dataset, self.tokenizer, self.trainer.data_collator)
            for split, dataset in {
                "train": self.trainer.train_dataset,
                "validation": self.prepared_validation,
                **({"test": self.prepared_test} if self.prepared_test is not None else {}),
            }.items()
        }
        self.termination_audit["adaptateur_tokens"] = SftTerminationAudit.audit_token_adapter(
            self.trainer.model, self.tokenizer
        )

        # Enregistrer le texte dans le fichier de sortie.
        self.save_document('audit_fin_reponse.json', self.termination_audit)
        self.trainer.model.print_trainable_parameters()

    def evaluate_dataset(self, dataset, prefix):
        """Évaluer et sauvegarder la loss moyenne par séquence et sa perplexité."""

        metrics = self.trainer.evaluate(dataset, metric_key_prefix=prefix)
        loss = metrics[f"{prefix}_loss"]
        metrics[f"{prefix}_perplexity"] = math.exp(loss) if loss < 700 else None
        self.trainer.save_metrics(prefix, metrics)

        return metrics

    def compare_baseline(self, dataset, split, apres_metrics=None):
        """Désactiver LoRA temporairement pour comparer Base et modèle adapté."""

        if not hasattr(self.trainer.model, "disable_adapter"):
            raise RuntimeError(
                "Baseline : un modèle PEFT avec adaptateur non fusionné est requis."
            )

        if any(
                (
                        "lora_" not in nom and ".token_adapter.trainable_tokens_delta." not in nom
                        for nom, p in self.trainer.model.named_parameters()
                        if p.requires_grad
                )
        ):
            raise RuntimeError(
                "Des poids hors adaptateurs LoRA/tokens sont entraînables : recharger le modèle Base séparément."
            )

        # Utiliser le modèle de base sans appliquer les ajustements de l’adaptateur.
        with self.trainer.model.disable_adapter():
            base = self.evaluate_dataset(dataset, f"{split}_base")

        adapte = (
            apres_metrics
            if apres_metrics is not None
            else self.evaluate_dataset(dataset, f"{split}_adapte")
        )
        cle_adaptee = next((cle for cle in adapte if cle.endswith("_loss")))
        loss_base = base[f"{split}_base_loss"]
        loss_adaptee = adapte[cle_adaptee]
        comparaison = {
            "split": split,
            "effectif": len(dataset),
            "loss_base": loss_base,
            "loss_adapte": loss_adaptee,
            "perplexite_base": math.exp(loss_base) if loss_base < 700 else None,
            "perplexite_adapte": math.exp(loss_adaptee) if loss_adaptee < 700 else None,
            "gain_loss_pct": 100 * (loss_base - loss_adaptee) / loss_base
            if loss_base
            else None,
        }

        return {"base": base, "adapte": adapte, "comparaison": comparaison}

    def train(self):
        """Entraîner avec callbacks ; sauvegarder le motif d’arrêt et la courbe même sur interruption."""

        courbe_loss = CourbeLogLoss()
        self.trainer.add_callback(courbe_loss)
        arret_anticipe = (
            ArretAnticipe(**self.settings.stopping_parameters)
            if self.settings.early_stopping
            else None
        )

        if arret_anticipe is not None:
            self.trainer.add_callback(arret_anticipe)

        torch.cuda.reset_peak_memory_stats()

        try:
            # Lancer l’entraînement du modèle avec la configuration préparée.
            resultat = self.trainer.train()
        finally:
            self.trainer.remove_callback(courbe_loss)

            if arret_anticipe is not None:
                self.trainer.remove_callback(arret_anticipe)

            self.stopping_report = (
                arret_anticipe.bilan()
                if arret_anticipe is not None
                else {"arret_anticipe": False}
            )

            # Enregistrer le texte dans le fichier de sortie.
            self.save_document('arret_anticipe.json', self.stopping_report)
            courbe_loss.tracer(self.trainer.state.log_history)

            # Enregistrer le graphique pour pouvoir le consulter après l’exécution.
            courbe_loss.figure.savefig(
                self.settings.output / "log_loss.png", dpi=150, bbox_inches="tight"
            )
            plt.close(courbe_loss.figure)

        self.trainer.save_metrics("train", resultat.metrics)
        print("Arrêt :", self.stopping_report.get("motif") or "durée prévue atteinte")
        print("Courbe sauvegardée :", self.settings.output / "log_loss.png")
        print("Checkpoint retenu :", self.trainer.state.best_model_checkpoint)
        print(
            f"Pic VRAM allouée : {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} Gio"
        )

    def evaluate_validation(self):
        """Comparer la même validation avant et après entraînement."""

        self.after_metrics = self.evaluate_dataset(
            self.prepared_validation, "validation_apres"
        )
        comparaison = [
            {
                "moment": "avant",
                "loss": self.before_metrics["validation_avant_loss"],
                "perplexity": self.before_metrics["validation_avant_perplexity"],
            },
            {
                "moment": "après",
                "loss": self.after_metrics["validation_apres_loss"],
                "perplexity": self.after_metrics["validation_apres_perplexity"],
            },
        ]
        import pandas as pd
        from IPython.display import display

        # Afficher les résultats dans le notebook.
        display(pd.DataFrame(comparaison))

        # Rassembler les résultats dans un tableau pour les analyser.
        historique = pd.DataFrame(self.trainer.state.log_history)
        colonnes = [
            c
            for c in (
                "step",
                "epoch",
                "loss",
                "eval_loss",
                "learning_rate",
                "mean_token_accuracy",
            )
            if c in historique
        ]

        # Afficher les résultats dans le notebook.
        display(historique[colonnes].tail(30))

    def compare_baselines(self):
        """Comparer Base et SFT ; réserver le test final au mode complet."""

        self.baseline_comparisons = {
            "validation": self.compare_baseline(
                self.prepared_validation, "validation", self.after_metrics
            )
        }

        if self.settings.trial_mode:
            self.test_metrics = None
            print("Mode essai : aucun accès au test final.")
        else:
            bilan_existant = self.settings.output / "bilan.json"

            # Transformer le texte JSON en données utilisables par le programme.
            self.test_metrics = (
                JsonFile.read(bilan_existant).get("test")
                if bilan_existant.exists()
                else None
            )

            if self.test_metrics is None:
                self.test_metrics = self.evaluate_dataset(
                    self.prepared_test, "test_final"
                )

            self.baseline_comparisons["test"] = self.compare_baseline(
                self.prepared_test, "test", self.test_metrics
            )

        # Rassembler les résultats dans un tableau pour les analyser.
        tableau_baseline = pd.DataFrame(
            [v["comparaison"] for v in self.baseline_comparisons.values()]
        )

        # Afficher les résultats dans le notebook.
        display(tableau_baseline)
        tableau_baseline.to_csv(
            self.settings.output / "comparaison_baseline.csv", index=False
        )

        # Enregistrer le texte dans le fichier de sortie.
        self.save_document('comparaison_baseline.json', self.baseline_comparisons)

    def export_adapter(self):
        """Enregistrer l’adaptateur et le bilan sans fusionner les poids Base."""

        ADAPTER = self.settings.output / "LORA"
        self.trainer.save_model(str(ADAPTER))

        # Enregistrer les éléments appris pour pouvoir les recharger plus tard.
        self.tokenizer.save_pretrained(ADAPTER)
        bilan = {
            "avant": self.before_metrics,
            "apres": self.after_metrics,
            "test": self.test_metrics,
            "mode_essai": self.settings.trial_mode,
            "arret_anticipe": self.stopping_report,
            "meilleur_checkpoint": self.trainer.state.best_model_checkpoint,
            "historique": self.trainer.state.log_history,
            "vram_pic_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        }

        # Enregistrer le texte dans le fichier de sortie.
        self.save_document('bilan.json', bilan)
        self.publish_run()
        print("Adaptateur :", self.settings.output / "LORA")
        print("Bilan :", self.settings.output / "bilan.json")
