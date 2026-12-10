"""Contrôler les workflows publics sans téléchargement ni poids Qwen."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from types import SimpleNamespace

from src.supervised_fine_tuning.configuration.dpo_settings import DpoSettings
from src.supervised_fine_tuning.configuration.sft_settings import SftSettings
from src.supervised_fine_tuning.data.clinical_corpus import MODEL
from src.supervised_fine_tuning.cli.entrainer import EntrainerCli
from src.supervised_fine_tuning.training.dpo_experiment import DpoExperiment
from src.supervised_fine_tuning.data.project_corpus import ProjectCorpus
from src.supervised_fine_tuning.data.dpo_corpus import DpoCorpus
from src.supervised_fine_tuning.training.run_directory import RunDirectory

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ProjectCorpus.NAME


class TrainingWorkflowsTests(unittest.TestCase):
    @staticmethod
    def _save_adapter(path, **options):
        """Simuler les fichiers indispensables à la publication d'un adaptateur."""

        path = Path(path)

        # Créer le dossier de sortie s’il n’existe pas encore.
        path.mkdir()

        # Enregistrer le texte dans le fichier de sortie.
        (path / "adapter_config.json").write_text("{}", encoding="utf-8")

        # Enregistrer les octets dans le fichier de sortie.
        (path / "adapter_model.safetensors").write_bytes(b"fixture")

    def test_sft_and_dpo_exports_publish_current(self):
        from src.supervised_fine_tuning.training.sft_experiment import SftExperiment

        for stage, experiment_type in (("sft", SftExperiment), ("dpo", DpoExperiment)):
            with self.subTest(stage=stage), TemporaryDirectory() as directory:
                current = Path(directory) / "current"
                experiment = experiment_type.__new__(experiment_type)
                experiment.run_directory = RunDirectory(current)
                experiment.run_directory.create()
                experiment.settings = SimpleNamespace(output=experiment.run_directory.work, trial_mode=True)

                # Enregistrer le texte dans le fichier de sortie.
                (experiment.settings.output / "manifest.json").write_text("{}", encoding="utf-8")
                experiment.trainer = Mock()
                experiment.trainer.state.log_history = []
                experiment.trainer.state.best_model_checkpoint = None
                experiment.trainer.train.return_value.metrics = {}
                experiment.trainer.evaluate.return_value = {}
                experiment.tokenizer = Mock()

                if stage == "sft":
                    experiment.trainer.save_model.side_effect = self._save_adapter
                    experiment.before_metrics = experiment.after_metrics = {}
                    experiment.test_metrics = None
                    experiment.stopping_report = {}

                    with patch("torch.cuda.max_memory_allocated", return_value=0):
                        # Exporter l’adaptateur entraîné et les informations nécessaires à sa réutilisation.
                        experiment.export_adapter()
                else:
                    experiment.preparation_report = {"corpus": CORPUS}
                    experiment.trainer.model.save_pretrained.side_effect = self._save_adapter
                    experiment.train_and_export()

                self.assertEqual(experiment.settings.output, current)
                self.assertEqual(experiment.trainer.args.output_dir, str(current))
                self.assertTrue((current / "bilan.json").is_file())
                self.assertTrue((current / "LORA/adapter_model.safetensors").is_file())

    def test_project_dpo_reads_separate_export_without_legacy_token_ratio(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "sft_run"

            # Créer le dossier de sortie s’il n’existe pas encore.
            parent.mkdir()
            source = root / "sft_data/sft.jsonl"
            metadata = root / "data/tokenizer/qwen3-base.metadata.json"
            metadata.parent.mkdir(parents=True)

            # Enregistrer le texte dans le fichier de sortie.
            metadata.write_text(json.dumps({"revision": "revision_test"}), encoding="utf-8")
            (parent / "manifest.json").write_text(json.dumps({
                "corpus": ProjectCorpus.NAME,
                "model": MODEL, "revision": "revision_test",
                "preparation": {"fichiers": {"sft": {
                    "path": str(source), "sha256": "sft-original"}}, "seed": 17,
                                "echantillonnage": {"methode": "quotas_fixes_sans_repetition"},
                                "system_prompt": "Système historique SFT"},
            }), encoding="utf-8")
            pair = {"prompt": "Prompt", "chosen": "A", "rejected": "B"}
            settings = DpoSettings(root, parent, root / "dpo_run", data_directory=root / "dpo_data")
            experiment = DpoExperiment(settings)

            with patch.object(ProjectCorpus, "prepare_sft", return_value=({}, {"corpus": ProjectCorpus.NAME})) as sft:
                with patch.object(DpoCorpus, "load", return_value=({"train": [pair], "validation": [pair]}, {
                    "paires_exportees": 2,
                    "fichiers": {name: {"sha256": "fixture"} for name in ("dpo_train", "dpo_validation", "dpo_test")},
                })) as dpo:
                    # Préparer et vérifier les données avant de charger le modèle.
                    experiment.prepare_data()

            sft.assert_not_called()
            self.assertFalse(source.exists())
            dpo.assert_called_once_with(root / "dpo_data")
            self.assertNotIn("sft_path", dpo.call_args.kwargs)
            self.assertEqual(experiment.preparation_report["fichiers"]["sft"]["sha256"], "sft-original")
            self.assertEqual(len(experiment.train_dataset), 1)
            self.assertEqual(experiment.preparation_report["dpo_dataset"]["paires_exportees"], 2)
            self.assertEqual(experiment.preparation_report["dpo_dataset"]["fichiers"]["dpo_train"]["path"],
                             str(root / "dpo_data/dpo_train.jsonl"))
            self.assertEqual(experiment.preparation_report['system_prompt'], 'Système historique SFT')

            with patch('torch.cuda.is_available', return_value=False):
                with self.assertRaisesRegex(RuntimeError, 'GPU CUDA'):
                    experiment.load_sft_adapter()

    @staticmethod
    def _create_tiny_model(tokenizer):
        """Construire un vrai modèle causal à un bloc, avec des poids aléatoires locaux."""

        from transformers import Qwen3Config, Qwen3ForCausalLM

        return Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(tokenizer),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                tie_word_embeddings=True,
                use_cache=False,
            )
        )

    @staticmethod
    def _cpu_sft_config(**options):
        from trl import SFTConfig

        options.update(
            use_cpu=True, bf16=False, fp16=False, gradient_checkpointing=False
        )

        # Définir les réglages de l’entraînement supervisé.
        return SFTConfig(**options)

    def test_sft_initialization_records_configuration_and_reserves_test_in_trial_mode(
        self,
    ):
        from datasets import Dataset

        from src.supervised_fine_tuning.training.sft_experiment import SftExperiment

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            output = Path(directory) / "sft"
            experiment = SftExperiment(SftSettings(ROOT, output, trial_mode=True))
            from src.supervised_fine_tuning.data.clinical_corpus import ClinicalData

            # Tester l'initialisation du Trainer avec un petit export local,
            # sans charger ni auditer les milliers de sources du projet réel.
            experiment.tokenizer = ClinicalData.create_tokenizer()
            experiment.revision = "fixture"
            experiment.preparation_report = {"corpus": ProjectCorpus.NAME}
            source = Path(directory) / "sft.jsonl"

            # Enregistrer le texte dans le fichier de sortie.
            source.write_text('{}\n', encoding="utf-8")
            experiment.source_paths = {"sft": source}
            experiment.validation_indices = [0]
            experiment.train_dataset = Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "user", "content": "Question"},
                            {"role": "assistant", "content": "Réponse"},
                        ]
                    }
                ]
            )
            experiment.validation_dataset = experiment.train_dataset
            experiment.datasets = {"train": experiment.train_dataset, "validation": experiment.validation_dataset}
            experiment.model = self._create_tiny_model(experiment.tokenizer)
            experiment.bf16 = False

            # Configurer les paramètres de l’adaptateur qui seront entraînés.
            experiment.configure_lora()

            with patch(
                "src.supervised_fine_tuning.training.sft_experiment.SFTConfig",
                self._cpu_sft_config,
            ):
                # Préparer les réglages utilisés pendant l’entraînement.
                experiment.configure_training()

            # Assembler le modèle, les données et les réglages dans l’entraîneur.
            experiment.create_trainer()
            self.assertIsNone(experiment.prepared_test)
            self.assertIs(
                experiment.trainer.eval_dataset, experiment.prepared_validation
            )

            # Transformer le texte JSON en données utilisables par le programme.
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["mode_essai"])
            self.assertEqual(manifest["sft_config"]["max_steps"], 2)
            self.assertTrue(experiment.trainer.train_dataset[0]["labels"])

    @staticmethod
    def _cpu_dpo_config(**options):
        """Exercer le vrai DPOTrainer en remplaçant seulement le choix du matériel."""

        from trl import DPOConfig

        options.update(
            use_cpu=True, bf16=False, fp16=False, gradient_checkpointing=False
        )

        # Définir les réglages de l’apprentissage à partir des réponses préférées.
        return DPOConfig(**options)

    def test_dpo_trainer_initialization_preserves_new_output_and_writes_manifest(self):
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model

        from src.supervised_fine_tuning.data.clinical_corpus import ClinicalData

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            output = Path(directory) / "dpo"
            experiment = DpoExperiment(
                DpoSettings(ROOT, Path(directory) / "sft", output, batch_size=2, accumulation=8)
            )

            # Préparer l’outil de découpage du texte utilisé par le modèle.
            experiment.tokenizer = ClinicalData.create_tokenizer()
            experiment.bf16 = False
            base = self._create_tiny_model(experiment.tokenizer)

            # Ajouter les paramètres adaptables qui seront appris pendant l’entraînement.
            experiment.model = get_peft_model(
                base,
                LoraConfig(
                    r=2,
                    lora_alpha=4,
                    target_modules="all-linear",
                    task_type="CAUSAL_LM",
                    trainable_token_indices=experiment.tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"]),
                    ensure_weight_tying=True,
                ),
            )

            # Effectuer le calcul sans mémoriser les gradients d’entraînement.
            with torch.no_grad():
                experiment.model.get_input_embeddings().token_adapter.trainable_tokens_delta["default"].add_(0.5)

            experiment.train_dataset = Dataset.from_list(
                [
                    {
                        "prompt": "Question",
                        "chosen": "Réponse",
                        "rejected": "Autre réponse",
                    }
                ]
            )
            experiment.validation_dataset = experiment.train_dataset
            experiment.sft_manifest = {"revision": "revision_test"}
            experiment.preparation_report = {"corpus": CORPUS}

            with patch(
                "src.supervised_fine_tuning.training.dpo_experiment.DPOConfig",
                self._cpu_dpo_config,
            ):
                # Assembler le modèle, les données et les réglages dans l’entraîneur.
                experiment.create_trainer()

            # Transformer le texte JSON en données utilisables par le programme.
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["revision"], "revision_test")
            self.assertIn("ref", experiment.trainer.model.peft_config)
            self.assertEqual(experiment.trainer.args.per_device_train_batch_size, 2)
            self.assertEqual(experiment.trainer.args.gradient_accumulation_steps, 8)
            tokens = experiment.model.get_input_embeddings().token_adapter
            torch.testing.assert_close(tokens.trainable_tokens_delta["default"], tokens.trainable_tokens_delta["ref"])
            self.assertFalse(tokens.trainable_tokens_delta["ref"].requires_grad)

            # Exercer les forwards fusionnés de la politique ET de sa référence,
            # puis vérifier que seuls les tokens de la politique reçoivent un gradient.
            batch = next(iter(experiment.trainer.get_train_dataloader()))
            loss = experiment.trainer.compute_loss(experiment.trainer.model, batch)
            self.assertTrue(torch.isfinite(loss).item())
            torch.testing.assert_close(loss.detach(), torch.tensor(0.6931472))
            loss.backward()
            self.assertGreater(tokens.trainable_tokens_delta["default"].grad.abs().sum().item(), 0)
            self.assertIsNone(tokens.trainable_tokens_delta["ref"].grad)
            self.assertTrue(
                all(
                    not parameter.requires_grad
                    for name, parameter in experiment.model.named_parameters()
                    if ".ref." in name
                )
            )

            with self.assertRaises(FileExistsError):
                # Assembler le modèle, les données et les réglages dans l’entraîneur.
                experiment.create_trainer()

    @patch("transformers.AutoModelForCausalLM.from_pretrained")
    def test_prepare_only_creates_reproducible_manifest_without_model(self, load_model):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            output = Path(directory) / "preparation"
            data = Path(directory) / "dataset"

            # Créer le dossier de sortie s’il n’existe pas encore.
            data.mkdir()

            # Enregistrer le texte dans le fichier de sortie.
            (data / "sft.jsonl").write_text('{}\n', encoding="utf-8")
            conversations = {split: [{"messages": [{"role": "assistant", "content": "Fixture"}]}]
                             for split in ("train", "validation", "test")}
            report = {"corpus": CORPUS, "tokenizer": {"revision": "fixture"}}

            with patch.object(ProjectCorpus, "prepare_sft", return_value=(conversations, report)):
                EntrainerCli.run(["--output", str(output), "--prepare-only", "--data", str(data)])

            # Transformer le texte JSON en données utilisables par le programme.
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["corpus"], CORPUS)
            self.assertEqual(sum(manifest["effectifs"].values()), 3)
            self.assertEqual(
                manifest["revision"], manifest["preparation"]["tokenizer"]["revision"]
            )
            self.assertTrue((output / "chat_template.jinja").is_file())
            load_model.assert_not_called()

            with self.assertRaises(FileExistsError):
                EntrainerCli.run(["--output", str(output), "--prepare-only"])

    @patch("transformers.AutoModelForCausalLM.from_pretrained")
    def test_dpo_rejects_incompatible_partitioning_before_loading_weights(
        self, load_model
    ):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sft = root / "sft"

            # Créer le dossier de sortie s’il n’existe pas encore.
            sft.mkdir()

            # Enregistrer le texte dans le fichier de sortie.
            (sft / "manifest.json").write_text(
                json.dumps(
                    {
                        "corpus": CORPUS,
                        "model": MODEL,
                        "preparation": {
                            "partitionnement": {"methode": "ancien_decoupage"}
                        },
                    }
                ),
                encoding="utf-8",
            )
            experiment = DpoExperiment(DpoSettings(ROOT, sft, root / "dpo"))
            experiment.preparation_report = {"corpus": "incompatible"}

            with self.assertRaisesRegex(ValueError, "corpus"):
                experiment.load_sft_adapter()

            load_model.assert_not_called()

    def test_trial_settings_limit_training_and_validation(self):
        settings = SftSettings(ROOT, ROOT / "unused", trial_mode=True)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(
            (settings.max_steps, settings.eval_steps, settings.eval_size), (2, 1, 8)
        )

        with self.assertRaises(ValueError):
            SftSettings(ROOT, ROOT / "unused", accumulation=0)
