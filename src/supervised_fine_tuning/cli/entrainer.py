"""SFT LoRA de Qwen3 Base : python -m src.supervised_fine_tuning.cli.entrainer --help."""

import argparse
from pathlib import Path

from ..configuration.token_settings import TokenSettings


class EntrainerCli:
    """Traduire les arguments CLI vers la même expérience que le notebook."""

    @staticmethod
    def parse_arguments(argv=None):
        """Lire les paramètres CLI sans importer la pile d’entraînement ni charger de poids."""

        # Définir les paramètres que l’utilisateur peut fournir en ligne de commande.
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument(
            "--data",
            type=Path,
            default=Path(__file__).resolve().parents[3] / "data/processed_training/sft_stratifie",
            help="Dossier contenant sft.jsonl relu et son manifeste de sélection ; aucun DPO requis",
        )
        p.add_argument(
            "--output", type=Path,
            default=Path(__file__).resolve().parents[3] / "runs/clinical_triage_sft/current",
            help="Export courant ou dossier distinct pour une expérience isolée"
        )
        p.add_argument("--epochs", type=float, default=3)
        p.add_argument("--max-length", type=int, default=TokenSettings.load(Path(__file__).resolve().parents[3]).max_tokens)
        p.add_argument("--batch-size", type=int, default=1)
        p.add_argument("--accumulation", type=int, default=16)
        p.add_argument("--eval-steps", type=int, default=50)
        p.add_argument("--learning-rate", type=float, default=2e-4)
        p.add_argument("--rank", type=int, default=16)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument(
            "--eval-size",
            type=int,
            default=250,
            help="Sous-échantillon fixe de validation",
        )
        p.add_argument(
            "--max-steps", type=int, default=-1, help="2 pour un essai court"
        )
        p.add_argument(
            "--revision",
            default=None,
            help="Commit HF ; par défaut celui du rapport de préparation",
        )
        p.add_argument(
            "--prepare-only",
            action="store_true",
            help="Vérifier les données sans charger les poids",
        )
        p.add_argument("--no-early-stopping", action="store_true")
        p.add_argument(
            "--validation-patience",
            type=int,
            default=3,
            help="Évaluations sans progrès",
        )
        p.add_argument(
            "--train-patience", type=int, default=150, help="Mises à jour sans progrès"
        )
        p.add_argument(
            "--train-window",
            type=int,
            default=50,
            help="Mesures par moyenne de loss train",
        )
        p.add_argument("--early-stop-min-steps", type=int, default=100)
        p.add_argument("--early-stop-min-delta", type=float, default=0.001)

        # Lire les paramètres donnés au lancement du programme.
        return p.parse_args(argv)

    @classmethod
    def run(cls, argv=None):
        """Préparer uniquement les données ou dérouler les étapes d'entraînement."""

        args = cls.parse_arguments(argv)

        # Les imports coûteux sont différés : --help ne charge aucun modèle.
        from ..configuration.sft_settings import SftSettings
        from ..training.sft_experiment import SftExperiment

        root = Path(__file__).resolve().parents[3]
        settings = SftSettings(
            root=root,
            data_directory=args.data,
            output=args.output,
            seed=args.seed,
            revision=args.revision,
            max_length=args.max_length,
            epochs=args.epochs,
            batch_size=args.batch_size,
            accumulation=args.accumulation,
            eval_steps=args.eval_steps,
            learning_rate=args.learning_rate,
            lora_rank=args.rank,
            eval_size=args.eval_size,
            max_steps=args.max_steps,
            early_stopping=not args.no_early_stopping,
            stopping_parameters={
                "patience_validation": args.validation_patience,
                "patience_train": args.train_patience,
                "fenetre_train": args.train_window,
                "min_steps": args.early_stop_min_steps,
                "delta_validation": args.early_stop_min_delta,
                "delta_train": args.early_stop_min_delta,
            },
        )
        experiment = SftExperiment(settings)

        # Préparer et vérifier les données avant de charger le modèle.
        experiment.prepare_data()

        if args.prepare_only:
            experiment.save_preparation_manifest()
            print("Données et masques vérifiés. Aucun poids chargé.")

            return

        # Charger le modèle nécessaire aux calculs.
        experiment.load_model()

        # Configurer les paramètres de l’adaptateur qui seront entraînés.
        experiment.configure_lora()

        # Préparer les réglages utilisés pendant l’entraînement.
        experiment.configure_training()

        # Assembler le modèle, les données et les réglages dans l’entraîneur.
        experiment.create_trainer()
        experiment.before_metrics = experiment.evaluate_dataset(
            experiment.prepared_validation, "validation_avant"
        )

        # Lancer l’entraînement du modèle avec la configuration préparée.
        experiment.train()
        experiment.evaluate_validation()
        experiment.test_metrics = experiment.evaluate_dataset(
            experiment.prepared_test, "test_final"
        )

        # Exporter l’adaptateur entraîné et les informations nécessaires à sa réutilisation.
        experiment.export_adapter()


if __name__ == "__main__":
    EntrainerCli.run()
