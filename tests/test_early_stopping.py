"""Déclenchement, patience et sauvegarde de l'arrêt anticipé."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from transformers import TrainerControl

from src.supervised_fine_tuning.callbacks.early_stopping import ArretAnticipe
from tests.fakes.constant_loss_model import ConstantLossModel


class EarlyStoppingTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.state = SimpleNamespace(global_step=0, is_world_process_zero=False)
        self.control = TrainerControl()
        self.callback = ArretAnticipe(
            patience_validation=3,
            fenetre_train=2,
            patience_train=6,
            min_steps=2,
            delta_train=0.01,
        )

    def evaluer(self, step, loss):
        self.state.global_step = step
        self.callback.on_evaluate(
            None, self.state, self.control, metrics={"eval_loss": loss}
        )

    def test_validation_waits_for_patience(self):
        for step, loss in ((2, 0.5), (4, 0.51), (6, 0.52)):
            self.evaluer(step, loss)
            self.assertFalse(self.control.should_training_stop)

        self.evaluer(8, 0.53)
        self.assertTrue(self.control.should_training_stop)
        self.assertTrue(self.control.should_save)
        self.assertIn("validation", self.callback.motif)

    def test_significant_improvement_resets_validation_patience(self):
        for step, loss in ((2, 0.5), (4, 0.51), (6, 0.52), (8, 0.4), (10, 0.41)):
            self.evaluer(step, loss)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertFalse(self.control.should_training_stop)
        self.assertEqual(self.callback.evaluations_sans_progres, 1)

    def test_train_plateau_uses_optimizer_steps_and_requests_evaluation(self):
        for step in range(1, 9):
            self.state.global_step = step
            self.callback.on_log(None, self.state, self.control, logs={"loss": 0.4})
            self.assertEqual(self.control.should_training_stop, step == 8)

        self.assertTrue(self.control.should_evaluate)
        self.assertTrue(self.control.should_save)
        self.assertEqual(self.callback.bilan()["etape"], 8)

    def test_continuous_learning_and_eval_logs_do_not_stop_train(self):
        for step in range(1, 15):
            self.state.global_step = step
            self.callback.on_log(
                None, self.state, self.control, logs={"loss": 2 / step}
            )
            self.callback.on_log(
                None, self.state, self.control, logs={"eval_loss": 2.0}
            )

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertFalse(self.control.should_training_stop)

    def test_warmup_and_small_improvements(self):
        self.callback = ArretAnticipe(
            patience_validation=2, min_steps=10, delta_validation=0.01
        )
        self.evaluer(1, 0.5)
        self.evaluer(2, 0.6)
        self.evaluer(3, 0.7)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertFalse(self.control.should_training_stop)
        self.evaluer(10, 0.495)
        self.evaluer(20, 0.494)
        self.assertTrue(self.control.should_training_stop)

    def test_duplicate_train_log_is_not_a_second_measurement(self):
        self.state.global_step = 2

        for _ in range(4):
            self.callback.on_log(None, self.state, self.control, logs={"loss": 0.4})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(self.callback.pertes_train), 1)
        self.assertFalse(self.control.should_training_stop)

    def test_trainer_evaluates_saves_and_restores_on_unscheduled_plateau(self):
        from transformers import Trainer, TrainingArguments

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            callback = ArretAnticipe(fenetre_train=1, patience_train=2, min_steps=0)
            data = [{"input_ids": [1], "labels": [1]}] * 8
            trainer = Trainer(
                model=ConstantLossModel(),
                train_dataset=data,
                eval_dataset=data,
                callbacks=[callback],
                args=TrainingArguments(
                    output_dir=directory,
                    use_cpu=True,
                    bf16=False,
                    fp16=False,
                    max_steps=10,
                    logging_steps=1,
                    eval_strategy="steps",
                    eval_steps=100,
                    save_strategy="steps",
                    save_steps=100,
                    load_best_model_at_end=True,
                    metric_for_best_model="eval_loss",
                    greater_is_better=False,
                    per_device_train_batch_size=1,
                    per_device_eval_batch_size=1,
                    report_to="none",
                    disable_tqdm=True,
                    dataloader_pin_memory=False,
                ),
            )

            # Lancer l’entraînement du modèle avec la configuration préparée.
            trainer.train()
            self.assertEqual(trainer.state.global_step, 3)
            self.assertIsNotNone(trainer.state.best_model_checkpoint)
            self.assertTrue(Path(trainer.state.best_model_checkpoint).is_dir())
            self.assertEqual(trainer.state.best_metric, 1.0)
            self.assertTrue(callback.bilan()["arret_anticipe"])


if __name__ == "__main__":
    unittest.main()
