"""Régression : apprendre EOS malgré les vecteurs ChatML initialement identiques."""

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from peft import PeftModel, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.supervised_fine_tuning.audit.sft_termination_audit import SftTerminationAudit
from src.supervised_fine_tuning.training.sft_experiment import SftExperiment
from src.supervised_fine_tuning.training.token_head_compatibility import ensure_token_head_bias


class DialogueTokenTrainingTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        torch.manual_seed(42)
        self.config = Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, tie_word_embeddings=True, eos_token_id=11, pad_token_id=0,
        )
        self.tokenizer = SimpleNamespace(
            convert_tokens_to_ids=Mock(return_value=[10, 11]), eos_token_id=11
        )
        base = Qwen3ForCausalLM(self.config).eval()

        with torch.no_grad():
            base.get_input_embeddings().weight[11].copy_(base.get_input_embeddings().weight[10])
            base.get_input_embeddings().weight[12].copy_(base.get_input_embeddings().weight[10])

        self.initial = copy.deepcopy(base.state_dict())
        self.inputs = torch.tensor([[1, 10, 2, 3]])

        with torch.no_grad():
            self.baseline = base(self.inputs).logits.clone()

        self.experiment = SftExperiment.__new__(SftExperiment)
        self.experiment.settings = SimpleNamespace(lora_rank=2)
        self.experiment.tokenizer = self.tokenizer
        self.experiment.configure_lora()
        self.model = get_peft_model(base, self.experiment.lora)

    def _learn_eos(self):
        self.model.eval()
        optimizer = torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad], lr=0.1)

        for _ in range(3):
            optimizer.zero_grad()
            logits = self.model(self.inputs).logits[:, -1, :]
            torch.nn.functional.cross_entropy(logits, torch.tensor([11])).backward()
            optimizer.step()

    def test_eos_becomes_distinct_and_disabling_adapter_recovers_exact_base(self):
        report = SftTerminationAudit.audit_token_adapter(self.model, self.tokenizer)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["parametres"], 32)
        self._learn_eos()

        with torch.no_grad():
            logits = self.model(self.inputs).logits

        self.assertGreater(float(logits[0, -1, 11]), float(logits[0, -1, 12]))

        with torch.no_grad():
            generated = self.model.generate(
                self.inputs, max_new_tokens=4, do_sample=False,
                eos_token_id=11, pad_token_id=0, repetition_penalty=1.1,
            )

        self.assertEqual(generated[0, self.inputs.shape[1]:].tolist(), [11])
        self.assertFalse(torch.equal(
            self.model.get_output_embeddings().weight[10], self.model.get_output_embeddings().weight[11]
        ))

        with self.model.disable_adapter(), torch.no_grad():
            torch.testing.assert_close(self.model(self.inputs).logits, self.baseline, rtol=0, atol=0)

        self.experiment.trainer = SimpleNamespace(model=self.model)
        self.experiment.evaluate_dataset = Mock(return_value={"validation_base_loss": 2.0})
        result = self.experiment.compare_baseline([], "validation", {"validation_loss": 1.0})
        self.assertEqual(result["comparaison"]["gain_loss_pct"], 50.0)
        self.model.get_input_embeddings().token_adapter.base_layer.weight.requires_grad_(True)

        with self.assertRaisesRegex(RuntimeError, "hors adaptateurs"):
            self.experiment.compare_baseline([], "validation", {"validation_loss": 1.0})

    def test_save_reload_and_reference_adapter_preserve_tokens_and_logits(self):
        self._learn_eos()

        with torch.no_grad():
            expected = self.model(self.inputs).logits

        with TemporaryDirectory() as directory:
            # Enregistrer les éléments appris pour pouvoir les recharger plus tard.
            self.model.save_pretrained(Path(directory))
            fresh = Qwen3ForCausalLM(self.config)
            fresh.load_state_dict(self.initial)
            restored = PeftModel.from_pretrained(fresh, directory, is_trainable=True).eval()
            SftTerminationAudit.audit_token_adapter(restored, self.tokenizer)

            # Effectuer le calcul sans mémoriser les gradients d’entraînement.
            with torch.no_grad():
                torch.testing.assert_close(restored(self.inputs).logits, expected)

            # Charger l’adaptateur qui contient les ajustements appris à l’entraînement.
            restored.load_adapter(directory, adapter_name="ref", is_trainable=False)

            # Activer l’adaptateur demandé pour les prochains calculs.
            restored.set_adapter("ref")

            # Effectuer le calcul sans mémoriser les gradients d’entraînement.
            with torch.no_grad():
                torch.testing.assert_close(restored(self.inputs).logits, expected)

            # Utiliser le modèle de base sans appliquer les ajustements de l’adaptateur.
            with restored.disable_adapter(), torch.no_grad():
                torch.testing.assert_close(restored(self.inputs).logits, self.baseline, rtol=0, atol=0)

    def test_audit_rejects_frozen_dialogue_tokens(self):
        base = Qwen3ForCausalLM(self.config)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "entraînables"):
            SftTerminationAudit.audit_token_adapter(base, self.tokenizer)

    def test_fused_head_preserves_loss_token_gradients_and_disabled_baseline(self):
        from trl.trainer.utils import add_fused_lm_head

        ensure_token_head_bias(self.model)
        ensure_token_head_bias(self.model)  # Idempotent.
        add_fused_lm_head(self.model.get_base_model())
        labels = torch.tensor([[-100, -100, 3, 11]])
        self.model.eval()
        expected = self.model(self.inputs, labels=labels).loss
        fused = self.model(self.inputs, labels=labels, fused_lm_head=True).loss
        torch.testing.assert_close(fused, expected)
        fused.backward()
        delta = self.model.get_input_embeddings().token_adapter.trainable_tokens_delta["default"]

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIsNotNone(delta.grad)
        self.assertGreater(delta.grad.abs().sum().item(), 0)
        self.assertIsNone(self.model.get_output_embeddings().original_module.weight.grad)
        self._learn_eos()

        with self.model.disable_adapter(), torch.no_grad():
            standard = self.model(self.inputs, labels=labels).loss
            disabled = self.model(self.inputs, labels=labels, fused_lm_head=True).loss
            torch.testing.assert_close(disabled, standard)
            torch.testing.assert_close(self.model(self.inputs).logits, self.baseline, rtol=0, atol=0)
