"""Tests des comparaisons partagées, avec modèles factices sans poids Qwen."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.supervised_fine_tuning.evaluation.generation_evaluation import (
    EvaluationGenerations,
)
from tests.fakes.modele_factice import ModeleFactice
from tests.fakes.tokenizer_factice import TokenizerFactice


class EvaluationGenerationsTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.model = ModeleFactice()
        self.tokenizer = TokenizerFactice()
        self.evaluation = EvaluationGenerations(
            self.model,
            self.tokenizer,
            "run_test",
            nom_adapte="dpo",
            system_prompt="Même système",
        )

    def test_selects_base_sft_and_dpo_and_restores_training_state(self):
        for nom, reponse in (
            ("base", "Réponse Base complète"),
            ("sft", "Réponse SFT complète"),
            ("dpo", "Réponse DPO complète"),
        ):
            with self.subTest(nom=nom):
                result = self.evaluation.generer("Question", nom=nom)
                self.assertEqual(result["reponse"], reponse)
                self.assertFalse(result["limite_atteinte"])
                self.assertEqual(self.model.active_adapter, "default")
                self.assertTrue(self.model.policy.requires_grad)
                self.assertFalse(self.model.reference.requires_grad)
                self.assertTrue(self.model.training)
                self.assertFalse(self.model.disabled)

        self.assertEqual(
            self.tokenizer.messages[0], {"role": "system", "content": "Même système"}
        )

    def test_restores_state_when_generation_fails(self):
        self.model.echouer = True

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(RuntimeError):
            self.evaluation.generer("Question", nom="sft")

        self.assertEqual(self.model.active_adapter, "default")
        self.assertTrue(self.model.policy.requires_grad)
        self.assertFalse(self.model.reference.requires_grad)
        self.assertTrue(self.model.training)

    def test_generation_limit_distinguishes_eos_at_budget(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertTrue(
            self.evaluation.generer("Question", limite=1)["limite_atteinte"]
        )
        self.assertFalse(
            self.evaluation.generer("Question", limite=2)["limite_atteinte"]
        )

    @patch("src.supervised_fine_tuning.evaluation.generation_evaluation.display")
    def test_sft_and_dpo_reuse_scenarios_csv_and_manual_scoring(self, afficher):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            self.evaluation.run = Path(directory)
            cas = [
                {
                    "id": "cas_1",
                    "question": "Question complète",
                    "reference": "référence",
                }
            ]
            dossier = self.evaluation.evaluer_cas(cas)

            # Transformer le texte JSON en données utilisables par le programme.
            captures = [json.loads(line) for line in (dossier / 'inferences.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(captures), 3)
            self.assertEqual(captures[0]['inference_input']['messages'][-1]['content'], 'Question complète')
            self.assertIn('input_ids', captures[0]['inference_input']['model_inputs'])
            revue = pd.read_csv(dossier / "revue.csv")
            self.assertNotIn("inference_input", revue.columns)
            self.assertEqual(list(revue["modele"]), ["base", "sft", "dpo"])
            self.assertTrue((revue["question"] == "Question complète").all())
            self.assertEqual(
                revue["reponse"].tolist(),
                [
                    "Réponse Base complète",
                    "Réponse SFT complète",
                    "Réponse DPO complète",
                ],
            )
            self.assertIsNone(self.evaluation.synthetiser_revue(dossier))
            protocole = json.loads(
                (dossier / "protocole.json").read_text(encoding="utf-8")
            )
            self.assertEqual(protocole["system_prompt"], "Même système")
            self.assertEqual(protocole["modeles"]["sft"], "ref")

            for critere in self.evaluation.CRITERES:
                revue[critere] = 2

            revue["erreur_critique"] = 0
            revue.to_csv(dossier / "revue.csv", index=False)
            resultat = self.evaluation.synthetiser_revue(dossier)
            self.assertTrue((resultat["score_moyen_sur_8"] == 8).all())
            self.assertTrue((dossier / "synthese.csv").exists())

    @patch("src.supervised_fine_tuning.evaluation.generation_evaluation.display")
    def test_demo_tables_also_work_without_reference_adapter(self, afficher):
        evaluation = EvaluationGenerations(
            ModeleFactice(reference=False), self.tokenizer, "run_test", nom_adapte="sft"
        )
        comparaison, completions = evaluation.comparer_demo()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(list(comparaison.columns), ["Question", "Modèle", "Réponse"])
        self.assertEqual(len(comparaison), 10)
        self.assertFalse(comparaison.duplicated(["Question", "Modèle"]).any())
        self.assertEqual(set(comparaison["Modèle"]), {"base", "sft"})
        self.assertEqual(len(completions), 4)

    def test_real_peft_adapter_selection_restores_flags(self):
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from src.supervised_fine_tuning.data.clinical_corpus import ClinicalData

        tokenizer = ClinicalData.create_tokenizer()
        base = Qwen3ForCausalLM(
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
        config = LoraConfig(
            r=2, lora_alpha=4, target_modules="all-linear", task_type="CAUSAL_LM"
        )
        model = get_peft_model(base, config)
        model.add_adapter("ref", config)
        model.set_adapter("default")
        flags = {name: p.requires_grad for name, p in model.named_parameters()}
        evaluation = EvaluationGenerations(
            model, tokenizer, "run_test", nom_adapte="dpo"
        )

        for nom in ("base", "sft", "dpo"):
            result = evaluation.generer("Question de test", nom=nom, limite=1)
            self.assertEqual(result["tokens_generes"], 1)
            self.assertEqual(model.active_adapter, "default")
            self.assertEqual(
                flags, {name: p.requires_grad for name, p in model.named_parameters()}
            )
            self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
