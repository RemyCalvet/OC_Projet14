"""Contrôles des masques avec le vrai tokenizer local, sans poids du modèle."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from src.supervised_fine_tuning.data.conversation_data import ConversationData


def tokenizer_local():
    from transformers import PreTrainedTokenizerFast

    from src.supervised_fine_tuning.data.clinical_corpus import CHAT_TEMPLATE

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file="data/tokenizer/qwen3-base.json",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
    )
    tokenizer.chat_template = CHAT_TEMPLATE

    return tokenizer


class SFTTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.messages = [
            dict(role="user", content="Que signifie fièvre ?"),
            dict(role="assistant", content="Une température élevée."),
        ]

    @unittest.skipUnless(
        find_spec("transformers") and Path("data/tokenizer/qwen3-base.json").exists(),
        "Extra sft et tokenizer requis",
    )
    def test_masque_reponse_et_fin(self):
        tokenizer = tokenizer_local()
        enc = ConversationData.validate_assistant_mask(self.messages, tokenizer, 2048)
        reponse = tokenizer.decode(
            [t for t, m in zip(enc["input_ids"], enc["assistant_masks"]) if m]
        )

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertNotIn("fièvre", reponse)
        self.assertIn("température élevée.", reponse)
        self.assertIn("<|im_end|>", reponse)

        with self.assertRaises(ValueError):
            # Vérifier que seules les réponses attendues servent au calcul de la perte.
            ConversationData.validate_assistant_mask(self.messages, tokenizer, 3)

    def test_fuite_prompt_meme_si_reponse_change(self):
        autre = [self.messages[0], dict(role="assistant", content="Autre réponse")]

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            # Vérifier que les mêmes cas ne passent pas d’une partition à une autre.
            ConversationData.validate_split_separation(
                dict(train=[dict(messages=self.messages)], test=[dict(messages=autre)])
            )

    def test_reponse_absente(self):
        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            ConversationData.serialize_messages(self.messages[:1])


    @unittest.skipUnless(
        find_spec("trl") and Path("data/tokenizer/qwen3-base.json").exists(),
        "Extra sft et tokenizer requis",
    )
    def test_integration_trl_lora_cpu(self):
        # Même API que le script, avec des poids aléatoires minuscules : aucun
        # téléchargement du modèle 1.7B ni besoin de GPU pour vérifier le câblage.
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from trl import SFTConfig, SFTTrainer

        tokenizer = tokenizer_local()
        model = Qwen3ForCausalLM(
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
        dataset = Dataset.from_list([dict(messages=self.messages)])

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with tempfile.TemporaryDirectory() as dossier:
            # Préparer l’entraîneur avec le modèle, les données et les réglages SFT.
            trainer = SFTTrainer(
                model=model,
                processing_class=tokenizer,
                train_dataset=dataset,
                eval_dataset={"validation": dataset, "test": dataset},
                peft_config=LoraConfig(
                    r=2,
                    lora_alpha=4,
                    target_modules="all-linear",
                    task_type="CAUSAL_LM",
                ),
                args=SFTConfig(
                    output_dir=dossier,
                    use_cpu=True,
                    bf16=False,
                    fp16=False,
                    assistant_only_loss=True,
                    packing=False,
                    max_length=2048,
                    gradient_checkpointing=False,
                    max_steps=1,
                    per_device_train_batch_size=1,
                    report_to="none",
                    save_strategy="no",
                    dataloader_pin_memory=False,
                ),
            )
            exemple = trainer.train_dataset[0]
            batch = trainer.data_collator([exemple])

            # TRL récent matérialise directement labels et retire assistant_masks.
            masque_attendu = ConversationData.validate_assistant_mask(self.messages, tokenizer, 2048)[
                "assistant_masks"
            ]

            for label, masque in zip(batch["labels"][0].tolist(), masque_attendu):
                if not masque:
                    self.assertEqual(label, -100)

            self.assertTrue(
                all(
                    "lora_" in n
                    for n, p in trainer.model.named_parameters()
                    if p.requires_grad
                )
            )
            validation = trainer.eval_dataset["validation"]
            trainer.eval_dataset = validation

            # Lancer l’entraînement du modèle avec la configuration préparée.
            resultat = trainer.train()
            self.assertTrue(torch.isfinite(torch.tensor(resultat.training_loss)))
            metrics = trainer.evaluate(validation)
            self.assertIn("eval_loss", metrics)
            trainer.save_model(str(Path(dossier) / "LORA"))
            self.assertTrue(
                (Path(dossier) / "LORA" / "adapter_config.json").exists()
            )


if __name__ == "__main__":
    unittest.main()
