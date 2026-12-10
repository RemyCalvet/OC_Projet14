"""Vérifier le contrat de tokenisation DPO aux frontières sensibles aux fusions BPE."""

import unittest
from types import SimpleNamespace
from datasets import Dataset
from src.supervised_fine_tuning.data.clinical_corpus import ClinicalData
from src.supervised_fine_tuning.training.stable_dpo_trainer import StableDpoTrainer


class StableDpoTrainerTests(unittest.TestCase):
    def test_tokenized_dataset_preserves_prompt_and_complete_text(self):
        tokenizer = ClinicalData.create_tokenizer()
        pair = {'prompt': [{'role': 'user', 'content': 'Question'}],
                'chosen': [{'role': 'assistant', 'content': '\n\nRéponse préférée.'}],
                'rejected': [{'role': 'assistant', 'content': ' Autre réponse.'}]}
        trainer = StableDpoTrainer.__new__(StableDpoTrainer)
        dataset = Dataset.from_list([pair, pair])
        prepared = trainer._prepare_dataset(dataset, tokenizer, SimpleNamespace(max_length=None), 'test')

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(prepared), 2)
        prompt = tokenizer.apply_chat_template(pair['prompt'], tokenize=False, add_generation_prompt=True)
        self.assertEqual(prepared[0]['prompt_ids'], tokenizer.encode(prompt, add_special_tokens=False))

        for field in ('chosen', 'rejected'):
            text = tokenizer.decode(prepared[0]['prompt_ids'] + prepared[0][field + '_ids'], skip_special_tokens=False)

            # Mettre les messages au format de dialogue attendu par le modèle.
            self.assertEqual(text, tokenizer.apply_chat_template(pair['prompt'] + pair[field], tokenize=False))

        with self.assertRaisesRegex(ValueError, 'Limite DPO'):
            StableDpoTrainer.tokenize_pair(pair, tokenizer, max_length=1)
