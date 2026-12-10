"""Chargement par lots et normalisation des enregistrements FrenchMedMCQA."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.feature_engineering.base.datasets.base.dataset_loader import Dataset
from src.feature_engineering.implementations.frenchmedmcqa.french_med_mcqa_dataset import (
    FrenchMedMCQADataset,
)


class DatasetTests(unittest.TestCase):
    def test_dataset_is_abstract(self):
        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(TypeError):
            Dataset("unused")

    def test_parquet_batches_normalize_labels_and_missing_subject(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train.parquet"
            records = [
                {"question": "Énoncé", "correct_answers": [0, 4], "subject_name": None}
            ] * 3
            pq.write_table(pa.Table.from_pylist(records), path)
            dataset = FrenchMedMCQADataset(root, source_root=root, batch_size=2)
            batches = list(dataset.load_dataframes(path))
            self.assertTrue(all(isinstance(batch, pd.DataFrame) for batch in batches))
            self.assertEqual([len(batch) for batch in batches], [2, 1])
            loaded = list(dataset.iterate_records(path))
            self.assertEqual([number for number, _ in loaded], [1, 2, 3])
            self.assertEqual(loaded[0][1], records[0])
            self.assertIsInstance(loaded[0][1]["correct_answers"], list)

    def test_jsonl_keeps_string_content_and_uses_batches(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train.jsonl"
            records = [
                {"question": "001", "correct_answers": [0]},
                {"question": "2026-01-02", "correct_answers": [1]},
            ]

            # Enregistrer le texte dans le fichier de sortie.
            path.write_text(
                "\n".join(json.dumps(row) for row in records), encoding="utf-8"
            )
            dataset = FrenchMedMCQADataset(root, source_root=root, batch_size=1)
            self.assertEqual([row for _, row in dataset.iterate_records(path)], records)

    def test_invalid_batch_size(self):
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                FrenchMedMCQADataset(batch_size=size)


if __name__ == "__main__":
    unittest.main()
