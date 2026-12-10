"""Garanties des services partagés entre les différents parcours du projet."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.common.files.json_file import JsonFile
from src.common.generation.chat_messages import ChatMessages
from src.common.partitioning.connected_components import ConnectedComponents
from src.common.text.text_normalizer import TextNormalizer
from src.feature_engineering.base.datasets.base.dataset_loader import Dataset
from src.feature_engineering.implementations.frenchmedmcqa.french_med_mcqa_dataset import FrenchMedMCQADataset
from src.feature_engineering.implementations.mediqal.mediqal_dataset import MediQAlDataset
from src.feature_engineering.implementations.medquad.medquad_dataset import MedQuADDataset
from src.feature_engineering.implementations.ultramedicalpreference.ultramedical_preference_dataset import \
    UltraMedicalPreferenceDataset
from src.supervised_fine_tuning.training.base.training_experiment import TrainingExperiment


class CommonContractsTests(unittest.TestCase):
    """Exercer les cas limites qui peuvent affecter plusieurs consommateurs à la fois."""

    def test_connected_groups_propagate_late_priority_through_indirect_links(self):
        components = ConnectedComponents()

        # Construire deux groupes, puis les relier après l'arrivée de la priorité test.
        components.connect([None, "raw"], priority=0)
        components.connect(["masked", "evaluation"], priority=2)
        components.connect(["raw", "masked"], priority=1)

        self.assertEqual(components.root(None), components.root("evaluation"))
        self.assertEqual(components.priority(None), 2)
        self.assertEqual(components.priority("raw"), 2)

        with self.assertRaises(ValueError):
            components.connect([])

    def test_normalization_composes_unicode_without_removing_medical_punctuation(self):
        self.assertEqual(TextNormalizer.normalize("  FIE\u0300VRE\t38,5 °C\n"), "fièvre 38,5 °c")
        self.assertNotEqual(TextNormalizer.normalize("fièvre"), TextNormalizer.normalize("fievre"))

    def test_json_lines_keep_physical_line_numbers_and_optional_empty_lines(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text('{"id": 1}\n\n{"id": 2}\n', encoding="utf-8")

            self.assertEqual(list(JsonFile.read_lines(path, skip_empty=True)), [{"id": 1}, {"id": 2}])

            with self.assertRaisesRegex(ValueError, "ligne 2"):
                list(JsonFile.read_lines(path))

            path.write_text('{"id": 1}\n[]\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "ligne 2.*Objet JSON"):
                list(JsonFile.read_lines(path))

    def test_json_documents_preserve_unicode_and_explicit_path_serialization(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            JsonFile.write(path, {"description": "Évaluation", "source": Path("corpus")}, default=str)

            self.assertEqual(JsonFile.read(path), {"description": "Évaluation", "source": "corpus"})
            self.assertIn("Évaluation", path.read_text(encoding="utf-8"))

    def test_chat_messages_preserve_text_and_do_not_share_mutable_state(self):
        messages = ChatMessages.build(" Question ", system_prompt="Consigne", answer="")
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant"])
        self.assertEqual(messages[1]["content"], " Question ")
        self.assertEqual(messages[-1]["content"], "")

        messages[0]["content"] = "Modifiée"
        self.assertEqual(ChatMessages.build("Autre"), [{"role": "user", "content": "Autre"}])

    def test_file_datasets_resolve_their_own_default_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            for dataset_type in (MediQAlDataset, FrenchMedMCQADataset, MedQuADDataset, UltraMedicalPreferenceDataset):
                with self.subTest(dataset=dataset_type.__name__):
                    dataset = dataset_type(source_root=root)
                    self.assertIsInstance(dataset, Dataset)
                    self.assertEqual(dataset.input_directory, (root / dataset_type.DIRECTORY_NAME).resolve())
                    self.assertEqual(dataset_type(root, source_root=root).input_directory, root.resolve())

    def test_training_experiment_requires_a_concrete_workflow(self):
        with self.assertRaises(TypeError):
            TrainingExperiment(None)
