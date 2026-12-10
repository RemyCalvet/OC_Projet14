"""Stratification par cas : volumes, proportions et absence de fuite transitive."""

from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.supervised_fine_tuning.configuration.sft_dataset_plan import SftDatasetPlan
from src.supervised_fine_tuning.data.stratified_sft_selector import StratifiedSftSelector
from src.supervised_fine_tuning.data.source_provenance import SourceProvenance


class StratifiedSftSelectorTests(unittest.TestCase):
    def test_all_source_test_records_can_form_grouped_training_without_leakage(self):
        plan = SftDatasetPlan(160, 42, {"triage": 75, "clinical_analysis": 12.5, "medical_question": 12.5},
                              {"URGENCE_VITALE": 1, "URGENCE_MODEREE": 1, "CONSULTATION_DIFFEREE": 1})
        rows = []

        for level in plan.priorities:
            for index in range(40):
                group = f"{level}-{index}"

                # Rattacher l’enregistrement à son identité dans le corpus source.
                identity = AnnotationIdentity.from_record("MediQAl", "test.json", {"id": group})

                for task in ("triage", "clinical_analysis", "medical_question"):
                    rows.append({"identity": identity, "group_id": group, "split": "test", "statut": "ia",
                                 "user": f"{group}-{task}", "answer": "Réponse", "task": task,
                                 "niveau_urgence": level if task == "triage" else None})

        selector = StratifiedSftSelector(plan)
        selected, report = selector.select(rows, drafts=True)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertGreaterEqual(report["partitions"]["train"]["total"], 120)
        owners = {}

        for row in selected:
            self.assertEqual(row["source_split"], "test")
            self.assertEqual(owners.setdefault(row["group_id"], row["split"]), row["split"])

        for split in ("train", "validation", "test"):
            subset = [row for row in selected if row["split"] == split]
            self.assertTrue(subset)
            counts = Counter(row["task"] for row in subset)
            self.assertEqual(counts["triage"] * 4, len(subset) * 3)
            self.assertEqual(counts["medical_question"] * 8, len(subset))

        again, _ = selector.select(list(reversed(rows)), drafts=True)
        self.assertEqual(selected, again)

    def test_scarce_priority_does_not_reduce_other_categories(self):
        plan = SftDatasetPlan(5000, 42,
                              {"triage": 75, "clinical_analysis": 12.5, "medical_question": 12.5},
                              {"URGENCE_VITALE": 1, "URGENCE_MODEREE": 1, "CONSULTATION_DIFFEREE": 1})
        rows = []

        for category, count in zip((*plan.priorities, "clinical_analysis", "medical_question"), (94, 116, 49, 75, 750)):
            for index in range(count):
                identifier = f"{category}-{index}"

                # Rattacher l’enregistrement à son identité dans le corpus source.
                rows.append({"identity": AnnotationIdentity.from_record("MediQAl", "test.json", {"id": identifier}),
                             "group_id": identifier, "split": "test", "statut": "ia", "user": identifier,
                             "answer": "Réponse", "task": "triage" if category in plan.priorities else category,
                             "niveau_urgence": category if category in plan.priorities else None})

        selected, report = StratifiedSftSelector(plan).select(rows, drafts=True)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(selected), len(rows) - 125)
        self.assertEqual(report["ecartes_equilibrage"], 125)
        self.assertEqual(sum(row['task'] == 'medical_question' for row in selected), 625)
        StratifiedSftSelector(plan).validate_selected(selected, drafts=True)
        global_triage = sum(row["task"] == "triage" for row in selected) / len(selected)

        for split in ("train", "validation", "test"):
            subset = [row for row in selected if row["split"] == split]
            self.assertAlmostEqual(len(subset) / len(selected), StratifiedSftSelector.RATIOS[split] / 100, delta=0.02)
            self.assertAlmostEqual(sum(row["task"] == "triage" for row in subset) / len(subset), global_triage, delta=0.03)

    def test_repartition_requires_authentic_original_split(self):
        raw = {"id": "source-fixture"}
        identity = AnnotationIdentity.from_record("MediQAl", "test.json", raw)
        row = {"identity": identity, "split": "train", "source_split": "test"}
        module = "src.supervised_fine_tuning.data.source_provenance"

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch(module + ".SourceIdentityAudit") as audit, patch(module + ".AnnotationSources.create"), patch(
                module + ".AnnotationIdentity.iterate_records", return_value=[(1, raw, identity)]):
            audit.return_value.files.return_value = [("MediQAl", None, Path("test.json"), None)]
            self.assertTrue(SourceProvenance.validate(Path("."), [row], allow_repartition=True))

            with self.assertRaisesRegex(ValueError, "partition source"):
                SourceProvenance.validate(Path("."), [row])

            with self.assertRaisesRegex(ValueError, "origine"):
                SourceProvenance.validate(Path("."), [row | {"source_split": "train"}], allow_repartition=True)
