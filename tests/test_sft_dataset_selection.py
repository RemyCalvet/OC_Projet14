"""Contrôler les 5000 exemples, les quotas cliniques et l'absence de remplissage artificiel."""

import unittest
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
from unittest.mock import Mock, patch

from src.supervised_fine_tuning.configuration.sft_dataset_plan import SftDatasetPlan
from src.supervised_fine_tuning.data.sft_dataset_selector import SftDatasetSelector
from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.supervised_fine_tuning.data.assistant_token_statistics import AssistantTokenStatistics
from src.supervised_fine_tuning.cli.preparer_projet import PreparerProjetCli
from src.supervised_fine_tuning.data.project_corpus import ProjectCorpus


class SftDatasetSelectionTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.plan = SftDatasetPlan(5000, 42,
                                   {"triage": 75, "clinical_analysis": 12.5, "medical_question": 12.5},
                                   {"URGENCE_VITALE": 1, "URGENCE_MODEREE": 1, "CONSULTATION_DIFFEREE": 1})

    def test_decimal_weights_are_proportional_with_stable_rounding(self):
        plan = replace(self.plan, priorities={
            "URGENCE_VITALE": 1.75, "URGENCE_MODEREE": 1, "CONSULTATION_DIFFEREE": 1})

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(plan.bucket_quotas(), {"URGENCE_VITALE": 1750, "URGENCE_MODEREE": 1000,
                                                "CONSULTATION_DIFFEREE": 1000, "clinical_analysis": 625,
                                                "medical_question": 625})
        self.assertEqual(sum(plan.bucket_quotas().values()), 5000)
        scaled = replace(plan, priorities={"URGENCE_VITALE": 7, "URGENCE_MODEREE": 4, "CONSULTATION_DIFFEREE": 4})
        self.assertEqual(plan.bucket_quotas(), scaled.bucket_quotas())

    def test_invalid_priority_weights_are_rejected(self):
        for weight in (0, -1, True, "1.75", float("nan"), float("inf")):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "positifs et finis"):
                # Remplacer le fichier cible par le fichier préparé.
                replace(self.plan, priorities={
                    "URGENCE_VITALE": weight, "URGENCE_MODEREE": 1, "CONSULTATION_DIFFEREE": 1})

    @staticmethod
    def record(number, bucket):
        """Construire un exemple technique distinct, sans contenu clinique."""

        task = "triage" if bucket.startswith(("URGENCE", "CONSULTATION")) else bucket

        # Rattacher l’enregistrement à son identité dans le corpus source.
        return {"identity": AnnotationIdentity.from_record("MediQAl", "train.json", {"id": str(number)}),
                "task": task, "user": f"Fixture {number}", "answer": f"Réponse {number}",
                "group_id": str(number), "split": "train", "statut": "ok", "question_type": "qcm",
                "observations_verifiees": True, "justification_verifiee": True,
                "niveau_urgence": bucket if task == "triage" else None}

    def test_equal_priority_weights_split_5000_examples_evenly(self):
        plan = self.plan

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(plan.task_quotas(), {"triage": 3750, "clinical_analysis": 625, "medical_question": 625})
        self.assertEqual(plan.bucket_quotas(), {"URGENCE_VITALE": 1250, "URGENCE_MODEREE": 1250,
                                                "CONSULTATION_DIFFEREE": 1250, "clinical_analysis": 625,
                                                "medical_question": 625})

    def test_selection_is_exact_reproducible_and_independent_of_input_order(self):
        for expected_triage in (
                {"URGENCE_VITALE": 1250, "URGENCE_MODEREE": 1250, "CONSULTATION_DIFFEREE": 1250},
                {"URGENCE_VITALE": 1412, "URGENCE_MODEREE": 1412, "CONSULTATION_DIFFEREE": 926}):
            with self.subTest(quotas=expected_triage):
                # Remplacer le fichier cible par le fichier préparé.
                plan = replace(self.plan, priorities=expected_triage)
                expected_quotas = expected_triage | {"clinical_analysis": 625, "medical_question": 625}
                self.assertEqual(plan.bucket_quotas(), expected_quotas)
                rows = []

                for bucket, quota in expected_quotas.items():
                    for _ in range(quota + 3):
                        rows.append(self.record(len(rows), bucket))

                # Préparer la sélection des exemples selon les quotas du projet.
                selected, report = SftDatasetSelector(plan).select(rows)
                other, _ = SftDatasetSelector(plan).select(list(reversed(rows)))
                self.assertEqual(len(selected), 5000)
                self.assertEqual(Counter(row["task"] for row in selected),
                                 {"triage": 3750, "clinical_analysis": 625, "medical_question": 625})
                self.assertEqual(Counter(row["niveau_urgence"] for row in selected if row["task"] == "triage"),
                                 expected_triage)

                # Contrôler les exemples retenus avant de les utiliser.
                SftDatasetSelector(plan).validate_selected(selected)
                self.assertEqual(selected, other)
                self.assertTrue(report["complet"])
                self.assertEqual(len({(AnnotationIdentity.key(r["identity"]), r["task"]) for r in selected}), 5000)

    def test_drafts_and_null_do_not_fill_triage_quotas(self):
        rows = [self.record(1, "URGENCE_VITALE") | {"statut": "ia"},
                self.record(2, "URGENCE_VITALE") | {"niveau_urgence": None},
                self.record(3, "URGENCE_VITALE") | {"recommandation_a_completer": True}]
        selected, report = SftDatasetSelector(self.plan).select(rows)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(selected, [])
        self.assertEqual(sum(report["disponibles"].values()), 0)
        self.assertFalse(report["complet"])

    def test_open_questions_and_qcm_share_the_same_quota(self):
        plan = self.plan
        row = self.record(12, "medical_question") | {
            "identity": AnnotationIdentity.from_record("MedQuAD", "train.json", {"question_id": "12"}),
            "question_type": "question_ouverte",
        }
        _, report = SftDatasetSelector(plan).select([row, self.record(13, "medical_question")])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["quotas"]["medical_question"], 625)
        self.assertEqual(report["disponibles"]["medical_question"], 2)

    def test_question_sampling_preserves_a_scarce_source_within_the_quota(self):
        selector = SftDatasetSelector(self.plan)
        rows = [self.record(number, "medical_question") for number in range(1000)]
        rows.append(self.record(1001, "medical_question") | {
            "identity": AnnotationIdentity.from_record("MedQuAD", "train.json", {"question_id": "rare"}),
            "question_type": "question_ouverte",
        })
        import random
        selected = selector._sample_questions(sorted(rows, key=selector._sort_key), 625, random.Random(42))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(selected), 625)
        self.assertEqual({r["identity"]["dataset"] for r in selected}, {"MediQAl", "MedQuAD"})

    def test_duplicates_do_not_fill_quota_and_split_leakage_is_rejected(self):
        row = self.record(1, "URGENCE_VITALE")
        selector = SftDatasetSelector(self.plan)
        _, report = selector.select([row, row.copy()])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["disponibles"]["URGENCE_VITALE"], 1)
        self.assertEqual(report["exclus"]["doublons"], 1)

        with self.assertRaisesRegex(ValueError, "partitions"):
            selector.select([row, row | {"split": "test"}])

    def test_token_statistics_describe_each_selected_task(self):
        rows = [{"task": task, "messages": [{"role": "assistant", "content": "Fixture"}]} for task in
                ("triage", "medical_question", "clinical_analysis")]
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        report = AssistantTokenStatistics.measure(rows, tokenizer)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["tokens_assistant_apres"],
                         {"triage": 3, "medical_question": 3, "clinical_analysis": 3})
        self.assertEqual(report["copies_triage"], 1)
        self.assertEqual(report["tokens_assistant_avant"], report["tokens_assistant_apres"])

    def test_cli_exports_exact_selection_and_manifest_rejects_later_changes(self):
        plan = replace(self.plan, priorities={
            "URGENCE_VITALE": 1.75, "URGENCE_MODEREE": 1, "CONSULTATION_DIFFEREE": 1})
        rows = []

        for bucket, quota in plan.bucket_quotas().items():
            for _ in range(quota):
                rows.append(self.record(len(rows), bucket))

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "candidates.jsonl", root / "selection"

            # Enregistrer le texte dans le fichier de sortie.
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            with patch.object(ProjectCorpus, "validate_sft_candidates") as validate, patch.object(SftDatasetPlan,
                                                                                                  "load",
                                                                                                  return_value=plan):
                report = PreparerProjetCli.run(["select-sft", "--input", str(source), "--output", str(output)])

            validate.assert_called_once()
            self.assertTrue(report["validation_technique"])
            self.assertEqual(report["priority_weights"], plan.priorities)

            # Transformer le texte JSON en données utilisables par le programme.
            selected = [json.loads(line) for line in (output / "sft.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(selected), 5000)

            # Vérifier que les données correspondent à la sélection enregistrée.
            self.assertTrue(ProjectCorpus.validate_selection_manifest(output, selected))

            with (output / "sft.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("\n")

            with self.assertRaisesRegex(ValueError, "modifié"):
                # Vérifier que les données correspondent à la sélection enregistrée.
                ProjectCorpus.validate_selection_manifest(output, selected)

    def test_cli_shortage_only_writes_report_and_never_exports_fake_dataset(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "candidates.jsonl", root / "selection"

            # Enregistrer le texte dans le fichier de sortie.
            source.write_text(json.dumps(self.record(1, "URGENCE_VITALE") | {"statut": "ia"}) + "\n", encoding="utf-8")

            with patch.object(ProjectCorpus, "validate_sft_candidates") as validate, patch.object(
                    SftDatasetPlan, "load", return_value=self.plan):
                report = PreparerProjetCli.run(["select-sft", "--input", str(source), "--output", str(output)])

            self.assertFalse(report["complet"])
            self.assertTrue((output / "selection_sft.json").is_file())
            self.assertFalse((output / "sft.jsonl").exists())
            validate.assert_not_called()
