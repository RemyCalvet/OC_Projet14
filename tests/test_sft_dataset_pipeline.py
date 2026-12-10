"""Parcours sources annotées → réponses préremplies → brouillons SFT selon le plan."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.feature_engineering.annotations.annotation_record import AnnotationRecord
from src.feature_engineering.annotations.annotation_repository import AnnotationRepository
from src.feature_engineering.annotations.source_identity_audit import SourceIdentityAudit
from src.feature_engineering.privacy.privacy_preparation import PrivacyPreparation
from src.supervised_fine_tuning.configuration.sft_dataset_plan import SftDatasetPlan
from src.feature_engineering.base.processing.target_dataset_pipeline import TargetDatasetPipeline
from src.supervised_fine_tuning.cli.preparer_projet import PreparerProjetCli
from src.supervised_fine_tuning.data.project_corpus import ProjectCorpus
from src.common.files.file_fingerprint import FileFingerprint
from tests.fakes.progress_dataset import ProgressDataset


class TargetDatasetPipelineTests(unittest.TestCase):
    def test_overview_counts_full_pool_before_quotas_without_writing_exports(self):
        from src.analyse_exploratoire.sft_candidate_overview import SftCandidateOverview

        before = self.repository.path.read_bytes()
        destination = self.root / "absent_export"

        with patch.object(SftDatasetPlan, "load", return_value=self.plan):
            table, report = SftCandidateOverview.load(self.root, export_directory=destination)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(table.loc["medical_question", "Candidats avant quotas"], 16)
        self.assertEqual(table.loc["clinical_analysis", "Candidats avant quotas"], 14)
        self.assertEqual(table.loc["TOTAL", "Candidats avant quotas"], 44)
        self.assertEqual(table.loc["TOTAL", "Sélection possible avant contrôles finaux"], 20)
        self.assertFalse(report["export_present"])
        self.assertTrue(table["Export existant"].isna().all())
        self.assertFalse(destination.exists())
        self.assertEqual(self.repository.path.read_bytes(), before)

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sources = self.root / "data/datasets"
        self.datasets = {name: ProgressDataset(self.sources, name) for name in AnnotationIdentity.ID_FIELDS}
        self.repository = AnnotationRepository(self.root / "data/processed_annotations/annotations.jsonl")
        self.plan = SftDatasetPlan(20, 42, {"triage": 70, "clinical_analysis": 15, "medical_question": 15},
                                   {"URGENCE_VITALE": 1, "URGENCE_MODEREE": 1, "CONSULTATION_DIFFEREE": 1})
        rows = []

        for priority, quota in list(self.plan.bucket_quotas().items())[:3]:
            for index in range(quota):
                row = {"id": f"{priority}-{index}", "question": f"Question pédagogique {priority}-{index}",
                       "answer": "Solution pédagogique", "clinical_case": f"Observations {priority}-{index} NomConfidentiel"}
                rows.append(row)

                # Rattacher l’enregistrement à son identité dans le corpus source.
                identity = AnnotationIdentity.from_record("MediQAl", "train.jsonl", row)
                level = {"URGENCE_VITALE": "2", "URGENCE_MODEREE": "3B", "CONSULTATION_DIFFEREE": "5"}[priority]
                self.repository.add_ai([AnnotationRecord.proposed(identity, niveau_french=level,
                    justification=f"Justification source {row['id']}", reference_grille="Page fixture")])

        self.write_source("MediQAl", "train.jsonl", rows)
        self.write_source("MedQuAD", "train.jsonl", [{"question_id": "quad", "question": "Question ouverte documentaire", "answer": "Réponse documentaire"}])
        self.write_source("FrenchMedMCQA", "train.jsonl", [{"id": "french", "question": "Question pédagogique française",
                           "answers": {"A": "Réponse A", "B": "Réponse B"}, "correct_answers": "A"}])
        self.write_source("UltraMedical-Preference", "train.jsonl", [{"prompt_id": "pref", "prompt": "Préférence hors SFT"}])
        SourceIdentityAudit(self.datasets).run(self.root / "data/processed_annotations/audit_sources.json")
        self.enterContext(patch("src.feature_engineering.base.processing.target_dataset_pipeline.AnnotationSources.create", return_value=self.datasets))
        redactor = Mock()
        redactor.redact.side_effect = self.mask
        self.privacy = PrivacyPreparation(redactor, {"fixture": True})
        self.enterContext(patch("src.feature_engineering.base.processing.target_dataset_pipeline.PrivacyPreparation.from_root", return_value=self.privacy))

    @staticmethod
    def mask(text, *, language):
        """Masquer uniquement l'identifiant synthétique de cette fixture."""

        return text.replace("NomConfidentiel", "[IDENTIFIANT_MASQUE]")

    def write_source(self, dataset, name, rows):
        """Créer une source temporaire lue par les lecteurs des tests."""

        path = self.sources / dataset / name

        # Créer le dossier de sortie s’il n’existe pas encore.
        path.parent.mkdir(parents=True, exist_ok=True)

        # Enregistrer le texte dans le fichier de sortie.
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_build_integrates_annotations_and_plan_without_promoting_drafts(self):
        output = self.root / "output"
        report = TargetDatasetPipeline(self.root, self.plan).build_drafts(output)
        rows = [json.loads(line) for line in (output / "sft_brouillons.jsonl").read_text(encoding="utf-8").splitlines()]

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(rows), 20)
        self.assertTrue(report["complet"])
        self.assertFalse(report["pret_entrainement"])
        self.assertEqual(report["taches_exportees"], {"triage": 14, "clinical_analysis": 3, "medical_question": 3})
        self.assertEqual(report["recommandations_a_completer"], 0)
        self.assertEqual(report["analyses_a_rediger"], 0)
        self.assertEqual(report["presidio"]["conversations_traitees"], 20)
        self.assertGreater(report["presidio"]["conversations_modifiees"], 0)
        self.assertEqual(report["presidio"]["marqueurs_presents_user"],
                         sum(row["user"].count("[IDENTIFIANT_MASQUE]") for row in rows))

        for row in rows:
            self.assertTrue(row["answer"].strip())
            self.assertNotIn("À compléter", row["answer"])
            self.assertEqual(row["statut"], "ia")
            self.assertNotEqual(row["identity"]["dataset"], "UltraMedical-Preference")
            self.privacy.validate(row)

            if row["task"] == "triage":
                self.assertIn("Justification source", row["answer"])
                self.assertIn(row["niveau_urgence"], row["answer"])
                self.assertNotIn("Solution pédagogique", row["user"])
                self.assertNotIn("NomConfidentiel", row["user"])

            if row["task"] == "clinical_analysis":
                self.assertIn("Solution pédagogique", row["answer"])
                self.assertIn("Justification source", row["answer"])
                self.assertIn("Question pédagogique", row["user"])

        self.assertFalse((output / "sft.jsonl").exists())
        self.assertTrue(all(row["statut"] == "ia" for row in self.repository.records.values()))

    def test_cli_build_uses_sources_automatically_when_reviewed_pool_is_absent(self):
        with patch.object(SftDatasetPlan, "load", return_value=self.plan):
            report = PreparerProjetCli.run(["build-sft", "--root", str(self.root), "--output", str(self.root / "drafts")])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["brouillons"], 20)

    def test_existing_drafts_are_replaced_without_removing_other_files(self):
        output = self.root / "drafts"
        output.mkdir()

        for name in ("sft_brouillons.jsonl", "preparation_sft.json"):
            # Enregistrer le texte dans le fichier de sortie.
            (output / name).write_text("ancien contenu", encoding="utf-8")

        (output / "notes.txt").write_text("À conserver", encoding="utf-8")
        TargetDatasetPipeline(self.root, self.plan).build_drafts(output)
        rows = list(map(json.loads, (output / "sft_brouillons.jsonl").read_text(encoding="utf-8").splitlines()))
        report = json.loads((output / "preparation_sft.json").read_text(encoding="utf-8"))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(rows), 20)
        self.assertEqual(report["brouillons"], 20)
        self.assertEqual((output / "notes.txt").read_text(encoding="utf-8"), "À conserver")

    def test_cli_build_reuses_reviewed_pool_for_final_selection(self):
        reviewed = self.root / "data/reviewed_training/candidats_sft.jsonl"
        reviewed.parent.mkdir(parents=True)
        reviewed.write_text("", encoding="utf-8")

        with patch.object(PreparerProjetCli, "_select_sft", return_value={"complet": True}) as select:
            PreparerProjetCli.run(["build-sft", "--root", str(self.root)])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(select.call_args.args[0].input, reviewed)

    def test_missing_annotations_export_partial_drafts_and_explain_triage_shortage(self):
        self.repository.path.write_text("", encoding="utf-8")
        output = self.root / "partial"
        report = TargetDatasetPipeline(self.root, self.plan).build_drafts(output)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertFalse(report["complet"])
        self.assertEqual(report["brouillons"], 6)
        self.assertEqual(report["manquants"]["URGENCE_VITALE"], 5)
        self.assertEqual(report["manquants"]["URGENCE_MODEREE"], 5)
        self.assertEqual(report["manquants"]["CONSULTATION_DIFFEREE"], 4)
        self.assertEqual(report["recommandations_a_completer"], 0)
        self.assertFalse((output / "sft.jsonl").exists())

    def test_unavailable_privacy_engine_does_not_export_unredacted_drafts(self):
        output = self.root / "no_privacy"

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch("src.feature_engineering.base.processing.target_dataset_pipeline.PrivacyPreparation.from_root", side_effect=RuntimeError("Indisponible")):
            with self.assertRaisesRegex(RuntimeError, "Indisponible"):
                TargetDatasetPipeline(self.root, self.plan).build_drafts(output)

        self.assertFalse(output.exists())

    def test_partition_conflicts_keep_test_without_moving_records(self):
        base = {"identity": AnnotationIdentity.from_record("MediQAl", "train.jsonl", {"id": "a"}),
                "user": "Même cas", "group_id": "group", "split": "train"}
        other = base | {"identity": AnnotationIdentity.from_record("MediQAl", "test.jsonl", {"id": "b"}), "split": "test"}
        validation = base | {"identity": AnnotationIdentity.from_record("MediQAl", "validation.jsonl", {"id": "c"}), "split": "validation"}

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(TargetDatasetPipeline._without_partition_conflicts([base, validation, other]), [other])
        self.assertEqual(TargetDatasetPipeline._without_partition_conflicts([base, validation]), [validation])
        self.assertEqual(base["split"], "train")

    def test_partition_priority_protects_transitive_links_and_unrelated_train_cases(self):
        train = {"identity": AnnotationIdentity.from_record("MediQAl", "train.jsonl", {"id": "a"}),
                 "user": "Première question", "group_id": "cas-A", "split": "train"}
        validation = {"identity": AnnotationIdentity.from_record("MediQAl", "validation.jsonl", {"id": "b"}),
                      "user": "Seconde question", "group_id": "cas-A", "split": "validation"}
        test = {"identity": AnnotationIdentity.from_record("MediQAl", "test.jsonl", {"id": "c"}),
                "user": "SECONDE  QUESTION", "group_id": "cas-B", "split": "test"}
        unrelated = train | {"user": "Autre question", "group_id": "cas-independant",
                            "identity": AnnotationIdentity.from_record("MediQAl", "train.jsonl", {"id": "d"})}
        kept = TargetDatasetPipeline._without_partition_conflicts([train, validation, test, unrelated])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(kept, [test, unrelated])

    def test_inspection_preserves_external_annotation_files(self):
        paths = [self.repository.path, self.root / "data/processed_annotations/audit_sources.json"]
        before = [path.read_bytes() for path in paths]
        report = TargetDatasetPipeline(self.root, self.plan).inspect()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(report["sources"]), 3)
        self.assertFalse(report["annotation_ia_executee"])
        self.assertEqual(before, [path.read_bytes() for path in paths])

    def test_failed_final_validation_does_not_publish_ready_artifacts(self):
        output = self.root / "target"
        output.mkdir()
        (output / "sft.jsonl").write_text("{}\n", encoding="utf-8")

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.object(ProjectCorpus, "validate_selection_manifest", return_value=True):
            with patch.object(ProjectCorpus, "prepare_sft", side_effect=ValueError("Revue absente")):
                with self.assertRaisesRegex(ValueError, "Revue absente"):
                    TargetDatasetPipeline(self.root, self.plan).finalize_target(output)

        self.assertFalse((output / "sft_train.jsonl").exists())
        self.assertFalse((output / "bilan_dataset_cible.json").exists())

    def test_final_publication_exports_only_sft_with_valid_fingerprints(self):
        output = self.root / "target"
        output.mkdir()
        (output / "sft.jsonl").write_text("{}\n", encoding="utf-8")
        conversations = {split: [{"messages": [{"role": "assistant", "content": "Réponse"}]}]
                         for split in ("train", "validation", "test")}

        with patch.object(ProjectCorpus, "validate_selection_manifest", return_value=True):
            with patch.object(ProjectCorpus, "prepare_sft", return_value=(conversations, {})) as prepare:
                report = TargetDatasetPipeline(self.root, self.plan).finalize_target(output, max_length=4096)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(prepare.call_args.kwargs["max_length"], 4096)
        self.assertTrue(report["pret_entrainement"])
        self.assertFalse((output / "dpo.jsonl").exists())

        for split, metadata in report["exports_conversations"].items():
            path = output / ("sft_" + split + ".jsonl")

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            self.assertEqual(metadata["sha256"], FileFingerprint.compute_sha256(path))
            self.assertEqual(metadata["path"], str(path.resolve()))

    def test_training_export_requires_reviewed_input_and_complete_quotas(self):
        pipeline = TargetDatasetPipeline(self.root, self.plan)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(FileNotFoundError, "Vivier SFT relu absent"):
            pipeline.build_training_dataset(self.root / "missing.jsonl", self.root / "output")

        reviewed = self.root / "reviewed.jsonl"
        reviewed.write_text("", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Quotas SFT incomplets"):
            pipeline.build_training_dataset(reviewed, self.root / "output")

        self.assertFalse((self.root / "output/bilan_dataset_cible.json").exists())
