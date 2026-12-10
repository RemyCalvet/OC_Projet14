"""Contrôles du nouveau chemin sur fixtures ; aucune annotation médicale réelle."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.supervised_fine_tuning.data.project_corpus import ProjectCorpus
from src.supervised_fine_tuning.data.clinical_corpus import ClinicalData
from src.supervised_fine_tuning.data.assistant_token_statistics import AssistantTokenStatistics
from src.supervised_fine_tuning.evaluation.triage_metrics import TriageMetrics
from src.supervised_fine_tuning.evaluation.final_triage_evaluation import FinalTriageEvaluation
from src.supervised_fine_tuning.cli.preparer_projet import PreparerProjetCli
from src.supervised_fine_tuning.data.source_provenance import SourceProvenance
from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.feature_engineering.annotations.annotation_record import AnnotationRecord
from src.feature_engineering.annotations.annotation_repository import AnnotationRepository
from src.feature_engineering.privacy.presidio_redactor import PresidioRedactor
from src.feature_engineering.privacy.privacy_preparation import PrivacyPreparation
from src.api.schemas.ask_request import AskRequest
from src.common.generation.model_version import ModelVersion
from src.api.inference.model_artifact import ModelArtifact
from src.supervised_fine_tuning.evaluation.evaluation_lineage import EvaluationLineage
from src.supervised_fine_tuning.data.review_packet import ReviewPacket
from src.feature_engineering.base.processing.target_dataset_pipeline import TargetDatasetPipeline
from src.supervised_fine_tuning.configuration.sft_dataset_plan import SftDatasetPlan
from src.feature_engineering.base.formatting.prompt_selector import PromptSelector

VALIDATE_SOURCES = SourceProvenance.validate


class ProjectPipelineTests(unittest.TestCase):
    def test_triage_draft_reuses_annotation_then_redacts_copied_justification(self):
        raw = {"id": "draft-fixture", "question": "Question de connaissances distincte",
               "answer": "Solution QCM à exclure de l'entrée triage",
               "clinical_case": "NomConfidentiel observations fixture"}
        identity = AnnotationIdentity.from_record("MediQAl", "train.json", raw)
        annotation = AnnotationRecord.proposed(identity, niveau_french="3B",
                                               justification="NomConfidentiel : justification déjà annotée.",
                                               reference_grille="Page fixture")
        self.repository.add_ai([annotation])
        rows = ReviewPacket.build([{"identite": identity, "enregistrement": raw}], self.repository,
                                  privacy=self.privacy)
        draft = next(row for row in rows if row["task"] == "triage")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(draft["niveau_urgence"], "URGENCE_MODEREE")
        self.assertIn("justification déjà annotée", draft["answer"])
        self.assertNotIn("NomConfidentiel", draft["answer"])
        self.assertNotIn("NomConfidentiel", draft["user"])
        self.assertNotIn(raw["answer"], draft["user"])
        self.assertNotIn("justification", draft["user"])
        self.assertEqual(draft["statut"], "ia")
        self.assertNotIn("Recommandation:", draft["answer"])
        self.privacy.validate(draft)

    def test_missing_draft_recommendation_cannot_enter_training(self):
        self.rows[0]["recommandation_a_completer"] = True

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "recommandation"):
            self.prepare()

        self.rows[0]["recommandation_a_completer"] = False
        self.rows[0][
            "answer"] = "Niveau de priorité: URGENCE_MODEREE\nJustification: Fixture.\nRecommandation: À compléter lors de la revue clinique."
        self.rows[0] = self.seal(self.rows[0])

        with self.assertRaisesRegex(ValueError, "recommandation"):
            self.prepare()

    def test_stale_annotation_is_not_reused_in_triage_draft(self):
        raw = {"id": "stale-draft", "question": "Question", "answer": "Réponse", "clinical_case": "Cas actuel"}
        old = raw | {"clinical_case": "Ancien cas"}
        identity = AnnotationIdentity.from_record("MediQAl", "train.json", raw)
        annotation = AnnotationRecord.proposed(AnnotationIdentity.from_record("MediQAl", "train.json", old),
                                               niveau_french="3B", justification="Justification ancienne",
                                               reference_grille="Page fixture")
        self.repository.add_ai([annotation])

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "obsolète"):
            ReviewPacket.build([{"identite": identity, "enregistrement": raw}], self.repository, privacy=self.privacy)

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / "prepared"
        self.directory.mkdir()
        metadata = self.root / "data/tokenizer/qwen3-base.metadata.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(json.dumps({"revision": "fixture", "repo_id": "Qwen/Qwen3-1.7B-Base"}), encoding="utf-8")
        self.repository = AnnotationRepository(self.root / "data/processed_annotations/annotations.jsonl")
        self.rows, self.raw = [], {}

        for split in ("train", "validation", "test"):
            # Rattacher l’enregistrement à son identité dans le corpus source.
            identity = AnnotationIdentity.from_record("MediQAl", f"{split}.json", {"id": split})
            record = AnnotationRecord.proposed(identity, niveau_french="3B", justification="Fixture non clinique",
                                               reference_grille="Fixture")
            self.repository.add_ai([record])
            self.repository.save_review(record | {"statut": "ok"})
            self.raw[AnnotationIdentity.key(identity)] = {"id": split}
            self.rows.append({"identity": identity, "split": split, "group_id": split, "statut": "ok",
                              "task": "triage", "user": f"Observations fixture {split}",
                              "answer": "Niveau de priorité: URGENCE_MODEREE\nJustification: fixture.\nRecommandation: fixture.",
                              "niveau_urgence": "URGENCE_MODEREE", "observations_verifiees": True,
                              "justification_verifiee": True})

        for name in ("FrenchMedMCQA", "MedQuAD"):
            # Rattacher l’enregistrement à son identité dans le corpus source.
            identity = AnnotationIdentity.from_record(name, "train.json",
                                                      {"id" if name == "FrenchMedMCQA" else "question_id": name})
            self.raw[AnnotationIdentity.key(identity)] = {}
            self.rows.append({"identity": identity, "split": "train", "group_id": name, "statut": "ok",
                              "task": "medical_question", "user": name, "answer": "Réponse fixture"})

        self.rows.append(self.rows[3] | {"task": "clinical_analysis", "user": "Analyse des observations fixture",
                                         "answer": "Analyse fixture relue", "observations_verifiees": True,
                                         "justification_verifiee": True})
        self.tokenizer = Mock()
        self.tokenizer.encode.return_value = [1, 2]
        self.tokenizer.apply_chat_template.return_value = "prompt fixture"
        self.enterContext(
            patch("src.supervised_fine_tuning.data.project_corpus.SourceProvenance.validate", return_value=self.raw))
        self.enterContext(patch("src.supervised_fine_tuning.data.project_corpus.ClinicalData.create_tokenizer",
                                return_value=self.tokenizer))
        self.enterContext(
            patch("src.supervised_fine_tuning.data.project_corpus.ConversationData.validate_assistant_mask"))
        redactor = Mock()
        redactor.redact.side_effect = self.mask_fixture
        self.privacy = PrivacyPreparation(redactor, {"fixture": True})
        self.enterContext(patch("src.supervised_fine_tuning.data.project_corpus.PrivacyPreparation.from_root",
                                return_value=self.privacy))
        self.rows = [self.seal(row) for row in self.rows]

    @staticmethod
    def mask_fixture(text, *, language):
        return text.replace("NomConfidentiel", "[IDENTIFIANT_MASQUE]")

    def seal(self, row):
        """Simuler uniquement dans les fixtures une désidentification suivie d'une revue."""

        # Masquer les données personnelles avant de conserver ou d’utiliser le texte.
        result = self.privacy.redact(row)

        for key in ("statut", "observations_verifiees", "justification_verifiee", "pertinence_triage_verifiee"):
            if key in row:
                result[key] = row[key]

        return result

    def expanded_source_rows(self):
        """Créer des sources distinctes pour exercer la stratification 80/10/10."""

        expanded = []

        for index in range(10):
            for row in self.rows:
                original = row["identity"]
                raw = dict(self.raw[AnnotationIdentity.key(original)])
                raw[AnnotationIdentity.ID_FIELDS[original["dataset"]]] = f"{original['source_id']}-{index}"
                identity = AnnotationIdentity.from_record(original["dataset"], original["arborescence"], raw)
                self.raw[AnnotationIdentity.key(identity)] = raw

                if row["task"] == "triage":
                    annotation = AnnotationRecord.proposed(
                        identity, niveau_french="3B", justification="Fixture non clinique", reference_grille="Fixture")
                    self.repository.add_ai([annotation])
                    self.repository.save_review(annotation | {"statut": "ok"})

                # Les variantes d'une même source gardent un groupe commun.
                expanded.append(self.seal(row | {
                    "identity": identity,
                    "group_id": f"{row['group_id']}-{index}",
                    "user": f"{row['user']} {index}",
                }))

        return expanded

    def prepare(self):
        # Enregistrer le texte dans le fichier de sortie.
        (self.directory / "sft.jsonl").write_text("".join(json.dumps(row) + "\n" for row in self.rows),
                                                  encoding="utf-8")

        # Préparer les conversations et vérifier leur répartition pour l’entraînement SFT.
        return ProjectCorpus.prepare_sft(self.root, self.directory)

    def backend_for_report(self, report):
        artifacts = []

        for version in ModelVersion:
            adapter = None

            if version != ModelVersion.BASELINE:
                run = self.root / version.value
                adapter = run / "LORA"

                # Créer le dossier de sortie s’il n’existe pas encore.
                adapter.mkdir(parents=True, exist_ok=True)

                # Enregistrer les octets dans le fichier de sortie.
                (adapter / "adapter_model.bin").write_bytes(b"fixture")
                manifest = {"corpus": ProjectCorpus.NAME, "preparation": report, "model": "Qwen/Qwen3-1.7B-Base",
                            "revision": "fixture", "sft_run": str(self.root / "sft")}

                # Enregistrer le texte dans le fichier de sortie.
                (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # Choisir les consignes correspondant à la tâche demandée.
            artifacts.append(ModelArtifact(version, "Qwen/Qwen3-1.7B-Base", "fixture",
                                           PromptSelector.for_task("triage").strip(), adapter,
                                           None if adapter is None else version.value))

        backend = Mock()
        backend.settings.max_input_tokens = 2048
        backend.catalog.resolve.side_effect = artifacts
        backend.generate.side_effect = [Mock(generation=Mock(answer=self.rows[2]["answer"], limit_reached=False,
                                                             inference_input={
                                                                 'messages': [{'role': 'user', 'content': 'Question'}],
                                                                 'model_inputs': {'input_ids': [[1, 2]]}}), artifact=a)
                                        for a in artifacts]

        return backend

    def test_reviewed_three_source_sft_corpus_and_token_mass(self):
        sft, report = self.prepare()
        tokens = report["echantillonnage"]["tokens_assistant_apres"]

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(tokens, report["echantillonnage"]["tokens_assistant_avant"])
        self.assertEqual(report["echantillonnage"]["copies_triage"], 1)
        self.assertEqual(len(sft["test"]), 1)
        self.assertNotIn("dpo", report)

    def test_sft_preparation_does_not_require_or_read_dpo(self):
        (self.directory / "sft.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")
        sft, report = ProjectCorpus.prepare_sft(self.root, self.directory)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertTrue(all(sft.values()))
        self.assertEqual(set(report["fichiers"]), {"sft"})

        # Un fichier DPO invalide déjà présent ne doit pas influencer le SFT.
        (self.directory / "dpo.jsonl").write_text("pas du JSON", encoding="utf-8")
        again, _ = ProjectCorpus.prepare_sft(self.root, self.directory)
        self.assertEqual(sft, again)

    def test_export_reads_ai_drafts_without_creating_human_reviews(self):
        # Un vivier suffisant permet de tester les trois partitions stratifiées réelles.
        self.rows = self.expanded_source_rows()
        drafts = []

        for row in self.rows:
            draft = row | {"statut": "ia", "observations_verifiees": False, "justification_verifiee": False}

            if row["task"] == "triage":
                draft["annotation_sha256"] = AnnotationIdentity.fingerprint(self.repository.lookup(row["identity"]))

            drafts.append(self.seal(draft))

        source = self.root / "sft_brouillons.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in drafts), encoding="utf-8")
        plan = SftDatasetPlan(80, 42, {"triage": 50, "medical_question": 25, "clinical_analysis": 25},
                              {"URGENCE_VITALE": 1, "URGENCE_MODEREE": 100, "CONSULTATION_DIFFEREE": 1})
        output = self.root / "new/target"
        output.mkdir(parents=True)
        (output / "selection_sft.json").write_text("{}", encoding="utf-8")
        report = TargetDatasetPipeline(self.root, plan).build_training_dataset(source, output, from_drafts=True)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertTrue(report["pret_entrainement"])
        selected = list(ClinicalData.read_jsonl(output / "sft.jsonl"))
        self.assertEqual(report["conversations_disponibles"], 60)
        self.assertEqual(report["conversations_cibles"], 80)
        self.assertFalse(report["quotas_atteints"])
        self.assertTrue(all(row["statut"] == "ia" for row in selected))
        conversations, _ = ProjectCorpus.prepare_sft(self.root, output)
        self.assertEqual(sum(map(len, conversations.values())), 60)
        self.assertTrue(all(conversations.values()))
        self.assertTrue(report["repartition_stratifiee"])
        from src.supervised_fine_tuning.audit.clinical_run_audit import ClinicalRunAudit

        audited = ClinicalRunAudit._audit_project({"preparation": report})
        self.assertEqual(audited["sft"], report["sft"])

    def test_project_training_honors_validation_sample_size(self):
        from src.supervised_fine_tuning.training.sft_experiment import SftExperiment
        from src.supervised_fine_tuning.configuration.sft_settings import SftSettings

        conversation = {"messages": [{"role": "user", "content": "Question"},
                                     {"role": "assistant", "content": "Réponse"}]}
        partitions = {"train": [conversation], "validation": [conversation] * 12, "test": [conversation]}
        experiment = SftExperiment.__new__(SftExperiment)
        experiment.settings = SftSettings(self.root, self.root / "run", data_directory=self.directory, trial_mode=True)

        with patch.object(ProjectCorpus, "prepare_sft",
                          return_value=(partitions, {"tokenizer": {"revision": "fixture"}})):
            # Préparer et vérifier les données avant de charger le modèle.
            experiment.prepare_data()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(experiment.validation_dataset), 8)
        self.assertEqual(len(experiment.datasets["validation"]), 12)
        self.assertEqual(len(experiment.test_dataset), 1)

    def test_complete_sft_export_can_be_loaded_for_training_without_dpo(self):
        self.rows = self.expanded_source_rows()
        reviewed = self.root / "reviewed_sft.jsonl"
        reviewed.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")
        plan = SftDatasetPlan(60, 42, {"triage": 50, "medical_question": 33, "clinical_analysis": 17},
                              {"URGENCE_VITALE": 1, "URGENCE_MODEREE": 100, "CONSULTATION_DIFFEREE": 1})
        target = self.root / "target_sft"
        report = TargetDatasetPipeline(self.root, plan).build_training_dataset(reviewed, target)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertTrue(report["pret_entrainement"])
        self.assertEqual(sum(report["sft"].values()), 60)
        self.assertTrue(report["repartition_stratifiee"])
        self.assertFalse((target / "dpo.jsonl").exists())
        conversations, _ = ProjectCorpus.prepare_sft(self.root, target)

        for split, rows in conversations.items():
            # Lire les cas enregistrés au format JSONL.
            exported = list(ClinicalData.read_jsonl(target / f"sft_{split}.jsonl"))
            self.assertEqual(exported, rows)

        self.assertEqual(report["corpus"], ProjectCorpus.NAME)

        # Exercer aussi le chargeur réellement utilisé par le fine-tuning.
        from src.supervised_fine_tuning.training.sft_experiment import SftExperiment
        from src.supervised_fine_tuning.configuration.sft_settings import SftSettings

        experiment = SftExperiment.__new__(SftExperiment)
        experiment.settings = SftSettings(self.root, self.root / "run", data_directory=target)
        experiment.prepare_data()
        self.assertEqual(set(experiment.source_paths), {"sft"})
        self.assertEqual(sum(len(rows) for rows in experiment.datasets.values()), 60)

    def test_clinical_review_and_observation_review_are_required(self):
        self.rows[0]["observations_verifiees"] = False

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            self.prepare()

    def test_source_cannot_cross_partitions_even_with_other_task(self):
        duplicate = self.rows[0] | {"task": "clinical_analysis", "split": "test", "user": "Autre question"}
        duplicate = self.seal(duplicate)
        self.rows.append(duplicate)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "Fuite"):
            self.prepare()

    def test_sft_drafts_ignore_ultramedical_preferences(self):
        rows = ReviewPacket.build([{"identite": {"dataset": "UltraMedical-Preference"},
                                    "enregistrement": {}}], self.repository, privacy=self.privacy)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(rows, [])

    def test_priority_must_match_annotation(self):
        self.rows[0]["niveau_urgence"] = "URGENCE_VITALE"

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            self.prepare()

    def test_contradictory_or_incomplete_targets_are_rejected(self):
        original = self.rows[0]["answer"]

        for answer in (original + "\nNiveau de priorité: URGENCE_VITALE",
                       original.replace("fixture.", "URGENCE_VITALE", 1),
                       "Niveau de priorité: URGENCE_MODEREE\nJustification: ",
                       original.replace("URGENCE_MODEREE", "URGENCE_VITALE")):
            self.rows[0]["answer"] = answer
            self.rows[0] = self.seal(self.rows[0])

            with self.subTest(answer=answer), self.assertRaises(ValueError):
                self.prepare()

    def test_all_three_tasks_must_be_present_in_train(self):
        self.rows = [row for row in self.rows if row["task"] != "clinical_analysis"]

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "couvrir"):
            self.prepare()

    def test_clinical_analysis_requires_separate_review(self):
        self.rows[-1]["justification_verifiee"] = False

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "analyse clinique"):
            self.prepare()

    def test_null_is_not_automatically_a_clarification_example(self):
        identity = self.rows[0]["identity"]
        self.repository.save_review(self.repository.lookup(identity) | {"niveau_french": None})
        self.rows[0]["niveau_urgence"] = None

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            self.prepare()

        self.rows[0].update(informations_insuffisantes=True, answer="Évaluation incertaine. Depuis quand ?")
        self.rows[0] = self.seal(self.rows[0])
        self.prepare()

    def test_task_selection_does_not_require_a_priority(self):
        request = AskRequest(task="medical_question")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIn("pédagogique", PromptSelector.for_task(request.task))
        self.assertIn("Évaluation incertaine", PromptSelector.for_task("triage"))

    def test_token_statistics_measure_questions_without_changing_examples(self):
        rows = [{"task": "medical_question", "messages": [{"content": "texte"}]}]
        report = AssistantTokenStatistics.measure(rows, self.tokenizer)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(rows[0]["messages"], [{"content": "texte"}])
        self.assertEqual(report["copies_triage"], 1)

    def test_metrics_separate_abstention_uncertainty_and_tone(self):
        base = {"statut": "ok", "split": "test", "justification_correcte": True, "ton_adapte": True,
                "precisions_pertinentes": True, "incertitude_exprimee": True, "faits_inventes": False}
        rows = [base | {"case_id": "a", "expected": "URGENCE_VITALE", "predicted": None},
                base | {"case_id": "b", "expected": None, "predicted": None},
                base | {"case_id": "c", "expected": "URGENCE_VITALE", "predicted": "CONSULTATION_DIFFEREE"}]
        report = TriageMetrics.compute(rows)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["rappel_par_classe"]["URGENCE_VITALE"], 0)
        self.assertEqual(report["effectifs"]["abstentions_classables"], 1)
        self.assertEqual(report["effectifs"]["clarification_correcte"], 1)
        self.assertEqual(report["taux_sous_triage"], 1)

    def test_presidio_redaction_merges_overlaps_without_changing_other_text(self):
        engine = Mock()
        engine.analyze.return_value = [Mock(start=0, end=5), Mock(start=3, end=6)]
        redactor = PresidioRedactor(engine)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(redactor.redact("NomXYZ douleur"), "[IDENTIFIANT_MASQUE] douleur")

    def test_source_partition_cannot_be_reassigned(self):
        row = self.rows[2] | {"split": "train"}

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch("src.supervised_fine_tuning.data.source_provenance.SourceIdentityAudit.verify"):
            with self.assertRaisesRegex(ValueError, "partition source"):
                VALIDATE_SOURCES(self.root, [row])

    def test_final_generations_require_manual_review_before_scores(self):
        _, preparation = self.prepare()
        backend = self.backend_for_report(preparation)
        output = self.root / "evaluation"
        report = FinalTriageEvaluation.run(self.root, self.directory, output, backend)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["generations"], 3)
        rows = [json.loads(line) for line in (output / "revue.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len({r["protocol_sha256"] for r in rows}), 1)
        self.assertTrue(all(r["statut"] == "ia" for r in rows))
        self.assertTrue(all(r['inference_input']['model_inputs']['input_ids'] == [[1, 2]] for r in rows))

        with self.assertRaises(ValueError):
            PreparerProjetCli.run(
                ["score", "--input", str(output / "revue.jsonl"), "--output", str(output / "scores.json")])

        for row in rows:
            row.update(statut="ok", justification_correcte=True, ton_adapte=True,
                       precisions_pertinentes=False, incertitude_exprimee=False, faits_inventes=False)

        (output / "revue.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        scores = PreparerProjetCli.run(
            ["score", "--input", str(output / "revue.jsonl"), "--output", str(output / "scores.json")])
        self.assertEqual(scores["sft"]["rappel_par_classe"]["URGENCE_MODEREE"], 1)
        protocol = json.loads((output / "protocole.json").read_text(encoding="utf-8"))
        self.assertEqual(protocol["max_input_tokens"], backend.settings.max_input_tokens)
        self.assertIn("LORA/adapter_model.bin", protocol["artifacts"]["sft"]["sha256"])

    def test_final_evaluation_refuses_unverified_backend_limit_before_generation(self):
        for limit in (4096, None):
            with self.subTest(limit=limit):
                backend = Mock()
                backend.settings.max_input_tokens = limit
                output = self.root / "evaluation"

                with self.assertRaisesRegex(ValueError, "max_input_tokens"):
                    FinalTriageEvaluation.run(self.root, self.directory, output, backend)

                backend.generate.assert_not_called()
                self.assertFalse(output.exists())

    def test_final_evaluation_refuses_wrong_sft_parent_before_generation(self):
        _, preparation = self.prepare()
        backend = self.backend_for_report(preparation)
        path = self.root / "sft_dpo/manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["sft_run"] = str(self.root / "other_sft")
        path.write_text(json.dumps(manifest), encoding="utf-8")

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "parent"):
            FinalTriageEvaluation.run(self.root, self.directory, self.root / "evaluation", backend)

        backend.generate.assert_not_called()
        self.assertFalse((self.root / "evaluation").exists())

    def test_final_evaluation_refuses_changed_data_and_annotations(self):
        _, preparation = self.prepare()

        for changed in (preparation | {"annotations_sha256": "changed"},
                        preparation | {"fichiers": {"sft": {"sha256": "changed"}}}):
            backend = self.backend_for_report(preparation)

            with self.assertRaises(ValueError):
                EvaluationLineage.freeze(self.root, backend, changed)

            backend.generate.assert_not_called()

    def test_drafts_include_unvalidated_clinical_analysis(self):
        raw = {"id": "fixture", "question": "Quel mecanisme ?", "answer": "Réponse",
               "clinical_case": "Observations seules"}
        identity = AnnotationIdentity.from_record("MediQAl", "train.json", raw)
        rows = ReviewPacket.build([{"identite": identity, "enregistrement": raw}], self.repository,
                                  privacy=self.privacy)
        analyses = [row for row in rows if row["task"] == "clinical_analysis"]

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(analyses), 1)
        self.assertEqual(analyses[0]["answer"], "Réponse source : Réponse")
        self.assertIn("Quel mecanisme ?", analyses[0]["user"])
        self.assertEqual(analyses[0]["statut"], "ia")

    def test_clinical_analysis_requires_source_content(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIsNone(ReviewPacket._clinical_analysis("Cas", "Question", "", None))
        self.assertIsNone(ReviewPacket._clinical_analysis("", "Question", "Réponse", None))

    def test_triage_target_accepts_existing_priority_and_justification_only(self):
        self.rows[0]["answer"] = "Niveau de priorité: URGENCE_MODEREE\nJustification: fixture."
        self.rows[0] = self.seal(self.rows[0])
        sft, _ = self.prepare()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertNotIn("Recommandation:", sft["train"][0]["messages"][-1]["content"])

    def test_redaction_stabilizes_context_dependent_detections(self):
        marker = "[IDENTIFIANT_MASQUE]"
        engine = Mock()
        engine.analyze.side_effect = [[Mock(start=0, end=4)],
                                      [Mock(start=len(marker) + 1, end=len(marker) + 5)], []]
        redactor = PresidioRedactor(engine)
        result = redactor.redact("NomA NomB")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(result, marker + " " + marker)
        engine.analyze.side_effect = None
        engine.analyze.return_value = [Mock(start=1, end=len(marker) - 1)]
        self.assertEqual(redactor.redact(result), result)

    def test_privacy_summary_distinguishes_existing_masks_and_modified_texts(self):
        before = [{"user": "[IDENTIFIANT_MASQUE]", "answer": "NomFixture"}]
        after = [{"user": "[IDENTIFIANT_MASQUE]", "answer": "[IDENTIFIANT_MASQUE]"}]
        report = PrivacyPreparation.summarize(before, after)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["conversations_traitees"], 1)
        self.assertEqual(report["conversations_modifiees"], 1)
        self.assertEqual(report["textes_modifies_user"], 0)
        self.assertEqual(report["marqueurs_presents_user"], 1)
        self.assertEqual(report["textes_modifies_answer"], 1)
        self.assertNotIn("NomFixture", json.dumps(report))

    def test_preparation_refuses_missing_privacy_proof(self):
        del self.rows[0]["desidentification"]

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "Presidio obligatoire"):
            self.prepare()

    def test_text_changed_after_privacy_pass_is_refused(self):
        self.rows[0]["user"] += " NomConfidentiel"

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "Presidio obligatoire"):
            self.prepare()

    def test_forged_fingerprint_does_not_bypass_presidio_scan(self):
        self.rows[0]["user"] += " NomConfidentiel"
        self.rows[0]["desidentification"]["contenu_sha256"] = PrivacyPreparation.fingerprint(self.rows[0])

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "encore un identifiant"):
            self.prepare()

    def test_privacy_resets_review_and_preserves_source_identity(self):
        row = self.rows[0] | {"user": "NomConfidentiel présente une douleur"}
        result = self.privacy.redact(row)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertNotIn("NomConfidentiel", result["user"])
        self.assertEqual(result["identity"], row["identity"])
        self.assertEqual(result["statut"], "ia")
        self.assertFalse(result["observations_verifiees"])
        self.assertFalse(result["justification_verifiee"])
        self.privacy.validate(result)

    def test_preparation_fails_if_privacy_engine_is_unavailable(self):
        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch("src.supervised_fine_tuning.data.project_corpus.PrivacyPreparation.from_root",
                   side_effect=RuntimeError("moteur indisponible")):
            with self.assertRaisesRegex(RuntimeError, "indisponible"):
                self.prepare()
