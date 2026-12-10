"""Exercer les quatre formats sur fixtures uniquement, sans corpus réel ni appel IA."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from src.feature_engineering.cli.annoter_triage import AnnoterTriageCli
from src.feature_engineering.annotations.annotation_record import AnnotationRecord
from src.feature_engineering.annotations.annotation_repository import AnnotationRepository
from src.feature_engineering.annotations.annotation_sources import AnnotationSources
from src.feature_engineering.annotations.annotation_workflow import AnnotationWorkflow
from src.feature_engineering.annotations.source_identity_audit import SourceIdentityAudit
from src.feature_engineering.base.formatting.prompt_selector import MEDICAL_QUESTION_SYSTEM, TRIAGE_SYSTEM
from src.feature_engineering.base.processing.annotation_joiner import AnnotationJoiner


class AnnotationWorkflowTests(unittest.TestCase):
    def test_regenerated_audit_does_not_invalidate_an_unchanged_batch(self):
        self.audit.run(self.audit_path)
        batch = self.root / "batch.json"
        packet = self.workflow.prepare_batch(batch, limit=5)
        report = self.audit.run(self.audit_path)
        report["date_utc"] = "changed timestamp"
        report["fichiers"].reverse()
        self.audit_path.write_text(json.dumps(report), encoding="utf-8")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(packet["empreinte_sources_auditees"], self.audit.content_fingerprint(report))
        responses = self.root / "empty.jsonl"
        responses.write_text("", encoding="utf-8")
        self.assertEqual(self.workflow.import_ai(batch, responses), {"ajoutees": 0, "ignorees": 0})

    def test_legacy_batch_resumes_after_reaudit_with_every_identity_rechecked(self):
        self.audit.run(self.audit_path)
        batch = self.root / "legacy.json"
        packet = self.workflow.prepare_batch(batch, limit=5)
        del packet["empreinte_sources_auditees"]
        batch.write_text(json.dumps(packet), encoding="utf-8")
        original = batch.read_bytes()
        self.audit.run(self.audit_path)
        item = AnnotationRecord.proposed(packet["enregistrements"][0]["identite"],
                                         niveau_french=None, justification="Question générale.")
        responses = self.root / "responses.jsonl"
        responses.write_text(json.dumps(item), encoding="utf-8")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(self.workflow.import_ai(batch, responses)["ajoutees"], 1)
        self.assertEqual(batch.read_bytes(), original)
        self.assertEqual(json.loads(responses.read_text(encoding="utf-8")), item)

    def test_new_and_legacy_batches_reject_changed_source_after_reaudit(self):
        self.audit.run(self.audit_path)
        batch = self.root / "batch.json"
        packet = self.workflow.prepare_batch(batch, limit=5)
        responses = self.root / "empty.jsonl"
        responses.write_text("", encoding="utf-8")
        self.mediqal.write_text(json.dumps(self.cases["MediQAl"][1] | {
            "clinical_case": "Contenu modifié après préparation."}), encoding="utf-8")
        self.audit.run(self.audit_path)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "sources auditées"):
            self.workflow.import_ai(batch, responses)

        del packet["empreinte_sources_auditees"]
        batch.write_text(json.dumps(packet), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "contenu ou l'occurrence"):
            self.workflow.import_ai(batch, responses)

        self.assertFalse(self.repository.path.exists())

    def test_legacy_batch_rejects_missing_source_identity_after_reaudit(self):
        self.audit.run(self.audit_path)
        batch = self.root / "batch.json"
        packet = self.workflow.prepare_batch(batch, limit=5)
        del packet["empreinte_sources_auditees"]
        batch.write_text(json.dumps(packet), encoding="utf-8")
        self.mediqal.unlink()
        self.audit.run(self.audit_path)
        responses = self.root / "empty.jsonl"
        responses.write_text("", encoding="utf-8")

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "absentes"):
            self.workflow.import_ai(batch, responses)

    def test_prepare_cli_uses_dotenv_size_and_explicit_override(self):
        self.audit.run(self.audit_path)
        (self.root / ".env").write_text("ANNOTATION_BATCH_SIZE=4\n", encoding="utf-8")
        common = ["prepare", "--source-root", str(self.source_root),
                  "--audit", str(self.audit_path), "--grid", str(self.grid),
                  "--annotations", str(self.repository.path)]

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with (
            patch("src.feature_engineering.cli.annoter_triage.PROJECT_ROOT", self.root),
            patch.dict("os.environ", {}, clear=True),
        ):
            packet = AnnoterTriageCli.main(common + ["--output", str(self.root / "configured.json")])
            self.assertEqual(packet["nombre"], 4)
            packet = AnnoterTriageCli.main(common + ["--output", str(self.root / "override.json"), "--limit", "2"])
            self.assertEqual(packet["nombre"], 2)

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source_root = self.root / "sources"
        self.mediqal = self.source_root / "MediQAl/mcqm/test.json"
        self.cases = {
            "MediQAl": ("mcqm/test.json", {"id": "23244", "clinical_case": "Description de patient."}),
            "FrenchMedMCQA": ("data/test.parquet", {"id": "F1", "question": "Connaissance médicale."}),
            "MedQuAD": ("data/train.parquet", {"question_id": "M1", "question": "What is fever?", "answer": "Information."}),
            "UltraMedical-Preference": ("data/train.json", {"prompt_id": "U1", "prompt": "Description."}),
        }

        for name, (relative, row) in self.cases.items():
            path = self.source_root / name / relative

            # Créer le dossier de sortie s’il n’existe pas encore.
            path.parent.mkdir(parents=True, exist_ok=True)

            if path.suffix == ".parquet":
                pq.write_table(pa.Table.from_pylist([row]), path)
            else:
                # Enregistrer le texte dans le fichier de sortie.
                path.write_text(json.dumps(row if name == "MediQAl" else [row]), encoding="utf-8")

        alternate = self.source_root / "MediQAl/mcqu/test.json"
        alternate.parent.mkdir()
        alternate.write_text(json.dumps(self.cases["MediQAl"][1]), encoding="utf-8")
        self.datasets = AnnotationSources.create(self.source_root)
        self.repository = AnnotationRepository(self.root / "annotations.jsonl")
        self.audit_path = self.root / "audit.json"
        self.audit = SourceIdentityAudit(self.datasets)
        self.grid = self.root / "grille.pdf"
        self.grid.write_bytes(b"%PDF-fixture-for-fingerprint-only")
        self.workflow = AnnotationWorkflow(self.datasets, self.repository, self.audit_path, self.grid)

    def test_audit_checks_each_dataset_and_allows_same_id_in_different_paths(self):
        report = self.audit.run(self.audit_path)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["total"], 5)
        self.assertEqual({f["dataset"] for f in report["fichiers"]}, set(self.cases))
        self.assertEqual(self.audit.verify(self.audit_path), report)

    def test_missing_id_aborts_audit_without_publishing(self):
        raw = self.cases["MediQAl"][1]

        for rows in ([{"clinical_case": "Sans identifiant"}], [{"id": ""}]):
            # Enregistrer le texte dans le fichier de sortie.
            self.mediqal.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

            with self.assertRaises(ValueError):
                self.audit.run(self.audit_path)

            self.assertFalse(self.audit_path.exists())

    def test_repeated_ids_are_distinguished_in_audit_batch_resume_and_join(self):
        raw = self.cases["MediQAl"][1]
        self.mediqal.write_text("\n".join(json.dumps(r) for r in (
            raw, raw | {"clinical_case": "Autre patient."}, raw)), encoding="utf-8")
        report = self.audit.run(self.audit_path)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["total"], 7)
        self.assertEqual(report["fichiers"][0]["occurrences_supplementaires"], 2)
        packet = self.workflow.prepare_batch(self.root / "batch.json", limit=7)
        by_occurrence = {job["identite"]["occurrence"]: job
                         for job in packet["enregistrements"]
                         if job["identite"]["arborescence"] == "mcqm/test.json"}
        jobs = [by_occurrence[occurrence] for occurrence in sorted(by_occurrence)]
        self.assertEqual([j["identite"]["occurrence"] for j in jobs], [1, 2, 3])
        self.repository.add_ai([AnnotationRecord.proposed(j["identite"], niveau_french=None,
            justification="Description insuffisante.") for j in jobs])
        next_packet = self.workflow.prepare_batch(self.root / "batch2.json", limit=10)
        self.assertEqual(next_packet["nombre"], 3)
        joined = list(AnnotationJoiner(self.repository, include_ai=True).iterate_records(self.datasets))
        self.assertEqual([r["provenance_annotation"]["occurrence"] for r in joined[:3]], [1, 2, 3])
        self.assertTrue(all(r["etat_annotation"] == "ia" for r in joined[:3]))

    def test_audit_is_mandatory_and_source_change_invalidates_it(self):
        output = self.root / "batch.json"

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "Audit"):
            self.workflow.prepare_batch(output)

        self.audit.run(self.audit_path)
        self.mediqal.write_text(json.dumps(self.cases["MediQAl"][1] | {"clinical_case": "Modifiée"}), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "changé"):
            self.workflow.prepare_batch(output)

        self.assertFalse(output.exists())

    def test_partial_ai_import_resume_and_human_review(self):
        self.audit.run(self.audit_path)
        first_path = self.root / "batch1.json"
        packet = self.workflow.prepare_batch(first_path, limit=2)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(packet["nombre"], 2)
        identity = packet["enregistrements"][0]["identite"]
        proposal = AnnotationRecord.proposed(identity, niveau_french=None,
            justification="Informations insuffisantes.")
        responses = self.root / "responses.jsonl"
        responses.write_text(json.dumps(proposal), encoding="utf-8")
        self.assertEqual(self.workflow.import_ai(first_path, responses), {"ajoutees": 1, "ignorees": 0})
        self.repository.save_review(proposal | {"statut": "ok", "commentaire_revue": "Vérifié."})
        self.assertEqual(self.workflow.import_ai(first_path, responses)["ignorees"], 1)
        second = self.workflow.prepare_batch(self.root / "batch2.json", limit=10)
        self.assertEqual(second["nombre"], 3)
        self.assertEqual(second["deja_examinees"]["ok"], 1)
        self.assertNotIn(identity, [j["identite"] for j in second["enregistrements"]])

    def test_stale_entries_are_reported_and_not_sent_again(self):
        self.audit.run(self.audit_path)
        packet = self.workflow.prepare_batch(self.root / "batch1.json", limit=5)
        identity = next(job["identite"] for job in packet["enregistrements"]
                        if job["identite"]["arborescence"] == "mcqm/test.json")
        self.repository.add_ai([AnnotationRecord.proposed(identity, niveau_french=None, justification="Non applicable.")])
        self.mediqal.write_text(json.dumps(self.cases["MediQAl"][1] | {"clinical_case": "Modifiée"}), encoding="utf-8")
        self.audit.run(self.audit_path)
        result = self.workflow.prepare_batch(self.root / "batch2.json", limit=10)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(result["deja_examinees"]["obsolete"], 1)
        self.assertEqual(result["nombre"], 3)
        self.assertEqual(self.repository.lookup(identity)["empreinte_contenu"], identity["empreinte_contenu"])

    def test_foreign_response_and_fake_human_status_are_rejected_atomically(self):
        self.audit.run(self.audit_path)
        batch = self.root / "batch.json"
        packet = self.workflow.prepare_batch(batch, limit=1)
        item = AnnotationRecord.proposed(packet["enregistrements"][0]["identite"], niveau_french=None, justification="Non applicable.")
        responses = self.root / "responses.jsonl"

        for change in ({"source_id": "étranger"}, {"statut": "ok"}, {"empreinte_contenu": "0" * 64}):
            # Enregistrer le texte dans le fichier de sortie.
            responses.write_text(json.dumps(item | change), encoding="utf-8")

            with self.assertRaises(ValueError):
                self.workflow.import_ai(batch, responses)

            self.assertFalse(self.repository.path.exists())

    def test_join_derives_priority_only_in_feature_engineering(self):
        self.audit.run(self.audit_path)
        packet = self.workflow.prepare_batch(self.root / "batch.json", limit=5)
        job = next(job for job in packet["enregistrements"]
                   if job["identite"]["arborescence"] == "mcqm/test.json")
        item = AnnotationRecord.proposed(job["identite"], niveau_french="3A",
            justification="Signes présents.", reference_grille="FRENCH 1.2 — critère.")
        self.repository.add_ai([item])
        source = job["enregistrement"]
        default = AnnotationJoiner(self.repository).join(source, "MediQAl", "mcqm/test.json")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIsNone(default["niveau_urgence"])
        self.assertEqual(default["system_prompt"], MEDICAL_QUESTION_SYSTEM)
        proposed = AnnotationJoiner(self.repository, include_ai=True).join(source, "MediQAl", "mcqm/test.json")
        self.assertEqual(proposed["niveau_urgence"], "URGENCE_MODEREE")
        self.assertEqual(proposed["system_prompt"], TRIAGE_SYSTEM)
        self.assertNotIn("niveau_urgence", self.repository.lookup(job["identite"]))
        self.assertNotIn("completion", proposed)

        for level, expected in AnnotationJoiner.PRIORITIES.items():
            self.repository.save_review(item | {"statut": "ok", "niveau_french": level})
            joined = AnnotationJoiner(self.repository).join(source, "MediQAl", "mcqm/test.json")
            self.assertEqual(joined["niveau_urgence"], expected)

        self.repository.save_review(item | {"statut": "ok", "niveau_french": None})
        self.assertIsNone(AnnotationJoiner(self.repository).join(source, "MediQAl", "mcqm/test.json")["niveau_urgence"])
        self.assertEqual(source, self.cases["MediQAl"][1])

    def test_cli_uses_fixtures_and_writes_only_requested_outputs(self):
        report = AnnoterTriageCli.main(["audit", "--source-root", str(self.source_root), "--output", str(self.audit_path)])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["total"], 5)
        output = self.root / "batch.json"
        prepared = AnnoterTriageCli.main(["prepare", "--source-root", str(self.source_root),
            "--audit", str(self.audit_path), "--grid", str(self.grid),
            "--annotations", str(self.repository.path), "--output", str(output), "--limit", "2"])
        self.assertEqual(prepared["nombre"], 2)
        self.assertFalse(self.repository.path.exists())

    def test_random_selection_balances_corpora_and_reproduces_seed(self):
        for name, (relative, example) in self.cases.items():
            id_field = {"MedQuAD": "question_id", "UltraMedical-Preference": "prompt_id"}.get(name, "id")
            rows = [example | {id_field: str(index)} for index in range(30)]
            path = self.source_root / name / relative

            if path.suffix == ".parquet":
                pq.write_table(pa.Table.from_pylist(rows), path)
            else:
                # Enregistrer le texte dans le fichier de sortie.
                path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

        self.audit.run(self.audit_path)
        first = self.workflow.prepare_batch(self.root / "random1.json", limit=12, seed=42)
        same = self.workflow.prepare_batch(self.root / "random2.json", limit=12, seed=42)
        other = self.workflow.prepare_batch(self.root / "random3.json", limit=12, seed=43)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(first["enregistrements"], same["enregistrements"])
        self.assertNotEqual(first["enregistrements"], other["enregistrements"])
        self.assertEqual(first["echantillonnage"]["selection_par_dataset"],
                         {"MediQAl": 4, "FrenchMedMCQA": 4, "MedQuAD": 4, "UltraMedical-Preference": 0})
        keys = [tuple(job["identite"][field] for field in (
            "dataset", "arborescence", "source_id", "occurrence")) for job in first["enregistrements"]]
        self.assertEqual(len(set(keys)), 12)
        self.assertTrue(any(int(job["identite"]["source_id"]) >= 12
                            for job in first["enregistrements"]))

    def test_small_or_exhausted_corpus_redistributes_its_quota(self):
        rows = [self.cases["MediQAl"][1] | {"id": str(index)} for index in range(20)]
        self.mediqal.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        self.audit.run(self.audit_path)
        packet = self.workflow.prepare_batch(self.root / "redistributed.json", limit=8, seed=42)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(packet["nombre"], 8)
        self.assertEqual(packet["echantillonnage"]["selection_par_dataset"],
                         {"MediQAl": 6, "FrenchMedMCQA": 1, "MedQuAD": 1, "UltraMedical-Preference": 0})

    def test_ultramedical_is_audited_but_never_selected_or_imported_for_triage(self):
        from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity

        self.audit.run(self.audit_path)
        packet = self.workflow.prepare_batch(self.root / "sft_batch.json", limit=100)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(packet["nombre"], 4)
        self.assertNotIn("UltraMedical-Preference", packet["echantillonnage"]["candidats_par_dataset"])
        relative, raw = self.cases["UltraMedical-Preference"]
        identity = AnnotationIdentity.from_record("UltraMedical-Preference", relative, raw, occurrence=1)
        proposal = AnnotationRecord.proposed(identity, niveau_french=None, justification="Sans objet.")

        with self.assertRaisesRegex(ValueError, "réservé au DPO"):
            self.repository.add_ai([proposal])

        with self.assertRaisesRegex(ValueError, "réservé au DPO"):
            self.workflow._expected_identities({"enregistrements": [{"identite": identity, "enregistrement": raw}]})

        self.assertFalse(self.repository.path.exists())
