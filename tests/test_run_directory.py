"""Rotation des exports sans perte du modèle courant ou de sa filiation."""

import json
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from src.supervised_fine_tuning.training.run_directory import RunDirectory


class RunDirectoryTests(unittest.TestCase):
    @staticmethod
    def _rename_with_pending_denied(pending, error, path, target, family):
        if path == pending:
            raise error

        return Path.rename(path, target)

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.family = self.root / "runs/clinical_triage_sft"

    @staticmethod
    def export(run):
        # Créer le dossier de sortie s’il n’existe pas encore.
        (run / "LORA").mkdir(parents=True)

        for name in ("manifest.json", "bilan.json", "LORA/adapter_config.json"):
            # Enregistrer le texte dans le fichier de sortie.
            (run / name).write_text("{}", encoding="utf-8")

        # Enregistrer les octets dans le fichier de sortie.
        (run / "LORA/adapter_model.safetensors").write_bytes(b"fixture")

    def test_success_archives_previous_current_and_preserves_date(self):
        first = RunDirectory(self.family / "current")
        first.create()
        self.export(first.work)
        first.publish()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(first.publish(), self.family / "current")
        second = RunDirectory(self.family / "current")
        second.create()
        self.assertEqual(RunDirectory.identity(second.target), first.training_date)
        self.export(second.work)
        second.publish()
        self.assertEqual(RunDirectory.identity(second.target), second.training_date)
        self.assertTrue((self.family / "archives" / first.training_date / "bilan.json").is_file())

    def test_failed_export_preserves_current(self):
        current = self.family / "current"
        self.export(current)
        run = RunDirectory(current)
        run.create()

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "incomplet"):
            run.publish()

        self.assertTrue((current / "bilan.json").is_file())

    def test_windows_transient_denial_is_retried(self):
        error = PermissionError("handle Windows occupé")
        error.winerror = 5

        with patch.object(Path, "rename", side_effect=[error, None]) as rename, patch(
            "src.supervised_fine_tuning.training.run_directory.time.sleep"
        ) as sleep:
            RunDirectory._move(self.family / "source", self.family / "target", self.family)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(rename.call_count, 2)
        sleep.assert_called_once_with(0.25)

    def test_permanent_denial_rolls_back_and_saved_export_can_be_resumed(self):
        first = RunDirectory(self.family / "current")
        first.create()
        self.export(first.work)
        first.publish()
        second = RunDirectory(first.target)
        second.create()
        self.export(second.work)
        (second.work / "manifest.json").write_text(json.dumps({"training_date": second.training_date}))
        error = PermissionError("handle Windows occupé")
        error.winerror = 5
        from functools import partial

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.object(RunDirectory, "_move", side_effect=partial(
            self._rename_with_pending_denied, second.work, error
        )), patch(
            "src.supervised_fine_tuning.training.run_directory.time.sleep"
        ) as sleep:
            with self.assertRaises(PermissionError):
                second.publish()

        sleep.assert_not_called()
        self.assertEqual(RunDirectory.identity(first.target), first.training_date)
        self.assertTrue((second.work / "LORA/adapter_model.safetensors").is_file())
        self.assertEqual(RunDirectory.resume_publish(second.work), first.target)
        self.assertEqual(RunDirectory.identity(first.target), second.training_date)
        self.assertTrue((self.family / "archives" / first.training_date / "bilan.json").is_file())

    def test_resume_rejects_mismatched_identity(self):
        run = RunDirectory(self.family / "current")
        run.create()
        self.export(run.work)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "identité"):
            RunDirectory.resume_publish(run.work)


    def test_reference_follows_original_sft_after_current_rotation(self):
        first = RunDirectory(self.family / "current")
        first.create()
        self.export(first.work)
        first.publish()
        manifest = {"sft_run": str(first.target), "sft_run_id": first.training_date}
        second = RunDirectory(first.target)
        second.create()
        self.export(second.work)
        second.publish()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(RunDirectory.sft_reference(manifest, self.root),
                         self.family / "archives" / first.training_date)

    def test_archive_collision_preserves_both_exports(self):
        first = RunDirectory(self.family / "current")
        first.create()
        self.export(first.work)
        first.publish()
        (self.family / "archives" / first.training_date).mkdir(parents=True)
        second = RunDirectory(first.target)
        second.create()
        self.export(second.work)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(FileExistsError):
            second.publish()

        self.assertTrue((first.target / "bilan.json").is_file())
        self.assertTrue((second.work / "bilan.json").is_file())


    def test_older_training_cannot_replace_newer_current(self):
        first = RunDirectory(self.family / "current")
        first.create()
        self.export(first.work)
        first.publish()
        older = RunDirectory(first.target)
        older.training_date = "20000101T000000000000Z"
        older.create()
        self.export(older.work)

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, "plus récent"):
            older.publish()

        self.assertEqual(RunDirectory.identity(first.target), first.training_date)
