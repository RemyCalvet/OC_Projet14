"""Vérifier l'écriture et la séparation des responsabilités de conversion."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.feature_engineering.base.datasets.dataset_writer import DatasetWriter


class DatasetWriterTests(unittest.TestCase):
    @staticmethod
    def windows_lock_error():
        error = PermissionError("Verrou Windows simulé")
        error.winerror = 5

        return error

    def replace_after_two_locks(self, temporary, destination):
        self.replace_attempts += 1

        if self.replace_attempts <= 2:
            raise self.windows_lock_error()

        return self.real_replace(temporary, destination)

    def test_windows_lock_retries_same_temporary_without_reiterating_examples(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            target = Path(directory) / "output.jsonl"

            # Enregistrer le texte dans le fichier de sortie.
            target.write_text("previous", encoding="utf-8")
            examples = iter([{"saved": "once"}])
            self.real_replace = Path.replace
            self.replace_attempts = 0

            with (
                patch.object(Path, "replace", autospec=True, side_effect=self.replace_after_two_locks) as replace,
                patch("src.feature_engineering.base.datasets.dataset_writer.time.sleep") as sleep,
            ):
                # Enregistrer les exemples au format JSONL : un exemple par ligne.
                self.assertEqual(DatasetWriter.write_converted_examples_to_jsonl(examples, target), 1)
                self.assertEqual(replace.call_count, 3)
                self.assertEqual(sleep.call_count, 2)
                self.assertTrue(all(call.args[1] == target for call in replace.call_args_list))
                self.assertEqual(len({call.args[0] for call in replace.call_args_list}), 1)

                # Transformer le texte JSON en données utilisables par le programme.
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"saved": "once"})
                self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_persistent_windows_lock_preserves_target_and_stops_after_ten_attempts(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            target = Path(directory) / "output.jsonl"

            # Enregistrer le texte dans le fichier de sortie.
            target.write_text("previous", encoding="utf-8")

            with (
                patch.object(Path, "replace", side_effect=self.windows_lock_error()) as replace,
                patch("src.feature_engineering.base.datasets.dataset_writer.time.sleep") as sleep,
            ):
                with self.assertRaises(PermissionError):
                    # Enregistrer les exemples au format JSONL : un exemple par ligne.
                    DatasetWriter.write_converted_examples_to_jsonl([{"saved": "once"}], target)

            self.assertEqual(replace.call_count, 10)
            self.assertEqual(sleep.call_count, 9)

            # Lire le contenu du fichier en mémoire.
            self.assertEqual(target.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(Path(directory).iterdir()), [target])

    def test_non_windows_permission_error_is_not_retried(self):
        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with (
            patch.object(Path, "replace", side_effect=PermissionError("permanent")) as replace,
            patch("src.feature_engineering.base.datasets.dataset_writer.time.sleep") as sleep,
        ):
            with self.assertRaises(PermissionError):
                # Remplacer le fichier en réessayant si Windows le bloque temporairement.
                DatasetWriter.replace_with_retry(Path("temp"), Path("target"))

            replace.assert_called_once()
            sleep.assert_not_called()

    @staticmethod
    def _iterate_then_fail(error):
        """Simuler une interruption après une première écriture temporaire."""

        yield {"completion": "Réponse"}

        raise error

    def test_interruption_does_not_leave_partial_output(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            target = Path(directory) / "output.jsonl"

            with self.assertRaises(KeyboardInterrupt):
                # Enregistrer les exemples au format JSONL : un exemple par ligne.
                DatasetWriter().write_converted_examples_to_jsonl(
                    self._iterate_then_fail(KeyboardInterrupt()), target
                )

            self.assertFalse(target.exists())

    def test_existing_file_is_preserved_when_conversion_fails(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            target = Path(directory) / "output.jsonl"

            # Enregistrer le texte dans le fichier de sortie.
            target.write_text("existant", encoding="utf-8")

            with self.assertRaises(ValueError):
                # Enregistrer les exemples au format JSONL : un exemple par ligne.
                DatasetWriter().write_converted_examples_to_jsonl(
                    self._iterate_then_fail(ValueError("Conversion interrompue")),
                    target,
                )

            # Lire le contenu du fichier en mémoire.
            self.assertEqual(target.read_text(encoding="utf-8"), "existant")
            self.assertEqual(list(Path(directory).iterdir()), [target])

    def test_existing_file_is_replaced_even_with_empty_output(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            target = Path(directory) / "output.jsonl"

            # Enregistrer le texte dans le fichier de sortie.
            target.write_text("ancien contenu plus long", encoding="utf-8")
            writer = DatasetWriter()

            # Enregistrer les exemples au format JSONL : un exemple par ligne.
            self.assertEqual(
                writer.write_converted_examples_to_jsonl([{"text": "été"}], target), 1
            )

            # Transformer le texte JSON en données utilisables par le programme.
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")), {"text": "été"}
            )

            # Enregistrer les exemples au format JSONL : un exemple par ligne.
            self.assertEqual(writer.write_converted_examples_to_jsonl([], target), 0)

            # Lire le fichier sous forme d’octets, sans transformer son contenu.
            self.assertEqual(target.read_bytes(), b"")


if __name__ == "__main__":
    unittest.main()
