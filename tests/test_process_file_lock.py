"""Exclusion entre processus et libération des verrous sans suppression du fichier."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.common.files.process_file_lock import ProcessFileLock


class ProcessFileLockTests(unittest.TestCase):
    def test_another_process_is_rejected_and_the_lock_is_reusable(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "run.lock"
            code = ("from pathlib import Path\nimport sys\n"
                    "from src.common.files.process_file_lock import ProcessFileLock\n"
                    "with ProcessFileLock(Path(sys.argv[1])):\n    print('acquired')\n")

            # Empêcher deux processus de modifier ces fichiers en même temps.
            with ProcessFileLock(path):
                result = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(path)],
                                        capture_output=True, text=True, timeout=15,
                                        cwd=Path(__file__).resolve().parents[1])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("autre", result.stderr)

            result = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(path)],
                                    capture_output=True, text=True, timeout=15,
                                    cwd=Path(__file__).resolve().parents[1])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("acquired", result.stdout)
            self.assertTrue(path.exists())

    def test_exception_releases_the_lock(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "run.lock"

            with self.assertRaises(ValueError):
                # Empêcher deux processus de modifier ces fichiers en même temps.
                with ProcessFileLock(path):
                    raise ValueError("fixture")

            # Empêcher deux processus de modifier ces fichiers en même temps.
            with ProcessFileLock(path):
                with self.assertRaises(RuntimeError):
                    # Empêcher deux processus de modifier ces fichiers en même temps.
                    with ProcessFileLock(path):
                        self.fail("Two holders acquired the same lock")
