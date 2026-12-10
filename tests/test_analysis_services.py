"""Vérifier les audits du corpus SFT et des masques sauvegardés."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.supervised_fine_tuning.audit.clinical_run_audit import ClinicalRunAudit


class AnalysisServicesTests(unittest.TestCase):
    @patch("src.supervised_fine_tuning.data.project_corpus.ProjectCorpus.prepare_sft")
    def test_saved_run_audit_checks_masks_and_rejects_modified_sources(self, prepare):
        """Contrôler un export actuel, ses trois partitions et les masques réels."""

        from src.supervised_fine_tuning.audit.sft_termination_audit import SftTerminationAudit
        from src.supervised_fine_tuning.data.clinical_corpus import ClinicalData

        tokenizer = ClinicalData.create_tokenizer()

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            run = Path(directory)

            # Créer le dossier de sortie s’il n’existe pas encore.
            (run / "LORA").mkdir()

            # Enregistrer le texte dans le fichier de sortie.
            (run / "LORA/adapter_config.json").write_text("{}", encoding="utf-8")
            source = run / "sft.jsonl"
            records = [{"user": "Question " + split, "answer": "Réponse fixture",
                        "task": "medical_question", "split": split}
                       for split in ("train", "validation", "test")]

            # Convertir les données en texte JSON pour les conserver ou les transmettre.
            content = "".join(json.dumps(row) + "\n" for row in records)

            # Enregistrer le texte dans le fichier de sortie.
            source.write_text(content, encoding="utf-8")

            # Calculer une empreinte pour identifier ce contenu.
            files = {"sft": {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}}
            template = run / "chat_template.jinja"

            # Enregistrer le texte dans le fichier de sortie.
            template.write_text(tokenizer.chat_template, encoding="utf-8")
            preparation = {"root": str(run), "max_length": 1024, "seed": 42,
                           "annotations_sha256": "fixture", "fichiers": files}

            # Calculer une empreinte pour identifier ce contenu.
            manifest = {"corpus": "project-medical-triage", "fichiers": files,
                        "preparation": preparation, "sft_config": {"max_length": 1024},
                        "template_sha256": hashlib.sha256(template.read_bytes()).hexdigest()}

            # Enregistrer le texte dans le fichier de sortie.
            (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            prepare.return_value = ({}, {"annotations_sha256": "fixture"})
            report = ClinicalRunAudit.audit_saved_run(run)
            self.assertEqual(report["annotations_sha256"], "fixture")
            self.assertNotIn("include_dpo", prepare.call_args.kwargs)

            with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer):
                masks = SftTerminationAudit.audit_saved_run(run)
                self.assertEqual(masks["conversations_verifiees"], {"train": 1, "validation": 1, "test": 1})
                self.assertTrue(masks["template_identique"])
                self.assertTrue(masks["prefixe_generation_identique"])
                self.assertEqual(masks["eos_token_id"], tokenizer.eos_token_id)
                self.assertNotEqual(masks["eos_token_id"], masks["pad_token_id"])

                # Enregistrer le texte dans le fichier de sortie.
                source.write_text("source modifiée", encoding="utf-8")

                with self.assertRaisesRegex(ValueError, "Source préparée modifiée"):
                    ClinicalRunAudit.audit_saved_run(run)

                with self.assertRaisesRegex(ValueError, "Corpus modifié"):
                    SftTerminationAudit.audit_saved_run(run)

                source.write_text(content, encoding="utf-8")
                template.write_text("template modifié", encoding="utf-8")

                with self.assertRaisesRegex(ValueError, "Template du run modifié"):
                    SftTerminationAudit.audit_saved_run(run)
