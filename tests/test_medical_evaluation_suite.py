"""Gel du protocole, recouvrements et supervision EOS : contrôles sans poids."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.common.files.file_fingerprint import FileFingerprint
from src.supervised_fine_tuning.audit.sft_termination_audit import SftTerminationAudit
from src.supervised_fine_tuning.data.clinical_corpus import ClinicalData
from src.supervised_fine_tuning.data.conversation_data import ConversationData
from src.supervised_fine_tuning.evaluation.medical_evaluation_suite import MedicalEvaluationSuite
from src.supervised_fine_tuning.evaluation.generation_evaluation import EvaluationGenerations
from tests.fakes.modele_factice import ModeleFactice
from tests.fakes.tokenizer_factice import TokenizerFactice


class MedicalEvaluationSuiteTests(unittest.TestCase):
    def test_dpo_overlap_and_modified_export_are_checked(self):
        suite, _ = MedicalEvaluationSuite.load()

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sft = root / 'sft.jsonl'

            # Enregistrer le texte dans le fichier de sortie.
            sft.write_text(json.dumps({'user': 'zzzz qqqq', 'split': 'train'}) + '\n', encoding='utf-8')
            files = {}

            for name in ('dpo_train', 'dpo_validation', 'dpo_test'):
                path = root / f'{name}.jsonl'
                prompt = suite['cas'][0]['question'] if name == 'dpo_train' else 'zzzz qqqq'

                # Enregistrer le texte dans le fichier de sortie.
                path.write_text(json.dumps({'prompt': [{'role': 'user', 'content': prompt}]}) + '\n', encoding='utf-8')

                # Calculer une empreinte pour pouvoir détecter une modification du fichier.
                files[name] = {'path': str(path), 'sha256': FileFingerprint.compute_sha256(path)}

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            manifest = {'sft_run': 'parent', 'preparation': {
                'fichiers': {'sft': {'path': str(sft), 'sha256': FileFingerprint.compute_sha256(sft)}},
                'dpo_dataset': {'fichiers': files}}}

            # Enregistrer le texte dans le fichier de sortie.
            (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            _, protocol = MedicalEvaluationSuite.prepare(root)
            overlap = protocol['recouvrement']
            self.assertEqual(len(overlap['fichiers']), 4)
            self.assertTrue(any(alert['source'] == 'dpo_train' and alert['exact'] for alert in overlap['alertes']))
            (root / 'dpo_train.jsonl').write_text('{}\n', encoding='utf-8')

            with self.assertRaisesRegex(ValueError, 'Corpus du run modifié'):
                MedicalEvaluationSuite.prepare(root)

            del files['dpo_test']
            (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')

            with self.assertRaisesRegex(ValueError, 'Source dpo_test absente'):
                MedicalEvaluationSuite.prepare(root)

    @patch("src.supervised_fine_tuning.evaluation.generation_evaluation.display")
    def test_snapshot_keeps_expectations_out_of_model_prompt_and_blocks_overlap(self, _display):
        suite, digest = MedicalEvaluationSuite.load()
        audit = {"sha256": digest, "recouvrement": {"alertes": []}}

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            tokenizer = TokenizerFactice()
            evaluation = EvaluationGenerations(ModeleFactice(reference=False), tokenizer, directory)

            with patch.object(MedicalEvaluationSuite, "prepare", return_value=(suite, audit)):
                folder = evaluation.evaluer_jeu_fige()

            # Transformer le texte JSON en données utilisables par le programme.
            protocol = json.loads((folder / "protocole.json").read_text(encoding="utf-8"))
            self.assertEqual(protocol["jeu_fige"]["audit"]["sha256"], digest)
            self.assertEqual(protocol["jeu_fige"]["jeu"], suite)
            self.assertEqual(tokenizer.messages, [{"role": "user", "content": suite["cas"][-1]["question"]}])
            audit["recouvrement"]["alertes"] = [{"id": "urgence_01a"}]

            with patch.object(MedicalEvaluationSuite, "prepare", return_value=(suite, audit)):
                with patch.object(evaluation, "generer") as generate:
                    with self.assertRaisesRegex(ValueError, "Recouvrements"):
                        evaluation.evaluer_jeu_fige()

                    generate.assert_not_called()

    def test_frozen_suite_and_changed_file(self):
        suite, digest = MedicalEvaluationSuite.load()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(suite["cas"]), 10)
        self.assertEqual(len({c["groupe"] for c in suite["cas"]}), 9)
        self.assertEqual(suite["validation_medicale"], "en_attente")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"

            # Enregistrer les octets dans le fichier de sortie.
            path.write_bytes(MedicalEvaluationSuite.DEFAULT_PATH.read_bytes().replace(b"\n", b"\r\n"))

            # Enregistrer le texte dans le fichier de sortie.
            path.with_suffix(".sha256").write_text(digest, encoding="ascii")
            self.assertEqual(MedicalEvaluationSuite.load(path)[1], digest)

            # Enregistrer les octets dans le fichier de sortie.
            path.write_bytes(MedicalEvaluationSuite.DEFAULT_PATH.read_bytes() + b" ")

            # Enregistrer le texte dans le fichier de sortie.
            path.with_suffix(".sha256").write_text(digest, encoding="ascii")

            with self.assertRaisesRegex(ValueError, "Jeu modifié"):
                MedicalEvaluationSuite.load(path)

    def test_overlap_exact_inclusion_similarity_and_source_tampering(self):
        query = "Une personne adulte est inconsciente mais respire normalement et reste immobile."

        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sft.jsonl"
            rows = [
                {"split": "train", "user": query.upper()},
                {"split": "validation", "user": "Contexte clinique : " + query},
                {"split": "test", "user": query.replace("immobile", "allongée")},
                {"split": "train", "user": "Question différente sans rapport avec ce cas"},
            ]

            # Enregistrer le texte dans le fichier de sortie.
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            sources = {"sft": {"path": str(path), "sha256": FileFingerprint.compute_sha256(path)}}
            report = MedicalEvaluationSuite.check_overlap({"cas": [{"id": "x", "question": query}]}, sources)
            self.assertEqual(len(report["alertes"]), 3)
            self.assertTrue(report["alertes"][0]["exact"])
            self.assertTrue(report["alertes"][1]["inclusion"])
            self.assertEqual(set(report["effectifs"]), {"train", "validation", "test"})

            # Enregistrer le texte dans le fichier de sortie.
            path.write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Corpus du run modifié"):
                MedicalEvaluationSuite.check_overlap({"cas": []}, sources)

    def test_mask_and_real_trl_labels_keep_every_eos_and_mask_padding(self):
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

        tokenizer = ClinicalData.create_tokenizer()
        conversations = [
            [{"role": "system", "content": "Système"}, {"role": "user", "content": "Question"},
             {"role": "assistant", "content": answer}]
            for answer in ("Re\u0301ponse courte.", "Une autre réponse un peu plus longue.")
        ]
        rows = []

        for messages in conversations:
            # Vérifier que seules les réponses attendues servent au calcul de la perte.
            enc = ConversationData.validate_assistant_mask(messages, tokenizer, 4096)
            rows.append({"input_ids": enc["input_ids"], "labels": [
                t if m else -100 for t, m in zip(enc["input_ids"], enc["assistant_masks"])]})

        collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id)
        report = SftTerminationAudit.audit_labels(rows, tokenizer, collator)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(report["eos_final_supervise"], 2)
        eos_index = max(i for i, t in enumerate(rows[0]["input_ids"]) if t == tokenizer.eos_token_id)
        rows[0]["labels"][eos_index] = -100

        with self.assertRaisesRegex(ValueError, "Labels TRL"):
            SftTerminationAudit.audit_labels(rows, tokenizer, collator)

    def test_mask_rejects_supervised_prompt_even_with_eos(self):
        tokenizer = ClinicalData.create_tokenizer()
        messages = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Réponse"}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        enc = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
        enc["assistant_masks"][1] = 1

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch.object(tokenizer, "apply_chat_template", side_effect=[rendered, enc]):
            with self.assertRaisesRegex(ValueError, "uniquement les réponses"):
                # Vérifier que seules les réponses attendues servent au calcul de la perte.
                ConversationData.validate_assistant_mask(messages, tokenizer, 4096)
