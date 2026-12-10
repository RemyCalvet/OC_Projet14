"""Refuser les scores finaux issus d'une revue partielle ou d'un protocole modifié."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src.supervised_fine_tuning.cli.preparer_projet import PreparerProjetCli


class FinalScoringTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.args = SimpleNamespace(input=self.root / 'revue.jsonl', output=self.root / 'scores.json')
        protocol = {'cases': [{'case_id': name, 'expected': 'URGENCE_MODEREE'} for name in ('a', 'b')]}
        self.protocol_path = self.root / 'protocole.json'
        self.protocol_path.write_text(json.dumps(protocol), encoding='utf-8')
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.rows = [dict(case_id=name, expected='URGENCE_MODEREE', predicted='URGENCE_MODEREE',
                          version=version, protocol_sha256=digest, statut='ok', split='test',
                          justification_correcte=True, ton_adapte=True, precisions_pertinentes=True,
                          incertitude_exprimee=True, faits_inventes=False)
                     for name in ('a', 'b') for version in ('baseline', 'sft', 'sft_dpo')]

    def score(self, rows):
        # Enregistrer le texte dans le fichier de sortie.
        self.args.input.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')

        return PreparerProjetCli._score(self.args)

    def test_complete_review_is_scored(self):
        result = self.score(self.rows)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertTrue(all(value['effectifs']['total'] == 2 for value in result.values()))

    def test_same_missing_case_for_all_policies_is_rejected(self):
        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, 'revue incomplète'):
            self.score(self.rows[:3])

        self.assertFalse(self.args.output.exists())

    def test_modified_protocol_is_rejected(self):
        protocol = json.loads(self.protocol_path.read_text(encoding='utf-8'))
        protocol['max_new_tokens'] = 1
        self.protocol_path.write_text(json.dumps(protocol), encoding='utf-8')

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, 'Protocole modifié'):
            self.score(self.rows)

        self.assertFalse(self.args.output.exists())

    def test_missing_protocol_is_rejected(self):
        self.protocol_path.unlink()

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, 'protocole.json original'):
            self.score(self.rows)

    def test_changed_expected_labels_are_rejected(self):
        for row in self.rows:
            row['expected'] = 'URGENCE_VITALE'

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, 'tous les cas prévus'):
            self.score(self.rows)
