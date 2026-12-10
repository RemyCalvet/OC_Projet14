"""Vérifier la conservation des conversations et des partitions officielles."""

import json
import unittest
from copy import deepcopy
from ijson.common import JSONError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from src.feature_engineering.privacy.dpo_privacy_preparation import DpoPrivacyPreparation
from src.feature_engineering.base.processing.dpo_dataset_pipeline import DpoDatasetPipeline
from src.feature_engineering.base.processing.dpo_partition_guard import DpoPartitionGuard
from src.common.files.file_fingerprint import FileFingerprint
from src.supervised_fine_tuning.data.dpo_corpus import DpoCorpus
from src.feature_engineering.privacy.presidio_redactor import PresidioRedactor
from src.feature_engineering.privacy.dpo_privacy_cache import DpoPrivacyCache

ORIGINAL_REPLACE = Path.replace


class DpoDatasetPipelineTests(unittest.TestCase):
    def test_existing_presidio_export_is_separated_without_new_nlp(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'data/datasets/UltraMedical-Preference/data'
            source.mkdir(parents=True)
            configuration = root / DpoPrivacyPreparation.CONFIG
            configuration.parent.mkdir(parents=True)
            configuration.write_text('{}', encoding='utf-8')
            redactor = Mock()
            redactor.redact_batch.side_effect = self.mask_test_batch
            privacy = DpoPrivacyPreparation(redactor, {})
            for split in ('train', 'dev', 'test'):
                prompt = [dict(role='user', content=f'Unique {split}')]
                row = dict(chosen=prompt + [dict(role='assistant', content='A')],
                           rejected=prompt + [dict(role='assistant', content='B')])
                (source / f'{split}.json').write_text(json.dumps([row]), encoding='utf-8')
            output = root / 'export'
            pipeline = DpoDatasetPipeline(root)
            with patch.object(DpoPrivacyPreparation, 'from_root', return_value=privacy):
                report = pipeline.prepare(output)
            # Reconstituer un export v1 vérifiable avec un contexte commun dans les 3 partitions.
            context = [dict(role='user', content='Shared context')]
            shared = dict(chosen=context + [dict(role='assistant', content='A')],
                          rejected=context + [dict(role='assistant', content='B')])
            masked = privacy.redact_batch([pipeline.prepare_pair(shared)])[0]
            for original, split in pipeline.SPLITS.items():
                path = source / f'{original}.json'
                path.write_text(json.dumps(json.loads(path.read_text(encoding='utf-8')) + [shared]), encoding='utf-8')
                target = output / f'dpo_{split}.jsonl'
                with target.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(masked) + '\n')
                report['partitions'][split] = 2
                report['sources'][original]['sha256'] = FileFingerprint.compute_sha256(path)
                report['fichiers'][f'dpo_{split}']['sha256'] = FileFingerprint.compute_sha256(target)
            report.update(mode='ultramedical_presidio_v1', exclusions={}, paires_exportees=6)
            report['presidio']['paires_traitees'] = 6
            manifest = output / 'preparation_dpo.json'
            manifest.write_text(json.dumps(report), encoding='utf-8')
            before = manifest.read_bytes()
            redactor.reset_mock()
            # Un fichier source modifié bloque la migration sans remplacer l’ancien manifeste.
            train = source / 'train.json'
            raw = train.read_bytes()
            train.write_bytes(raw + b' ')
            with self.assertRaisesRegex(ValueError, 'modifié'):
                pipeline.separate_existing(output)
            self.assertEqual(manifest.read_bytes(), before)
            train.write_bytes(raw)
            report = pipeline.separate_existing(output)
            self.assertEqual(report['partitions'], dict(train=1, validation=1, test=2))
            self.assertEqual(report['exclusions'], dict(train=1, validation=1, test=0))
            self.assertEqual(pipeline.separate_existing(output), report)
            redactor.redact_batch.assert_not_called()
            DpoCorpus.load(output)

    def test_contexts_are_separated_before_and_after_masking(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'data/datasets/UltraMedical-Preference/data'
            source.mkdir(parents=True)
            # Même entrée malgré casse, espaces, consigne différente et réponses différentes.
            # Deux adresses distinctes deviennent aussi la même entrée après masquage.
            prompts = {
                'train': ['Unique train', ' Shared QUESTION ', 'patient@example.com'],
                'dev': ['Unique validation', 'shared question', 'other@example.com'],
                'test': ['Unique test', 'SHARED   QUESTION'],
            }
            for split, texts in prompts.items():
                rows = []
                for text in texts:
                    context = [dict(role='system', content=f'Instruction {split}'),
                               dict(role='user', content=text)]
                    rows.append(dict(chosen=context + [dict(role='assistant', content=f'A {split}')],
                                     rejected=context + [dict(role='assistant', content=f'B {split}')]))
                (source / f'{split}.json').write_text(json.dumps(rows), encoding='utf-8')
            redactor = Mock()
            redactor.redact_batch.side_effect = self.mask_colliding_emails
            privacy = DpoPrivacyPreparation(redactor, {})
            with patch.object(DpoPrivacyPreparation, 'from_root', return_value=privacy):
                report = DpoDatasetPipeline(root).prepare(root / 'export')
            partitions, _ = DpoCorpus.load(root / 'export')
            self.assertEqual(report['partitions'], dict(train=1, validation=2, test=2))
            self.assertEqual(report['exclusions'], dict(train=2, validation=1, test=0))
            self.assertEqual(report['presidio']['paires_traitees'], 8)
            self.assertEqual(partitions['test'][1]['chosen'][0]['content'], 'A test')
            # Une modification accompagnée d’empreintes recalculées ne doit pas contourner le contrôle.
            export = root / 'export'
            validation_path = export / 'dpo_validation.jsonl'
            train_path = export / 'dpo_train.jsonl'
            train_path.write_bytes(validation_path.read_bytes())
            report['partitions']['train'] = 2
            report['paires_exportees'] += 1
            report['exclusions']['train'] -= 1
            report['fichiers']['dpo_train']['sha256'] = FileFingerprint.compute_sha256(train_path)
            (export / 'preparation_dpo.json').write_text(json.dumps(report), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'non disjointes'):
                DpoCorpus.load(export)

    def test_transitive_links_protect_test_even_when_masking_changes_context(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            examples = {'train': [self.guard_row('own train', 'own train'), self.guard_row('A', 'B')],
                        'validation': [self.guard_row('own validation', 'own validation'), self.guard_row('B', 'C')],
                        'test': [self.guard_row('C', 'D')]}
            for split, rows in examples.items():
                (directory / f'dpo_{split}.jsonl').write_text(
                    ''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            counts, excluded = DpoPartitionGuard.filter_exports(directory)
            self.assertEqual(counts, dict(train=1, validation=1, test=1))
            self.assertEqual(excluded, dict(train=1, validation=1, test=0))
            self.assertNotIn(DpoPartitionGuard.SOURCE_KEY,
                             next(DpoPartitionGuard.rows(directory / 'dpo_test.jsonl')))

    def test_empty_partition_after_filtering_blocks_publication(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            row = dict(prompt=[dict(role='user', content='Same context')])
            row[DpoPartitionGuard.SOURCE_KEY] = DpoPartitionGuard.prompt_key(row)
            for split in ('train', 'validation', 'test'):
                (directory / f'dpo_{split}.jsonl').write_text(json.dumps(row), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'vide après séparation'):
                DpoPartitionGuard.filter_exports(directory)

    @staticmethod
    def guard_row(raw, masked):
        pair = dict(prompt=[dict(role='user', content=raw)])
        key = DpoPartitionGuard.prompt_key(pair)
        return dict(prompt=[dict(role='user', content=masked)],
                    **{DpoPartitionGuard.SOURCE_KEY: key})

    @staticmethod
    def mask_colliding_emails(texts, **kwargs):
        return [t.replace('patient@example.com', '[IDENTIFIANT_MASQUE]').replace(
            'other@example.com', '[IDENTIFIANT_MASQUE]') for t in texts]

    @staticmethod
    def fail_manifest_publication(path, destination):
        if path.name == 'preparation_dpo.json' and path.parent.name == 'staged':
            raise OSError('publication interrompue')

        return ORIGINAL_REPLACE(path, destination)

    def test_publication_failure_restores_all_previous_files(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            output = Path(directory)
            staged = output / 'staged'

            # Créer le dossier de sortie s’il n’existe pas encore.
            staged.mkdir()
            names = ('dpo_train.jsonl', 'dpo_validation.jsonl', 'dpo_test.jsonl', 'preparation_dpo.json')

            for name in names:
                # Enregistrer le texte dans le fichier de sortie.
                (output / name).write_text('previous', encoding='utf-8')
                (staged / name).write_text('new', encoding='utf-8')

            with patch.object(Path, 'replace', self.fail_manifest_publication):
                with self.assertRaisesRegex(OSError, 'publication interrompue'):
                    DpoDatasetPipeline._publish(staged, output)

            # Lire le contenu du fichier en mémoire.
            self.assertTrue(all((output / name).read_text(encoding='utf-8') == 'previous' for name in names))

    def test_failed_reexport_preserves_loadable_previous_dataset(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'data/datasets/UltraMedical-Preference/data'

            # Créer le dossier de sortie s’il n’existe pas encore.
            source.mkdir(parents=True)
            prompt = [dict(role='user', content='Question')]
            row = dict(chosen=prompt + [dict(role='assistant', content='A')],
                       rejected=prompt + [dict(role='assistant', content='B')])

            for split in ('train', 'dev', 'test'):
                # Enregistrer le texte dans le fichier de sortie.
                distinct = deepcopy(row)
                distinct['chosen'][0]['content'] = distinct['rejected'][0]['content'] = f'Question {split}'
                (source / f'{split}.json').write_text(json.dumps([distinct]), encoding='utf-8')

            output = root / 'export'
            redactor = Mock()
            redactor.redact_batch.side_effect = self.mask_test_batch
            privacy = DpoPrivacyPreparation(redactor, {})

            with patch.object(DpoPrivacyPreparation, 'from_root', return_value=privacy):
                pipeline = DpoDatasetPipeline(root)
                pipeline.prepare(output)
                previous = DpoCorpus.load(output)
                row['chosen'][-1]['content'] = 'New response'

                # Enregistrer le texte dans le fichier de sortie.
                (source / 'train.json').write_text(json.dumps([row]), encoding='utf-8')
                (source / 'dev.json').write_text('invalid json', encoding='utf-8')

                with self.assertRaises(JSONError):
                    pipeline.prepare(output)

                self.assertEqual(DpoCorpus.load(output), previous)

    def test_batch_only_reanalyzes_changed_texts(self):
        engine = Mock()
        engine.analyze_iterator.side_effect = [[[Mock(start=0, end=4)], []], [[]]]

        with patch('presidio_analyzer.BatchAnalyzerEngine', return_value=engine):
            # Masquer les données personnelles dans tout le lot de textes.
            masked = PresidioRedactor(analyzer=Mock()).redact_batch(['John', 'Other text'])

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(masked, ['[IDENTIFIANT_MASQUE]', 'Other text'])
        self.assertEqual(engine.analyze_iterator.call_count, 2)
        self.assertEqual(engine.analyze_iterator.call_args_list[1].args[0], ['[IDENTIFIANT_MASQUE]'])

    def test_persistent_cache_scoped_to_policy_and_checks_integrity(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'cache.sqlite3'

            with DpoPrivacyCache(path, 'policy1') as cache:
                cache.put_many([('patient@example.com', '[IDENTIFIANT_MASQUE]')])

            # Lire le fichier sous forme d’octets, sans transformer son contenu.
            self.assertNotIn(b'patient@example.com', path.read_bytes())

            with DpoPrivacyCache(path, 'policy2') as cache:
                self.assertIsNone(cache.get('patient@example.com'))

            with DpoPrivacyCache(path, 'policy1') as cache:
                self.assertEqual(cache.get('patient@example.com'), '[IDENTIFIANT_MASQUE]')
                cache.connection.execute("UPDATE texts SET value='modified'")
                cache.connection.commit()
                self.assertIsNone(cache.get('patient@example.com'))

    @staticmethod
    def mask_test_email(text, *, language):
        return text.replace('patient@example.com', '[IDENTIFIANT_MASQUE]')

    @classmethod
    def mask_test_batch(cls, texts, *, language, batch_size):
        return [cls.mask_test_email(text, language=language) for text in texts]

    def test_all_pairs_preserved_and_tampering_rejected(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'data/datasets/UltraMedical-Preference/data'

            # Créer le dossier de sortie s’il n’existe pas encore.
            source.mkdir(parents=True)
            prompt = [{'role': 'user', 'content': ' Original question patient@example.com '}]
            row = {'prompt': ' Original question ',
                   'chosen': prompt + [{'role': 'assistant', 'content': 'A' * 10000}],
                   'rejected': prompt + [{'role': 'assistant', 'content': 'B patient@example.com'}]}

            for split in ('train', 'dev', 'test'):
                # Enregistrer le texte dans le fichier de sortie.
                distinct = deepcopy(row)
                distinct['chosen'][0]['content'] = distinct['rejected'][0]['content'] = f' Original question patient@example.com {split} '
                (source / f'{split}.json').write_text(json.dumps([distinct, distinct]), encoding='utf-8')

            output = root / 'export'
            redactor = Mock()
            redactor.redact.side_effect = self.mask_test_email
            redactor.redact_batch.side_effect = self.mask_test_batch
            privacy = DpoPrivacyPreparation(redactor, {})

            with patch.object(DpoPrivacyPreparation, 'from_root', return_value=privacy):
                report = DpoDatasetPipeline(root).prepare(output)
                redactor.redact.assert_not_called()
                self.assertEqual(redactor.redact_batch.call_count, 3)
                redactor.redact_batch.reset_mock()
                resumed = DpoDatasetPipeline(root).prepare(output)
                redactor.redact_batch.assert_not_called()
                self.assertEqual(resumed['presidio']['lots_repris'], 3)

            partitions, loaded = DpoCorpus.load(output)
            self.assertEqual(resumed, loaded)
            self.assertEqual(report['partitions'], dict(train=2, validation=2, test=2))
            self.assertEqual(partitions['train'][0]['prompt'][0]['content'],
                             ' Original question [IDENTIFIANT_MASQUE] train ')
            self.assertEqual(partitions['train'][0]['chosen'], row['chosen'][-1:])
            self.assertEqual(partitions['train'][0]['rejected'][0]['content'], 'B [IDENTIFIANT_MASQUE]')
            self.assertEqual(report['presidio']['paires_traitees'], 6)
            self.assertEqual(report['presidio']['paires_modifiees'], 6)

            # Lire le contenu du fichier en mémoire.
            self.assertNotIn('patient@example.com', (output / 'dpo_train.jsonl').read_text(encoding='utf-8'))
            self.assertIn('patient@example.com', (source / 'train.json').read_text(encoding='utf-8'))
            self.assertEqual(report['exclusions'], dict(train=0, validation=0, test=0))
            path = output / 'dpo_train.jsonl'

            # Enregistrer le texte dans le fichier de sortie.
            path.write_text('{}\n', encoding='utf-8')

            with self.assertRaisesRegex(ValueError, 'modifié'):
                DpoCorpus.load(output)

    def test_missing_presidio_blocks_export(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'export'

            with patch.object(DpoPrivacyPreparation, 'from_root', side_effect=RuntimeError('Presidio absent')):
                with self.assertRaisesRegex(RuntimeError, 'Presidio absent'):
                    DpoDatasetPipeline(directory).prepare(output)

            self.assertFalse(output.exists())

    def test_modified_text_invalidates_privacy_proof(self):
        redactor = Mock()
        redactor.redact.side_effect = self.mask_test_email
        privacy = DpoPrivacyPreparation(redactor, {})
        pair = {'prompt': [{'role': 'user', 'content': 'patient@example.com'}],
                'chosen': [{'role': 'assistant', 'content': 'A'}],
                'rejected': [{'role': 'assistant', 'content': 'B'}]}
        anonymized = privacy.redact(pair)
        privacy.validate(anonymized)
        anonymized['chosen'][0]['content'] = 'patient@example.com'

        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaisesRegex(ValueError, 'preuve absente ou texte modifié'):
            privacy.validate(anonymized)

    def test_mismatched_context_fails_instead_of_silently_dropping(self):
        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ValueError):
            DpoDatasetPipeline.prepare_pair(dict(
                chosen=[dict(role='user', content='A'), dict(role='assistant', content='A')],
                rejected=[dict(role='user', content='B'), dict(role='assistant', content='B')]))

    def test_interruption_resumes_completed_batch(self):
        # Isoler les fichiers du scénario dans un dossier temporaire.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'data/datasets/UltraMedical-Preference/data'

            # Créer le dossier de sortie s’il n’existe pas encore.
            source.mkdir(parents=True)
            rows = []

            for text in ('patient@example.com', 'Another question'):
                prompt = [dict(role='user', content=text)]
                rows.append(dict(chosen=prompt + [dict(role='assistant', content='A')],
                                 rejected=prompt + [dict(role='assistant', content='B')]))

            for split in ('train', 'dev', 'test'):
                # Enregistrer le texte dans le fichier de sortie.
                distinct = deepcopy(rows)
                for row in distinct:
                    row['chosen'][0]['content'] += f' {split}'
                    row['rejected'][0]['content'] = row['chosen'][0]['content']
                (source / f'{split}.json').write_text(json.dumps(distinct), encoding='utf-8')

            redactor = Mock()
            redactor.redact_batch.side_effect = [['[IDENTIFIANT_MASQUE]', 'A', 'B'], RuntimeError('interruption')]
            privacy = DpoPrivacyPreparation(redactor, {})
            output = root / 'export'

            with patch.object(DpoPrivacyPreparation, 'from_root', return_value=privacy):
                with self.assertRaisesRegex(RuntimeError, 'interruption'):
                    DpoDatasetPipeline(root).prepare(output, batch_size=1)

                self.assertFalse((output / 'preparation_dpo.json').exists())
                redactor.redact_batch.reset_mock()
                redactor.redact_batch.side_effect = self.mask_test_batch
                report = DpoDatasetPipeline(root).prepare(output, batch_size=1)

            self.assertEqual(report['presidio']['lots_repris'], 1)
            self.assertEqual(redactor.redact_batch.call_count, 5)
            partitions, _ = DpoCorpus.load(output)
            self.assertEqual(len(partitions['train']), 2)
            self.assertEqual(partitions['train'][1]['prompt'][0]['content'], 'Another question train')
