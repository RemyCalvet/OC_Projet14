"""Export de partitions UltraMedical-Preference aux contextes disjoints."""

from pathlib import Path
import hashlib
import json
from itertools import islice, zip_longest
from tempfile import TemporaryDirectory

from ....common.files.file_fingerprint import FileFingerprint
from ....common.files.process_file_lock import ProcessFileLock
from ...implementations.ultramedicalpreference.ultramedical_preference_dataset import UltraMedicalPreferenceDataset
from ..datasets.dataset_writer import DatasetWriter
from ...privacy.dpo_privacy_preparation import DpoPrivacyPreparation
from ...privacy.dpo_privacy_cache import DpoPrivacyCache
from .dpo_partition_guard import DpoPartitionGuard


class DpoDatasetPipeline:
    """Conserver les conversations et protéger les partitions d’évaluation."""

    MODE = "ultramedical_presidio_disjoint_v2"
    SPLITS = {"train": "train", "dev": "validation", "test": "test"}

    def __init__(self, root):
        """Résoudre la racine du projet sans charger les sources."""

        self.root = Path(root).resolve()

    @staticmethod
    def prepare_pair(row):
        """Extraire le contexte commun et les réponses sans modifier les textes."""

        conversations = [row[field] for field in ("chosen", "rejected")]

        for conversation in conversations:
            if not isinstance(conversation, list) or len(conversation) < 2:
                raise ValueError("Conversation UltraMedical invalide.")

            if any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
                   or not isinstance(m.get("content"), str) for m in conversation):
                raise ValueError("Message UltraMedical invalide.")

            if conversation[-1]["role"] != "assistant":
                raise ValueError("Réponse assistant finale requise.")

        chosen, rejected = conversations

        if chosen[:-1] != rejected[:-1]:
            raise ValueError("Les préférences doivent partager le même contexte.")

        return {"prompt": chosen[:-1], "chosen": chosen[-1:], "rejected": rejected[-1:]}

    def _source_pairs(self, dataset, path):
        """Lire chaque préférence et signaler une anomalie sans exclure de paire."""

        for number, row in dataset.iterate_records(path):
            try:
                yield self.prepare_pair(row)
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}, enregistrement {number}: {exc}") from exc

    def _pairs(self, dataset, path, privacy, statistics, cache, checkpoints, batch_size):
        """Sauvegarder chaque lot terminé et reprendre sans nouvelle analyse NLP."""

        records = iter(self._source_pairs(dataset, path))
        index = 0

        while batch := list(islice(records, batch_size)):
            # Calculer une empreinte pour identifier ce contenu.
            input_hash = hashlib.sha256(json.dumps(batch, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            checkpoint = checkpoints / f'{index:08d}.json'

            if checkpoint.exists():
                # Transformer le texte JSON en données utilisables par le programme.
                saved = json.loads(checkpoint.read_text(encoding='utf-8'))

                if saved['input_sha256'] != input_hash or len(saved['rows']) != len(batch):
                    raise ValueError(f'Lot de reprise DPO incompatible : {checkpoint}')

                anonymized = saved['rows']
                modified = saved['modified']
                statistics['lots_repris'] += 1
            else:
                # Masquer les données personnelles dans tout le lot de textes.
                anonymized = privacy.redact_batch(batch, batch_size=batch_size, cache=cache)
                modified = sum(any(before[k] != after[k] for k in privacy.FIELDS)
                               for before, after in zip(batch, anonymized))
                saved = {'input_sha256': input_hash, 'rows': anonymized, 'modified': modified}

            for row in anonymized:
                # Vérifier la preuve de désidentification associée au contenu.
                privacy.verify_proof(row, privacy.config_hash)

            if not checkpoint.exists():
                # Enregistrer les exemples au format JSONL : un exemple par ligne.
                DatasetWriter.write_converted_examples_to_jsonl([saved], checkpoint)

            statistics['paires_traitees'] += len(batch)
            statistics['paires_modifiees'] += modified
            print(f"Presidio DPO : {statistics['paires_traitees']} paires ; "
                  f"{statistics['lots_repris']} lots repris ; {cache.hits} textes en cache", flush=True)
            for before, row in zip(batch, anonymized):
                yield {**row, DpoPartitionGuard.SOURCE_KEY: DpoPartitionGuard.prompt_key(before)}
            index += 1

    def _policy(self, privacy):
        """Invalider les caches si la configuration ou le code d'anonymisation change."""

        fingerprints = [privacy.config_hash]

        for name in ('presidio_redactor.py', 'dpo_privacy_preparation.py', 'dpo_privacy_cache.py'):
            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            fingerprints.append(FileFingerprint.compute_sha256(
                Path(__file__).resolve().parents[2] / 'privacy' / name))

        # Calculer une empreinte pour identifier ce contenu.
        return hashlib.sha256('\0'.join(fingerprints).encode()).hexdigest()

    def prepare(self, output, *, source_directory=None, batch_size=128):
        """Exporter des partitions disjointes et publier leurs empreintes après succès."""

        source = Path(source_directory or self.root / "data/datasets/UltraMedical-Preference").resolve()

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size doit être un entier positif.')

        output = Path(output).resolve()

        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("La sortie doit être distincte des sources.")

        dataset = UltraMedicalPreferenceDataset(source, source_root=source.parent)
        privacy = DpoPrivacyPreparation.from_root(self.root)
        statistics = {"moteur": "presidio", "langue": "en", "configuration_sha256": privacy.config_hash,
                      "paires_traitees": 0, "paires_modifiees": 0, 'lots_repris': 0}
        policy = self._policy(privacy)
        statistics['politique_cache_sha256'] = policy
        report = {"mode": self.MODE, "dataset": "TsinghuaC3I/UltraMedical-Preference",
                  "partitions": {}, "sources": {}, "fichiers": {}, "exclusions": {},
                  "traduction_effectuee": False, "presidio": statistics}

        # Empêcher deux processus de modifier ces fichiers en même temps.
        with ProcessFileLock(output / ".dpo.lock"):
            cache_directory = output / '.presidio_cache' / policy

            # Créer le dossier de sortie s’il n’existe pas encore.
            cache_directory.mkdir(parents=True, exist_ok=True)

            # Utiliser un dossier temporaire qui sera supprimé après le traitement.
            with TemporaryDirectory(prefix='.publication-', dir=output) as temporary:
                staged = Path(temporary)

                with DpoPrivacyCache(cache_directory / 'texts.sqlite3', policy) as cache:
                    self._export(dataset, source, staged, privacy, statistics, report, cache, cache_directory,
                                 batch_size)
                    statistics['textes_cache'] = cache.hits
                    statistics['textes_calcules'] = cache.misses

                self._separate(staged, report)

                # Enregistrer les exemples au format JSONL : un exemple par ligne.
                DatasetWriter.write_converted_examples_to_jsonl([report], staged / "preparation_dpo.json")
                self._publish(staged, output)

        return report

    @staticmethod
    def _separate(staged, report):
        counts, exclusions = DpoPartitionGuard.filter_exports(staged)
        report["partitions"] = counts
        report["exclusions"] = exclusions
        report["partitionnement"] = {"methode": "contextes_normalises_avant_apres_presidio",
                                     "priorite": ["test", "validation", "train"]}
        for split in counts:
            report["fichiers"][f"dpo_{split}"]["sha256"] = FileFingerprint.compute_sha256(
                staged / f"dpo_{split}.jsonl")
        report["paires_exportees"] = sum(counts.values())

    def separate_existing(self, output):
        """Séparer un export Presidio v1 vérifié sans retraiter ses textes ni ses sources."""
        output = Path(output).resolve()
        with ProcessFileLock(output / '.dpo.lock'):
            manifest = output / 'preparation_dpo.json'
            report = json.loads(manifest.read_text(encoding='utf-8'))
            if report.get('mode') == self.MODE:
                from ....supervised_fine_tuning.data.dpo_corpus import DpoCorpus
                return DpoCorpus._load(output)[1]
            if report.get('mode') != 'ultramedical_presidio_v1' or report.get('exclusions'):
                raise ValueError('Export Presidio v1 complet requis ; relancer prepare sinon.')
            configuration = json.loads((self.root / DpoPrivacyPreparation.CONFIG).read_text(encoding='utf-8'))
            config_hash = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
            privacy = report['presidio']
            if (privacy.get('moteur') != 'presidio' or privacy.get('configuration_sha256') != config_hash
                    or privacy.get('paires_traitees') != report['paires_exportees']
                    or sum(report['partitions'].values()) != report['paires_exportees']):
                raise ValueError('Export Presidio incompatible avec la configuration courante.')
            report['export_parent_sha256'] = FileFingerprint.compute_sha256(manifest)
            with TemporaryDirectory(prefix='.publication-', dir=output) as temporary:
                staged = Path(temporary)
                for original, split in self.SPLITS.items():
                    source = Path(report['sources'][original]['path'])
                    target = output / f'dpo_{split}.jsonl'
                    if output == source.parent or source.is_relative_to(output):
                        raise ValueError('Sources et sorties DPO doivent être distinctes.')
                    source_hash = report['sources'][original]['sha256']
                    if (FileFingerprint.compute_sha256(source) != source_hash
                            or FileFingerprint.compute_sha256(target) != report['fichiers'][f'dpo_{split}']['sha256']):
                        raise ValueError('Source ou export DPO modifié : relancer la préparation.')
                    dataset = UltraMedicalPreferenceDataset(source.parent.parent,
                                                            source_root=source.parent.parent.parent)
                    count = DatasetWriter.write_converted_examples_to_jsonl(
                        self._existing_pairs(dataset, source, target, config_hash), staged / target.name)
                    if count != report['partitions'][split] or FileFingerprint.compute_sha256(source) != source_hash:
                        raise ValueError('Source ou effectif DPO incohérent.')
                self._separate(staged, report)
                report['mode'] = self.MODE
                DatasetWriter.write_converted_examples_to_jsonl([report], staged / manifest.name)
                self._publish(staged, output)
        return report

    def _existing_pairs(self, dataset, source, target, config_hash):
        for before, row in zip_longest(self._source_pairs(dataset, source), DpoPartitionGuard.rows(target)):
            if before is None or row is None:
                raise ValueError('Effectif source/export DPO incohérent.')
            DpoPrivacyPreparation.verify_proof(row, config_hash)
            self.prepare_pair({field: row['prompt'] + row[field] for field in ('chosen', 'rejected')})
            yield {**row, DpoPartitionGuard.SOURCE_KEY: DpoPartitionGuard.prompt_key(before)}

    @staticmethod
    def _publish(staged, output):
        """Publier sous verrou et restaurer chaque ancien fichier si un déplacement échoue."""

        backup = staged / 'previous'

        # Créer le dossier de sortie s’il n’existe pas encore.
        backup.mkdir()
        published = []

        try:
            for name in ('dpo_train.jsonl', 'dpo_validation.jsonl', 'dpo_test.jsonl', 'preparation_dpo.json'):
                target = output / name

                if target.exists():
                    target.replace(backup / name)

                (staged / name).replace(target)
                published.append(target)
        except BaseException:
            for target in published:
                target.unlink()

            for previous in backup.iterdir():
                previous.replace(output / previous.name)

            raise

    def _export(self, dataset, source, output, privacy, statistics, report, cache, cache_directory, batch_size):
        """Assembler les lots anonymisés dans l'ordre source et vérifier les empreintes."""

        for original, split in self.SPLITS.items():
            path = source / "data" / f"{original}.json"

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            fingerprint = FileFingerprint.compute_sha256(path)
            checkpoints = cache_directory / f'{original}_{fingerprint}_{batch_size}'
            target = output / f"dpo_{split}.jsonl"

            # Enregistrer les exemples au format JSONL : un exemple par ligne.
            count = DatasetWriter.write_converted_examples_to_jsonl(
                self._pairs(dataset, path, privacy, statistics, cache, checkpoints, batch_size), target)

            if not count:
                raise ValueError(f"Partition UltraMedical vide : {original}")

            if fingerprint != FileFingerprint.compute_sha256(path):
                raise ValueError("Source modifiée pendant l'export.")

            report["partitions"][split] = count
            report["sources"][original] = {"path": str(path), "sha256": fingerprint}

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            report["fichiers"][f"dpo_{split}"] = {"sha256": FileFingerprint.compute_sha256(target)}
