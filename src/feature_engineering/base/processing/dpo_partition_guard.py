"""Séparer les contextes DPO avant et après désidentification."""

import hashlib
import json

from ....common.files.json_file import JsonFile
from ....common.partitioning.connected_components import ConnectedComponents
from ....common.partitioning.partition_priority import PartitionPriority
from ....common.text.text_normalizer import TextNormalizer
from ..datasets.dataset_writer import DatasetWriter


class DpoPartitionGuard:
    """Protéger test puis validation, sans déplacer ni modifier les réponses."""

    PRIORITIES = PartitionPriority.ORDER
    SOURCE_KEY = "_source_prompt_sha256"

    @staticmethod
    def prompt_key(row):
        """Comparer les échanges hors consigne système, sans casse ni espaces superflus."""

        messages = [(m["role"], TextNormalizer.normalize(m["content"]))
                    for m in row["prompt"] if m["role"] != "system"]

        if not any(role == "user" and text for role, text in messages):
            raise ValueError("Contexte utilisateur DPO vide.")

        return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()

    @staticmethod
    def rows(path):
        """Relire les exports temporaires avec le diagnostic JSONL commun."""

        yield from JsonFile.read_lines(path, skip_empty=True)

    @classmethod
    def filter_exports(cls, directory):
        """Relier transitivement les clés sources et masquées, puis filtrer les fichiers temporaires."""

        components = ConnectedComponents()

        # Le premier passage ne conserve que les clés et leurs liens en mémoire.
        for split, priority in cls.PRIORITIES.items():
            for row in cls.rows(directory / f"dpo_{split}.jsonl"):
                keys = (row[cls.SOURCE_KEY], cls.prompt_key(row))
                components.connect(keys, priority=priority)

        # Le second passage écrit les lignes retenues sans charger tous les textes.
        counts, exclusions = {}, {}

        for split, priority in cls.PRIORITIES.items():
            path = directory / f"dpo_{split}.jsonl"
            statistics = {"read": 0}
            counts[split] = DatasetWriter.write_converted_examples_to_jsonl(
                cls.retained(path, components, priority, statistics), path)
            exclusions[split] = statistics["read"] - counts[split]

            if not counts[split]:
                raise ValueError(f"Partition DPO vide après séparation des contextes : {split}")

        return counts, exclusions

    @classmethod
    def retained(cls, path, components, priority, statistics):
        """Retirer la clé temporaire et compter les lignes examinées avant export."""

        for row in cls.rows(path):
            statistics["read"] += 1
            key = row.pop(cls.SOURCE_KEY)

            if components.priority(key) == priority:
                yield row

    @classmethod
    def validate(cls, partitions):
        """Refuser une entrée normalisée partagée lors de la lecture pour entraînement."""

        owners = {}

        for split, rows in partitions.items():
            for row in rows:
                key = cls.prompt_key(row)

                if owners.setdefault(key, split) != split:
                    raise ValueError("Partitions DPO non disjointes : régénérer les exports.")
