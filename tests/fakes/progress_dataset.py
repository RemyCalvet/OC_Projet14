"""Lecteur JSONL minimal pour tester les compteurs sans corpus réel."""

import json


class ProgressDataset:
    def __init__(self, source_root, name):
        self.source_root = source_root
        self.input_directory = (source_root / name).resolve()

    def list_source_files(self):
        return sorted(self.input_directory.rglob("*.jsonl"))

    @staticmethod
    def iterate_records(path):
        with path.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream, 1):
                # Transformer le texte JSON en données utilisables par le programme.
                yield index, json.loads(line)
