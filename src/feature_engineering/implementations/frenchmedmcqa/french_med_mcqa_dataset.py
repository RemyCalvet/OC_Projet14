"""Accès aux partitions FrenchMedMCQA, sans transformation métier."""

from ...base.datasets.base.file_dataset import FileDataset


class FrenchMedMCQADataset(FileDataset):
    """Charger les fichiers FrenchMedMCQA et conserver leur partitionnement."""

    DIRECTORY_NAME = "FrenchMedMCQA"
