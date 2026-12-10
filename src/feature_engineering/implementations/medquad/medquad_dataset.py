"""Lecture des partitions MedQuAD avec le lecteur commun."""

from ...base.datasets.base.file_dataset import FileDataset


class MedQuADDataset(FileDataset):
    """Conserver les fichiers et partitions documentaires d'origine."""

    DIRECTORY_NAME = "MedQuAD"
