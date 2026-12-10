"""Chargement par lots des variantes mcqm, mcqu et oeq de MediQAl."""

from ...base.datasets.base.file_dataset import FileDataset


class MediQAlDataset(FileDataset):
    """Conserver les variantes et partitions officielles des sources."""

    DIRECTORY_NAME = "MediQAl"
