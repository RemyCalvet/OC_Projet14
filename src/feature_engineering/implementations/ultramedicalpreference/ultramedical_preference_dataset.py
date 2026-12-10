"""Lecture des préférences UltraMedical sans réinterpréter leurs labels."""

from ...base.datasets.base.file_dataset import FileDataset


class UltraMedicalPreferenceDataset(FileDataset):
    """Lire en flux les tableaux JSON des partitions officielles."""

    DIRECTORY_NAME = "UltraMedical-Preference"
