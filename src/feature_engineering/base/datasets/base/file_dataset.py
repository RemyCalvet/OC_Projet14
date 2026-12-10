"""Implémentation commune des corpus stockés dans les formats de fichiers admis."""

from pathlib import Path

from .dataset_loader import SOURCE_ROOT, Dataset


class FileDataset(Dataset):
    """Partager la résolution du dossier et les lecteurs JSON, JSONL et Parquet."""

    DIRECTORY_NAME = ""

    def __init__(self, input_directory=None, *, source_root=SOURCE_ROOT, batch_size=1024):
        # Chaque corpus fournit uniquement le nom de son dossier par défaut.
        directory = Path(source_root) / self.DIRECTORY_NAME if input_directory is None else input_directory
        super().__init__(directory, source_root=source_root, batch_size=batch_size)

    def load_dataframes(self, source_path):
        """Laisser au lecteur commun le choix du format et la taille des lots."""

        yield from self.read_dataframes_in_batches(source_path)
