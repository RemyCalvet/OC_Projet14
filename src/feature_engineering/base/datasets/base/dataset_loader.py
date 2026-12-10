"""Interface de chargement des datasets et parcours commun par lots pandas."""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[5]
SOURCE_ROOT = PROJECT_ROOT / "data/datasets"


class Dataset(ABC):
    """Décrire les sources et fournir des enregistrements Python normalisés."""

    def __init__(
        self,
        input_directory: str | Path,
        *,
        source_root: str | Path = SOURCE_ROOT,
        batch_size: int = 1024,
    ):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size doit être un entier strictement positif.")

        self.input_directory = Path(input_directory).resolve()
        self.source_root = Path(source_root).resolve()
        self.batch_size = batch_size

    def list_source_files(self) -> list[Path]:
        """Lister les formats admis et refuser tout chemin situé hors de la racine source."""

        self.input_directory.relative_to(self.source_root)

        if not self.input_directory.is_dir():
            raise NotADirectoryError(self.input_directory)

        files = sorted(
            path
            for path in self.input_directory.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".parquet", ".jsonl", ".json"}
            and not any(
                part.startswith((".", "_"))
                for part in path.relative_to(self.input_directory).parts
            )
        )

        for path in files:
            path.resolve().relative_to(self.source_root)

        if not files:
            raise ValueError(f"Aucun fichier de données dans {self.input_directory}.")

        return files

    @abstractmethod
    def load_dataframes(self, source_path: Path) -> Iterator[pd.DataFrame]:
        """Charger les lots du format propre au dataset."""

        raise NotImplementedError

    def iterate_records(
        self, source_path: Path
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        """Parcourir les lots sans charger tout le dataset en mémoire."""

        number = 0

        for dataframe in self.load_dataframes(source_path):
            for record in dataframe.to_dict(orient="records"):
                number += 1
                yield number, self._normalize_pandas_value(record)

    @staticmethod
    def _normalize_pandas_value(value: Any) -> Any:
        """Restaurer listes et None après conversion Arrow/pandas (labels inclus)."""

        if isinstance(value, dict):
            return {
                key: Dataset._normalize_pandas_value(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [Dataset._normalize_pandas_value(item) for item in value]

        if hasattr(value, "tolist"):
            return Dataset._normalize_pandas_value(value.tolist())

        if (
            value is pd.NA
            or value is pd.NaT
            or isinstance(value, float)
            and math.isnan(value)
        ):
            return None

        return value

    def read_dataframes_in_batches(self, path: Path) -> Iterator[pd.DataFrame]:
        """Lecteurs communs, disponibles pour les implémentations concrètes."""

        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(path).iter_batches(batch_size=self.batch_size):
                yield batch.to_pandas()
        elif path.suffix.lower() == ".jsonl":
            with pd.read_json(
                path,
                lines=True,
                chunksize=self.batch_size,
                encoding="utf-8-sig",
                dtype=False,
            ) as reader:
                yield from reader
        elif path.suffix.lower() == ".json":
            import ijson

            with path.open("rb") as source:
                first = source.read(1)

                while first and first.isspace():
                    first = source.read(1)

                source.seek(0)
                records = ijson.items(
                    source,
                    "item" if first == b"[" else "",
                    multiple_values=True,
                    use_float=True,
                )

                while batch := list(islice(records, self.batch_size)):
                    if not all(isinstance(record, dict) for record in batch):
                        raise ValueError(
                            f"Chaque enregistrement de {path} doit être un objet JSON."
                        )

                    yield pd.DataFrame.from_records(batch)
        else:
            raise ValueError(f"Format source non pris en charge : {path.suffix}")
