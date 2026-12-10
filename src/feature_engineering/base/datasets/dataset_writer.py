"""Écriture JSONL atomique des données préparées par les pipelines."""

import json
import time
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile


class DatasetWriter:
    """Enregistrer tous les datasets selon les mêmes règles de sortie."""

    @staticmethod
    def replace_with_retry(temporary: Path, destination: Path) -> None:
        """Réessayer les verrous Windows transitoires sans réécrire le contenu."""

        delays = (0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 1.0, 1.0, 1.0)

        for attempt in range(len(delays) + 1):
            try:
                temporary.replace(destination)

                return
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == len(delays):
                    raise

                if attempt == 0:
                    print(f"Verrou Windows temporaire sur {destination.name} ; nouvelle tentative de sauvegarde...", flush=True)

                # Attendre avant la prochaine tentative.
                time.sleep(delays[attempt])

    @staticmethod
    def write_converted_examples_to_jsonl(
        examples: Iterable[dict | None], output_path: str | Path
    ) -> int:
        """Remplacer la sortie seulement après une écriture UTF-8 réussie."""

        destination = Path(output_path)

        # Créer le dossier de sortie s’il n’existe pas encore.
        destination.parent.mkdir(parents=True, exist_ok=True)

        # Préparer un fichier temporaire avant de publier le résultat.
        output = NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        )
        temporary = Path(output.name)
        count = 0

        try:
            with output:
                for example in examples:
                    if example is None:
                        continue

                    # Convertir les données en texte JSON pour les conserver ou les transmettre.
                    output.write(json.dumps(example, ensure_ascii=False) + "\n")
                    count += 1

            # Remplacer le fichier en réessayant si Windows le bloque temporairement.
            DatasetWriter.replace_with_retry(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)

            raise

        return count
