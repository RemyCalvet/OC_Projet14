"""Lecture et écriture JSON communes, sans dépendance aux corpus ou aux modèles."""

import json
from pathlib import Path


class JsonFile:
    """Partager les formats des documents et les diagnostics des lignes JSONL."""

    @staticmethod
    def read(path):
        """Charger un document UTF-8 ; laisser les erreurs remonter à l'appelant."""

        return json.loads(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def write(path, content, *, default=None):
        """Écrire le format lisible des bilans dans un dossier déjà préparé."""

        serialized = json.dumps(content, ensure_ascii=False, indent=2, default=default)
        Path(path).write_text(serialized, encoding="utf-8")

    @staticmethod
    def read_lines(path, *, skip_empty=False):
        """Lire des objets en flux et situer les erreurs sans afficher leur contenu."""

        with Path(path).open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if skip_empty and not line.strip():
                    continue

                try:
                    item = json.loads(line)

                    if not isinstance(item, dict):
                        raise ValueError("Objet JSON attendu.")

                except ValueError as error:
                    raise ValueError(f"{path}, ligne {number} : {error}") from error

                yield item
