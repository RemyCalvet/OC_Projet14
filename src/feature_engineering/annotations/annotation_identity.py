"""Identité d'un enregistrement brut, avec rang parmi les IDs répétés d'un fichier."""

import hashlib
import json
from collections import Counter
from pathlib import PurePosixPath


class AnnotationIdentity:
    """La clé comprend dataset, chemin relatif, source_id et occurrence (base 1)."""

    ID_FIELDS = {"MediQAl": "id", "FrenchMedMCQA": "id", "MedQuAD": "question_id",
                 "UltraMedical-Preference": "prompt_id"}

    @staticmethod
    def normalize_path(value):
        """Normaliser un chemin relatif ; refuser les disques, chemins absolus et remontées de répertoire."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError("arborescence doit être un chemin relatif non vide.")

        value = value.replace("\\", "/")
        path = PurePosixPath(value)

        if path.is_absolute() or ":" in value or ".." in path.parts or not path.parts:
            raise ValueError("arborescence doit rester dans le dossier du dataset.")

        return path.as_posix()

    @classmethod
    def key(cls, item):
        """Valider et retourner la clé complète, occurrence comprise, pour distinguer les identifiants répétés."""

        dataset = item.get("dataset")

        if not isinstance(dataset, str) or dataset not in cls.ID_FIELDS:
            raise ValueError("Dataset inconnu.")

        identifier = item.get("source_id")

        if not isinstance(identifier, str) or not identifier.strip() or identifier != identifier.strip():
            raise ValueError("source_id doit être un texte non vide, sans espaces périphériques.")

        occurrence = item.get("occurrence")

        if type(occurrence) is not int or occurrence < 1:
            raise ValueError("occurrence doit être un entier supérieur ou égal à 1.")

        return dataset, cls.normalize_path(item.get("arborescence")), identifier, occurrence

    @classmethod
    def from_record(cls, dataset, relative_path, row, *, occurrence=1):
        """Construire une identité et son empreinte à partir du contenu brut, sans modifier la ligne source."""

        if dataset not in cls.ID_FIELDS or not isinstance(row, dict):
            raise ValueError("Source ou enregistrement invalide.")

        identifier = row.get(cls.ID_FIELDS[dataset])

        if type(identifier) is int:
            identifier = str(identifier)

        identity = {"dataset": dataset, "arborescence": cls.normalize_path(relative_path),
                    "source_id": identifier, "occurrence": occurrence,
                    "empreinte_contenu": cls.fingerprint(row)}
        cls.key(identity)

        return identity

    @classmethod
    def iterate_records(cls, name, dataset, path):
        """Une seule convention de comptage pour audit, lots et jointure."""

        counts = Counter()
        relative = path.resolve().relative_to(dataset.input_directory).as_posix()

        for number, row in dataset.iterate_records(path):
            try:
                identity = cls.from_record(name, relative, row)
                counts[identity["source_id"]] += 1
                identity["occurrence"] = counts[identity["source_id"]]
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}, enregistrement {number}: {error}") from error

            yield number, row, identity

    @staticmethod
    def fingerprint(row):
        """Empreinte du contenu brut complet ; l'ordre des clés JSON ne compte pas."""

        content = json.dumps(row, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)

        # Calculer une empreinte pour identifier ce contenu.
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
