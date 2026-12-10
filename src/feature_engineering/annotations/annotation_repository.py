"""Dictionnaire indexé en mémoire, persisté dans un fichier JSONL séparé."""

import json
import hashlib
from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from ...common.files.file_fingerprint import FileFingerprint
from ...common.files.process_file_lock import ProcessFileLock
from ..base.datasets.dataset_writer import DatasetWriter
from .annotation_identity import AnnotationIdentity
from .annotation_record import AnnotationRecord


class AnnotationRepository:
    """Les propositions IA ne remplacent jamais une entrée existante."""

    def __init__(self, path: str | Path) -> None:
        """Charger le JSONL ; refuser les clés dupliquées ou les annotations invalides."""

        self.path = Path(path).resolve()
        self.reload()

    def _revision(self) -> str | None:
        # Calculer une empreinte pour pouvoir détecter une modification du fichier.
        return FileFingerprint.compute_sha256(self.path) if self.path.exists() else None

    def reload(self) -> None:
        """Relire le fichier sans le modifier et mémoriser sa révision SHA-256."""

        records = {}
        revision = None

        if self.path.exists():
            # Calculer une empreinte pour identifier ce contenu.
            fingerprint = hashlib.sha256()

            with self.path.open("rb") as stream:
                for number, line in enumerate(stream, 1):
                    fingerprint.update(line)

                    if not line.strip():
                        continue

                    try:
                        # Vérifier que l’annotation contient les champs et les valeurs attendus.
                        item = AnnotationRecord.validate(json.loads(line.decode("utf-8-sig")))
                        key = AnnotationIdentity.key(item)

                        if key in records:
                            raise ValueError(f"Clé dupliquée : {key}")

                        records[key] = item
                    except (ValueError, TypeError, UnicodeError) as error:
                        raise ValueError(
                            f"{self.path}, ligne {number} : {error}"
                        ) from error

            revision = fingerprint.hexdigest()

        self.records, self.revision = records, revision

    def lookup(self, identity: Mapping[str, Any]) -> dict[str, Any] | None:
        """Retourner une copie de l'entrée, ou None si la clé est absente."""

        item = self.records.get(AnnotationIdentity.key(identity))

        return deepcopy(item) if item is not None else None

    def state(self, identity: Mapping[str, Any]) -> str:
        """Distinguer absence, contenu obsolète et statut ia/ok sans écrire le fichier."""

        item = self.lookup(identity)

        if item is None:
            return "absente"

        return (
            "obsolete"
            if item["empreinte_contenu"] != identity["empreinte_contenu"]
            else item["statut"]
        )

    def _commit(self, records):
        # Empêcher deux processus de modifier ces fichiers en même temps.
        with ProcessFileLock(self.path.with_name("." + self.path.name + ".lock")):
            if self._revision() != self.revision:
                raise ValueError(
                    "Le référentiel a été modifié ailleurs ; le recharger avant d'écrire."
                )

            # Enregistrer les exemples au format JSONL : un exemple par ligne.
            DatasetWriter.write_converted_examples_to_jsonl(records.values(), self.path)
            self.records, self.revision = records, self._revision()

    def add_ai(self, annotations: Iterable[dict[str, Any]]) -> dict[str, int]:
        """Importer atomiquement ; retourner les nombres ajoutees et ignorees.

        Préserver les entrées ia/ok. Les doublons du lot, empreintes différentes
        ou statuts non IA lèvent ValueError avant toute écriture.
        """

        records, seen, added, skipped = dict(self.records), set(), 0, 0

        for raw in annotations:
            # Vérifier que l’annotation contient les champs et les valeurs attendus.
            item = AnnotationRecord.validate(raw)

            if item["dataset"] == "UltraMedical-Preference":
                raise ValueError("UltraMedical-Preference est réservé au DPO, sans annotation de triage.")

            key = AnnotationIdentity.key(item)

            if key in seen or item["statut"] != "ia":
                raise ValueError("Réponse IA dupliquée ou statut différent de ia.")

            seen.add(key)

            if key in records:
                if records[key]["empreinte_contenu"] != item["empreinte_contenu"]:
                    raise ValueError(
                        f"Annotation obsolète : {key}. Aucun remplacement automatique."
                    )

                skipped += 1
            else:
                records[key] = item
                added += 1

        if added:
            self._commit(records)

        return {"ajoutees": added, "ignorees": skipped}

    def save_review(self, annotation: dict[str, Any]) -> None:
        """Écrire une correction humaine ok, uniquement pour une entrée à jour.

        Lever ValueError si l'entrée manque, est obsolète ou si une modification
        concurrente du fichier est détectée. L'écriture utilise un remplacement atomique.
        """

        # Vérifier que l’annotation contient les champs et les valeurs attendus.
        item = AnnotationRecord.validate(annotation)
        key = AnnotationIdentity.key(item)
        previous = self.records.get(key)

        if item["statut"] != "ok" or previous is None:
            raise ValueError(
                "Une revue humaine concerne une entrée existante et porte le statut ok."
            )

        if previous["empreinte_contenu"] != item["empreinte_contenu"]:
            raise ValueError(
                "Contenu obsolète : ne pas valider silencieusement une autre version."
            )

        self._commit(self.records | {key: item})
