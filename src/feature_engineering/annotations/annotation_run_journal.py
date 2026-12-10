"""Réponses atomiques, récupération contrôlée et provenance des générations."""

import json
import hashlib
from uuid import uuid4

from ...common.files.file_fingerprint import FileFingerprint
from ...common.files.process_file_lock import ProcessFileLock
from .annotation_record import AnnotationRecord
from ..base.datasets.dataset_writer import DatasetWriter


class AnnotationRunJournal:
    """Conserver les réponses et empêcher une reprise avec une autre politique."""

    def __init__(self, path):
        self.path = path
        self.provenance_path = path.with_name(path.name + ".provenance.json")
        self.records = []
        self.revision = None

    def load(self):
        """Lire les réponses sous verrou ; récupérer uniquement une dernière ligne tronquée après sauvegarde de l'original."""

        with ProcessFileLock(self.path.with_name("." + self.path.name + ".lock")):
            return self._load_locked()

    def _load_locked(self):
        """Valider les lignes et mémoriser l'empreinte exacte du fichier ; le verrou doit déjà être détenu."""

        if not self.path.exists():
            self.records, self.revision = [], None

            return []

        # Lire le fichier sous forme d’octets, sans transformer son contenu.
        raw = self.path.read_bytes()
        lines = raw.splitlines(keepends=True)
        records = []

        for index, line in enumerate(lines):
            if not line.strip():
                continue

            try:
                # Transformer le texte JSON en données utilisables par le programme.
                item = json.loads(line.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if index != len(lines) - 1 or line.endswith((b"\n", b"\r")):
                    raise ValueError(f"Réponses corrompues à la ligne {index + 1} ; récupération automatique refusée.") from None

                backup = self.path.with_name(self.path.name + ".incomplete_" + uuid4().hex + ".bak")

                with backup.open("xb") as stream:
                    stream.write(raw)

                # Enregistrer les exemples au format JSONL : un exemple par ligne.
                DatasetWriter.write_converted_examples_to_jsonl(records, self.path)

                # Le verrou est détenu : relire les octets exacts, y compris
                # les fins de ligne CRLF produites sous Windows.
                raw = self.path.read_bytes()
                print(f"Dernière ligne interrompue écartée ; original conservé dans {backup.name}.", flush=True)
                break

            records.append(AnnotationRecord.validate(item))

        self.records = records

        # Calculer une empreinte pour identifier ce contenu.
        self.revision = hashlib.sha256(raw).hexdigest()

        return list(records)

    def ensure_provenance(self, generation):
        """Refuser une autre politique de génération ; identifier séparément les réponses anciennes sans provenance."""

        if self.provenance_path.exists():
            # Transformer le texte JSON en données utilisables par le programme.
            previous = json.loads(self.provenance_path.read_text(encoding="utf-8"))

            if previous.get("generation") != generation:
                raise ValueError("La configuration de génération a changé (modèle, grille, prompt ou paramètres). Reprise refusée.")

            return

        metadata = {"schema_version": 1, "generation": generation, "legacy": None}

        if self.records:
            backup = self.path.with_name(self.path.name + ".legacy_" + uuid4().hex + ".jsonl")

            # Enregistrer les exemples au format JSONL : un exemple par ligne.
            DatasetWriter.write_converted_examples_to_jsonl(self.records, backup)

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            metadata["legacy"] = {"fichier": backup.name,
                                  "sha256": FileFingerprint.compute_sha256(backup),
                                  "nombre_prefixe": len(self.records), "provenance": "inconnue"}
            print("Anciennes réponses conservées et identifiées comme sans provenance ; seules les nouvelles générations sont attribuées à la configuration actuelle.", flush=True)

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([metadata], self.provenance_path)

    def save(self, record):
        """Vérifier la révision sous verrou puis publier la réponse par remplacement atomique."""

        record = AnnotationRecord.validate(record)

        # Empêcher deux processus de modifier ces fichiers en même temps.
        with ProcessFileLock(self.path.with_name("." + self.path.name + ".lock")):
            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            current = FileFingerprint.compute_sha256(self.path) if self.path.exists() else None

            if current != self.revision:
                raise ValueError("Les réponses ont été modifiées par une autre exécution ; recharger le journal avant d'écrire.")

            updated = self.records + [record]

            # Enregistrer les exemples au format JSONL : un exemple par ligne.
            DatasetWriter.write_converted_examples_to_jsonl(updated, self.path)
            self.records = updated

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            self.revision = FileFingerprint.compute_sha256(self.path)
