"""Contrôle explicite des identifiants avant toute préparation de lots IA."""

import json
from datetime import datetime, timezone
from pathlib import Path

from ...common.files.file_fingerprint import FileFingerprint
from ..base.datasets.dataset_writer import DatasetWriter
from .annotation_identity import AnnotationIdentity


class SourceIdentityAudit:
    """Certifier les fichiers exacts contrôlés, pas seulement leurs noms."""

    def __init__(self, datasets):
        self.datasets = datasets

    @staticmethod
    def content_fingerprint(report):
        """Identifier les sources auditées indépendamment de la date et de l'ordre."""

        content = {key: value for key, value in report.items() if key != "date_utc"}

        # Convertir les données en texte JSON pour les conserver ou les transmettre.
        content["fichiers"] = sorted(json.dumps(item, sort_keys=True) for item in report["fichiers"])

        return AnnotationIdentity.fingerprint(content)

    def files(self):
        """Parcourir les fichiers reconnus et fournir leur corpus, lecteur et chemin relatif."""

        for name, dataset in self.datasets.items():
            if name not in AnnotationIdentity.ID_FIELDS:
                raise ValueError(f"Source inconnue : {name}")

            for path in dataset.list_source_files():
                relative = path.resolve().relative_to(dataset.input_directory).as_posix()
                yield name, dataset, path, relative

    def require_external(self, path):
        """Refuser une destination située dans un corpus pour éviter d'écraser une source."""

        destination = Path(path).resolve()

        for dataset in self.datasets.values():
            root = dataset.source_root.resolve()

            if destination == root or destination.is_relative_to(root):
                raise ValueError("Les sorties d'annotation doivent être extérieures aux corpus sources.")

    def run(self, output):
        """Contrôler les IDs et les clés complètes ; distinguer les répétitions par occurrence."""

        # Vérifier que la sortie ne risque pas d’écraser un fichier source.
        self.require_external(output)
        files, total = [], 0

        for name, dataset, path, relative in self.files():
            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            before = FileFingerprint.compute_sha256(path)
            seen, count, repeated = set(), 0, 0

            for number, row, identity in AnnotationIdentity.iterate_records(name, dataset, path):
                try:
                    key = AnnotationIdentity.key(identity)

                    if key in seen:
                        raise ValueError(f"Clé dupliquée : {key}")

                    seen.add(key)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{path}, enregistrement {number}: {error}") from error

                count += 1
                repeated += identity["occurrence"] > 1

            if FileFingerprint.compute_sha256(path) != before:
                raise ValueError(f"Source modifiée pendant l'audit : {path}")

            files.append({"dataset": name, "arborescence": relative, "sha256": before,
                          "enregistrements": count, "occurrences_supplementaires": repeated,
                          "champ_id": AnnotationIdentity.ID_FIELDS[name]})
            total += count

        if not files:
            raise ValueError("Aucune source à contrôler.")

        report = {"schema_version": 2, "strategie_occurrence": "rang_par_id_et_fichier_base_1",
                  "date_utc": datetime.now(timezone.utc).isoformat(),
                  "identifiants_valides": True, "total": total, "fichiers": files}

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([report], output)

        return report

    def verify(self, report_path):
        """Un audit absent ou portant sur d'autres contenus interdit de préparer/importer un lot."""

        path = Path(report_path)

        if not path.is_file():
            raise ValueError("Audit des identifiants absent : exécuter la commande audit avant l'annotation.")

        # Transformer le texte JSON en données utilisables par le programme.
        report = json.loads(path.read_text(encoding="utf-8"))

        if (report.get("schema_version") != 2 or report.get("identifiants_valides") is not True
                or report.get("strategie_occurrence") != "rang_par_id_et_fichier_base_1"):
            raise ValueError("Audit des identifiants invalide.")

        # Calculer une empreinte pour pouvoir détecter une modification du fichier.
        actual = {(name, relative): FileFingerprint.compute_sha256(source)
                  for name, _, source, relative in self.files()}
        files = report.get("fichiers", [])
        expected = {(f["dataset"], f["arborescence"]): f["sha256"] for f in files}

        if not actual or actual != expected or len(files) != len(expected):
            raise ValueError("Les fichiers sources ont changé : refaire l'audit des identifiants.")

        return report
