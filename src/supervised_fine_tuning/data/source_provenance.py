"""Contrôler les exemples préparés contre les fichiers sources audités."""

from ...feature_engineering.annotations.annotation_sources import AnnotationSources
from ...feature_engineering.annotations.source_identity_audit import SourceIdentityAudit
from ...feature_engineering.annotations.annotation_identity import AnnotationIdentity
import re


class SourceProvenance:
    """Les attestations de revue ne remplacent pas l'identité réelle de la source."""

    @staticmethod
    def validate(root, records, *, allow_repartition=False):
        """Retrouver les identités dans les sources auditées et retourner leurs lignes brutes ; refuser les contenus obsolètes."""

        # Retrouver les corpus sources utilisés pour préparer les annotations.
        datasets = AnnotationSources.create(root / "data/datasets")

        # Préparer le contrôle de l’identité et du contenu des fichiers sources.
        audit = SourceIdentityAudit(datasets)
        audit_path = root / "data/processed_annotations/audit_sources.json"
        audit.verify(audit_path)
        requested = {}

        for row in records:
            identity = row["identity"]
            source_split = re.search(r"(?:^|/)(train|validation|dev|test)(?:[-./]|$)", identity["arborescence"])
            expected_split = "validation" if source_split and source_split[1] == "dev" else source_split[1] if source_split else None
            repartitioned = allow_repartition and identity["dataset"] != "UltraMedical-Preference"

            if repartitioned and source_split and row.get("source_split") != expected_split:
                raise ValueError("Partition source d'origine absente ou incohérente.")

            if not repartitioned and "split" in row and source_split and row["split"] != expected_split:
                raise ValueError("La partition préparée doit conserver la partition source.")

            key = AnnotationIdentity.key(identity)

            if key in requested and requested[key] != identity:
                raise ValueError("Empreintes contradictoires d'une même source.")

            requested[key] = identity

        found = {}

        for name, dataset, path, _ in audit.files():
            for _, raw, identity in AnnotationIdentity.iterate_records(name, dataset, path):
                key = AnnotationIdentity.key(identity)

                if key in requested:
                    if identity != requested[key]:
                        raise ValueError("Identité préparée obsolète ou inventée.")

                    found[key] = raw

        if set(found) != set(requested):
            raise ValueError("Identifiant préparé absent des corpus sources.")

        audit.verify(audit_path)

        return found
