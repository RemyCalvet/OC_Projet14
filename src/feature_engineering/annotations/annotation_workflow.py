"""Préparer des lots reprenables et importer les présaisies sans appeler de modèle."""

import json
import secrets
from pathlib import Path

from ...common.files.file_fingerprint import FileFingerprint
from ..base.datasets.dataset_writer import DatasetWriter
from .annotation_identity import AnnotationIdentity
from .annotation_instructions import FRENCH_ANNOTATION_INSTRUCTION
from .annotation_record import AnnotationRecord
from .source_identity_audit import SourceIdentityAudit
from .annotation_sampler import AnnotationSampler


class AnnotationWorkflow:
    """Le choix du moteur IA est externe ; aucun accès réseau ni analyse automatique à la construction."""

    def __init__(self, datasets, repository, audit_path, grid_path):
        # Préparer le contrôle de l’identité et du contenu des fichiers sources.
        self.audit = SourceIdentityAudit(datasets)
        self.repository = repository
        self.audit_path, self.grid_path = Path(audit_path), Path(grid_path)

        # Vérifier que la sortie ne risque pas d’écraser un fichier source.
        self.audit.require_external(repository.path)

    def prepare_batch(self, output: str | Path, *, limit: int = 50, seed: int | None = None) -> dict:
        """Écrire un nouveau lot de lignes absentes et retourner son contenu.

        Vérifier l'audit et la grille avant et après lecture. Une destination
        existante lève FileExistsError ; une limite invalide lève ValueError.
        Cette étape ne crée aucune annotation et n'appelle aucun modèle.
        """

        if type(limit) is not int or limit <= 0:
            raise ValueError("limit doit être un entier positif.")

        if seed is not None and type(seed) is not int:
            raise ValueError("seed doit être un entier ou None.")

        seed = secrets.randbits(64) if seed is None else seed
        output = Path(output)

        # Vérifier que la sortie ne risque pas d’écraser un fichier source.
        self.audit.require_external(output)

        if output.exists():
            raise FileExistsError(
                "Choisir un nouveau fichier pour conserver le lot en cours."
            )

        self.repository.reload()
        self.audit.verify(self.audit_path)

        if not self.grid_path.is_file():
            raise FileNotFoundError(self.grid_path)

        selection = AnnotationSampler(self.audit, self.repository).sample(limit, seed)
        report = self.audit.verify(self.audit_path)

        # Calculer une empreinte pour pouvoir détecter une modification du fichier.
        packet = {
            "schema_version": 2,
            "instruction": FRENCH_ANNOTATION_INSTRUCTION,
            "empreinte_audit": FileFingerprint.compute_sha256(self.audit_path),
            "empreinte_sources_auditees": self.audit.content_fingerprint(report),
            "grille": {
                "chemin": str(self.grid_path.resolve()),
                "sha256": FileFingerprint.compute_sha256(self.grid_path),
            },
            **selection,
        }

        # Enregistrer les exemples au format JSONL : un exemple par ligne.
        DatasetWriter.write_converted_examples_to_jsonl([packet], output)

        return packet

    def import_ai(
            self, batch_path: str | Path, responses_path: str | Path
    ) -> dict[str, int]:
        """Valider le lot et importer ses réponses dans le référentiel atomiquement.

        Retourner les nombres ajoutees et ignorees. Un schéma, une clé ou une
        empreinte incohérente lève ValueError avant la persistance des réponses.
        Les entrées existantes sont conservées, y compris celles au niveau null.
        """

        self.repository.reload()
        report = self.audit.verify(self.audit_path)

        # Transformer le texte JSON en données utilisables par le programme.
        packet = json.loads(Path(batch_path).read_text(encoding="utf-8"))

        if (
                packet.get("schema_version") != 2
                or packet.get("grille", {}).get("sha256")
                != FileFingerprint.compute_sha256(self.grid_path)
        ):
            raise ValueError(
                "Version de lot invalide ou grille modifiée depuis sa préparation."
            )

        expected = self._expected_identities(packet)
        stable_fingerprint = packet.get("empreinte_sources_auditees")

        if stable_fingerprint is not None:
            if stable_fingerprint != self.audit.content_fingerprint(report):
                raise ValueError("Les sources auditées ont changé depuis la préparation du lot.")
        elif packet.get("empreinte_audit") != FileFingerprint.compute_sha256(self.audit_path):
            # Les anciens lots n'ont conservé que le hash du rapport daté.
            # Vérifier leurs lignes dans les sources actuelles, sans modifier le
            # lot ni attribuer rétroactivement un instantané global inexistant.
            self.verify_legacy_identities(expected)

        return self.repository.add_ai(self._validated_responses(responses_path, expected))

    @staticmethod
    def _expected_identities(packet):
        """Recalculer les empreintes du lot et refuser les clés incohérentes ou répétées."""

        expected = {}

        for job in packet["enregistrements"]:
            identity = job["identite"]

            if identity["dataset"] == "UltraMedical-Preference":
                raise ValueError("UltraMedical-Preference est réservé au DPO, sans annotation de triage.")

            # Rattacher l’enregistrement à son identité dans le corpus source.
            reconstructed = AnnotationIdentity.from_record(
                identity["dataset"],
                identity["arborescence"],
                job["enregistrement"],
                occurrence=identity.get("occurrence"),
            )
            key = AnnotationIdentity.key(identity)

            if identity != reconstructed or key in expected:
                raise ValueError("Identité de lot incohérente ou dupliquée.")

            expected[key] = identity

        return expected

    @staticmethod
    def _validated_responses(responses_path, expected):
        """Valider tout le fichier de réponses avant de publier une seule annotation."""

        responses = []

        with Path(responses_path).open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue

                try:
                    # Vérifier que l’annotation contient les champs et les valeurs attendus.
                    item = AnnotationRecord.validate(json.loads(line))
                    key = AnnotationIdentity.key(item)

                    if (
                            key not in expected
                            or item["empreinte_contenu"]
                            != expected[key]["empreinte_contenu"]
                    ):
                        raise ValueError(
                            "Réponse étrangère au lot ou empreinte différente."
                        )

                    responses.append(item)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"Réponse IA, ligne {number}: {error}") from error

        return responses

    def verify_legacy_identities(self, expected):
        """Retrouver chaque clé et empreinte du lot historique dans les sources."""

        remaining = dict(expected)
        paths = {(item["dataset"], item["arborescence"]) for item in expected.values()}

        for name, dataset, path, relative in self.audit.files():
            if (name, relative) not in paths:
                continue

            for _, _, identity in AnnotationIdentity.iterate_records(name, dataset, path):
                key = AnnotationIdentity.key(identity)

                if key in remaining:
                    if remaining[key] != identity:
                        raise ValueError("Le contenu ou l'occurrence d'une ligne du lot historique a changé.")

                    del remaining[key]

        if remaining:
            raise ValueError("Des lignes du lot historique sont absentes des sources actuelles.")

        self.audit.verify(self.audit_path)
