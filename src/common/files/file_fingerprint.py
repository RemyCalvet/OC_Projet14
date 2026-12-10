"""Empreintes de fichiers pour vérifier la reproductibilité des expériences."""

import hashlib
from pathlib import Path


class FileFingerprint:
    """Calculer les empreintes sans charger un gros fichier entièrement en mémoire."""

    @staticmethod
    def compute_sha256(path: str | Path) -> str:
        """Lire par blocs et retourner le SHA-256 du contenu exact du fichier."""

        # Calculer une empreinte pour identifier ce contenu.
        digest = hashlib.sha256()

        with Path(path).open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)

        return digest.hexdigest()
