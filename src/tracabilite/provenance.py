"""Empreinte déterministe du code livré, calculée une fois par instance d'API."""

import hashlib
from pathlib import Path


def source_fingerprint(root: Path) -> str:
    """Identifier les chemins et contenus des fichiers Python de src."""

    # Calculer une empreinte pour identifier ce contenu.
    hasher = hashlib.sha256()

    for path in sorted((root / "src").rglob("*.py")):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        hasher.update(relative + b"\0")

        # Calculer une empreinte du contenu pour en garder une trace vérifiable.
        hasher.update(hashlib.sha256(path.read_bytes()).digest())

    return hasher.hexdigest()
