"""Journal SQLite transactionnel, chaîné et consultable sans mutation des événements."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import InvalidToken
from .audit_unavailable_error import AuditUnavailableError
from .password_cipher import PasswordCipher


def digest(value: str) -> str:
    """Calculer une empreinte SHA-256 sur du texte UTF-8."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class AuditJournal:
    """Sérialiser les écritures et relier chaque événement au précédent."""

    def __init__(self, path: Path, content_key: str | None = None):
        self.path = Path(path)
        self.cipher = PasswordCipher(content_key) if content_key else None

    def _connect(self):
        # Créer le dossier de sortie s’il n’existe pas encore.
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

        # Ouvrir la base de données pour lire ou enregistrer les informations.
        connection = sqlite3.connect(self.path, timeout=30)
        self.path.chmod(0o600)
        connection.execute("PRAGMA synchronous=FULL")

        # Préparer les tables et les règles de la base de données.
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS events_request ON events(request_id, sequence);
            CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
                BEGIN SELECT RAISE(ABORT, 'append only'); END;
            CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
                BEGIN SELECT RAISE(ABORT, 'append only'); END;
        """)

        return connection

    def protect(self, text: str, *, retain: bool = False) -> dict:
        """Empreinter et chiffrer le contenu ; retain conserve le clair en l'absence de clé."""

        # Calculer une empreinte du contenu pour en garder une trace vérifiable.
        result = {"sha256": digest(text)}

        if self.cipher:
            # Chiffrer le texte pour en limiter la lecture aux personnes autorisées.
            result["encrypted"] = self.cipher.encrypt(text)
        elif retain:
            result['text'] = text

        return result

    def append(self, request_id: str, kind: str, **data) -> None:
        """Valider l'ajout d'un événement durable sous verrou transactionnel."""

        payload = json.dumps({
            "schema_version": 1,
            "request_id": request_id,
            "kind": kind,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **data,
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

        try:
            with closing(self._connect()) as connection, connection:
                # Verrouiller l’écriture avant de lire le dernier événement pour garder une chaîne cohérente.
                connection.execute("BEGIN IMMEDIATE")
                previous = connection.execute(
                    "SELECT event_hash FROM events ORDER BY sequence DESC LIMIT 1"
                ).fetchone()

                # Relier le nouvel événement à l’empreinte du précédent ; le premier part d’une valeur connue.
                previous_hash = previous[0] if previous else "0" * 64

                # Calculer une empreinte du contenu pour en garder une trace vérifiable.
                connection.execute(
                    "INSERT INTO events(request_id, kind, payload, previous_hash, event_hash) VALUES (?, ?, ?, ?, ?)",
                    (request_id, kind, payload, previous_hash, digest(previous_hash + payload)),
                )
        except (OSError, sqlite3.Error) as error:
            raise AuditUnavailableError("Journal d'audit indisponible.") from error

    def read(self, *, request_id: str | None = None, after: int = 0, limit: int = 50,
             include_content: bool = False) -> list[dict]:
        """Lire une page et déchiffrer seulement sur demande explicite."""

        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT sequence, payload, previous_hash, event_hash FROM events "
                    "WHERE sequence > ? AND (? IS NULL OR request_id = ?) ORDER BY sequence LIMIT ?",
                    (after, request_id, request_id, limit),
                ).fetchall()

            result = []

            for sequence, payload, previous, event_hash in rows:
                # Transformer le texte JSON en données utilisables par le programme.
                event = json.loads(payload)

                for field in ("question", "answer", "inference_input"):
                    value = event.get(field)

                    if isinstance(value, dict):
                        encrypted = value.pop("encrypted", None)

                        # Masquer le contenu conservé en clair lorsqu’il n’a pas été explicitement demandé.
                        if not include_content:
                            value.pop('text', None)

                        # Déchiffrer le contenu uniquement sur demande et avec une clé disponible.
                        if include_content and encrypted and self.cipher:
                            # Déchiffrer le contenu avec la clé fournie.
                            value["text"] = self.cipher.decrypt(encrypted)

                result.append({"sequence": sequence, "event": event,
                               "previous_hash": previous, "event_hash": event_hash})

            return result
        except (OSError, sqlite3.Error, InvalidToken) as error:
            raise AuditUnavailableError("Journal d'audit indisponible.") from error

    def verify(self) -> dict:
        """Vérifier la chaîne complète ; publier sa tête dans un stockage indépendant."""

        try:
            with closing(self._connect()) as connection:
                previous = "0" * 64
                count = 0

                for sequence, payload, parent, current in connection.execute(
                    "SELECT sequence, payload, previous_hash, event_hash FROM events ORDER BY sequence"
                ):
                    # Signaler le premier événement dont le numéro, le lien ou l’empreinte ne correspond plus.
                    if sequence != count + 1 or parent != previous or current != digest(parent + payload):
                        return {"valid": False, "broken_at": sequence}

                    count += 1
                    previous = current

                return {"valid": True, "events": count, "head_hash": previous}
        except (OSError, sqlite3.Error) as error:
            raise AuditUnavailableError("Journal d'audit indisponible.") from error
