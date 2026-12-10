"""Verrou système interprocessus, libéré automatiquement à la fin du processus."""

import os


class ProcessFileLock:
    """Un fichier persistant porte le verrou ; son existence ne signifie pas verrouillé."""

    def __init__(self, path):
        self.path = path
        self.stream = None

    def __enter__(self):
        # Créer le dossier de sortie s’il n’existe pas encore.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+b")

        try:
            if not stream.seek(0, os.SEEK_END):
                stream.write(b"0")
                stream.flush()

            stream.seek(0)

            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close()

            raise RuntimeError(f"Une autre exécution utilise déjà ce dossier : {self.path.parent}. Attendre sa fin avant de relancer.") from None

        self.stream = stream

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.stream.seek(0)

            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        finally:
            self.stream.close()
            self.stream = None
