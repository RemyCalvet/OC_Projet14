"""Cache persistant des résultats stabilisés, sans texte source en clair dans les clés."""

import hashlib
import sqlite3


class DpoPrivacyCache:
    """Réutiliser les textes anonymisés pour une politique et une langue données."""

    def __init__(self, path, policy):
        # Ouvrir la base de données pour lire ou enregistrer les informations.
        self.connection = sqlite3.connect(path)
        self.connection.execute('CREATE TABLE IF NOT EXISTS texts (key TEXT PRIMARY KEY, value TEXT, digest TEXT)')
        self.policy = policy
        self.hits = 0
        self.misses = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def _key(self, text):
        # Calculer une empreinte pour identifier ce contenu.
        return hashlib.sha256((self.policy + '\0en\0' + text).encode()).hexdigest()

    def get(self, text):
        """Retourner un résultat intègre, ou demander son recalcul."""

        row = self.connection.execute('SELECT value, digest FROM texts WHERE key=?', (self._key(text),)).fetchone()

        if row and hashlib.sha256(row[0].encode()).hexdigest() == row[1]:
            self.hits += 1

            return row[0]

        self.misses += 1

        return None

    def put_many(self, values):
        """Valider atomiquement les résultats stabilisés du lot."""

        with self.connection:
            # Calculer une empreinte pour identifier ce contenu.
            self.connection.executemany('INSERT OR REPLACE INTO texts VALUES (?, ?, ?)',
                [(self._key(source), target, hashlib.sha256(target.encode()).hexdigest())
                 for source, target in values])
