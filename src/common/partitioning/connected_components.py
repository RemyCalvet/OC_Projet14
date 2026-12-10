"""Regrouper des clés liées sans conserver les textes ou les exemples."""


class ConnectedComponents:
    """Partager l'union-find entre les parcours en mémoire et les exports en flux."""

    def __init__(self):
        self.parents = {}
        self.priorities = {}

    def root(self, key):
        """Retrouver le groupe et raccourcir les chemins pour les lectures suivantes."""

        while self.parents[key] != key:
            self.parents[key] = self.parents[self.parents[key]]
            key = self.parents[key]

        return key

    def connect(self, keys, *, priority=0):
        """Relier les clés et propager la priorité maximale, même par lien indirect."""

        missing = object()
        representative = missing

        for key in keys:
            # Une clé nouvelle commence dans son propre groupe.
            self.parents.setdefault(key, key)
            self.priorities.setdefault(key, priority)
            current = self.root(key)

            if representative is missing:
                representative = current

            # La priorité appartient au groupe complet, pas à une seule ligne.
            self.parents[current] = representative
            self.priorities[representative] = max(
                priority, self.priorities[representative], self.priorities[current]
            )

        if representative is missing:
            raise ValueError("Au moins une clé de regroupement est requise.")

        return representative

    def priority(self, key):
        """Lire la priorité après résolution de tous les liens du groupe."""

        return self.priorities[self.root(key)]
