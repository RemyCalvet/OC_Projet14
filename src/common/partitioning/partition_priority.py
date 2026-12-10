"""Priorité des partitions lors de la préparation des données."""


class PartitionPriority:
    """Préserver le test, puis la validation, avant les données d'apprentissage."""

    ORDER = {"train": 0, "validation": 1, "test": 2}

    @classmethod
    def preferred(cls, splits):
        """Choisir la partition à conserver sans déplacer les exemples sources."""

        return max(splits, key=cls.ORDER.__getitem__)
