"""Regroupement transitif des conversations avant leur partitionnement."""

from collections import defaultdict

from ...common.partitioning.connected_components import ConnectedComponents
from ...common.text.text_normalizer import TextNormalizer
from ...feature_engineering.annotations.annotation_identity import AnnotationIdentity


class GroupedSplitter:
    """Garder ensemble les liens transitifs pour empêcher une fuite entre partitions.

    Les conversations sont reliées par identité source, groupe et entrée
    normalisée. L'affectation des groupes aux partitions relève du sélecteur SFT.
    """

    @staticmethod
    def normalize_patient(text):
        """Produire une clé NFC insensible à la casse et aux espacements."""

        return TextNormalizer.normalize(text)

    @classmethod
    def conversation_keys(cls, row):
        """Relier les conversations par identité source, groupe et entrée normalisée."""

        return (("source", AnnotationIdentity.key(row["identity"])),
                ("group", row["group_id"]),
                ("user", cls.normalize_patient(row["user"])))

    @classmethod
    def connected_groups(cls, rows, links):
        """Réunir les lignes reliées, y compris transitivement, selon les clés fournies."""

        components = ConnectedComponents()

        # Rattacher au même groupe les conversations qui partagent une clé commune.
        for index, item in enumerate(rows):
            components.connect([("row", index), *(("link", key) for key in links(item))])

        # Rassembler les conversations par groupe après avoir suivi tous leurs liens.
        groups = defaultdict(list)

        for index, item in enumerate(rows):
            groups[components.root(("row", index))].append(item)

        return groups.values()
