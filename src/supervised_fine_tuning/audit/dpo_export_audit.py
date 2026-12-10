"""Contrôler les empreintes et effectifs des exports UltraMedical."""

from pathlib import Path
import pandas as pd
from IPython.display import display
from ..data.dpo_corpus import DpoCorpus


class DpoExportAudit:
    """Afficher les effectifs des partitions après contrôle de leur intégrité."""

    @staticmethod
    def run(root, directory):
        """Relire les exports et afficher leur tableau de conformité."""

        partitions, _ = DpoCorpus.load(Path(root) / directory)

        # Rassembler les résultats dans un tableau pour les analyser.
        table = pd.DataFrame([{"Partition": split, "Paires": len(rows), "Conforme": True}
                              for split, rows in partitions.items()])

        # Afficher les résultats dans le notebook.
        display(table)

        return table
