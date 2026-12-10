"""Représentation compacte du PDF conservant les positions de chaque texte."""

import json
import re


class FrenchGridContext:
    """Préserver les coordonnées du tableau sans interpréter ses critères médicaux."""

    @staticmethod
    def from_pages(pages):
        """Sérialiser chaque fragment avec sa page, sa ligne et sa colonne ; reconstruire le format ancien uniquement pour la migration."""

        structured, legacy = [], []

        for number, page in enumerate(pages, 1):
            text = page.extract_text(extraction_mode="layout")

            if not text.strip():
                raise ValueError(f"Texte absent à la page {number} : vérifier le PDF.")

            lines = []

            for index, line in enumerate(text.splitlines(), 1):
                spans = [[match.start(), match.group()] for match in
                         re.finditer(r"\S.*?(?= {2,}|$)", line.rstrip())]

                if spans:
                    lines.append([index, spans])

            structured.append({"page": number, "lignes": lines})
            compact = "\n".join(line.rstrip().replace("    ", " ")
                                for line in text.splitlines() if line.strip())
            legacy.append(f"PAGE {number}\n{compact}")

        if not structured:
            raise ValueError("La grille ne contient aucune page.")

        description = ("Grille avec positions conservées : chaque ligne est [numéro_ligne, "
                       "[[colonne_départ, texte], ...]]. Les colonnes de départ sont les "
                       "positions horizontales en caractères de l'extraction PDF. "
                       "Relie les critères aux en-têtes Tri M, Tri 1, Tri 2, Tri 3A, "
                       "Tri 3B, Tri 4 et Tri 5 grâce à ces positions ; les sauts de "
                       "ligne et positions restent ceux du tableau fourni.\n")

        # Convertir les données en texte JSON pour les conserver ou les transmettre.
        return description + json.dumps(structured, ensure_ascii=False, separators=(",", ":")), "\n\n".join(legacy)
