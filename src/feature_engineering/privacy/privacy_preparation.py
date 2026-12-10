"""Passage Presidio obligatoire et vérification des textes après revue."""

import hashlib
import json
from copy import deepcopy

from .presidio_redactor import PresidioRedactor


class PrivacyPreparation:
    """Une modification de texte invalide la preuve de passage précédente."""

    FIELDS = ("user", "answer", "chosen", "rejected")
    CONFIG = "src/feature_engineering/configuration/presidio.json"

    def __init__(self, redactor, configuration):
        self.redactor = redactor

        # Calculer une empreinte pour identifier ce contenu.
        self.config_hash = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_root(cls, root):
        """Charger la configuration centrale et construire le moteur Presidio ; propager une dépendance manquante."""

        configuration = json.loads((root / cls.CONFIG).read_text(encoding="utf-8"))

        # Préparer l’outil qui détecte et masque les données personnelles.
        return cls(PresidioRedactor(configuration=configuration), configuration)

    @classmethod
    def fingerprint(cls, row):
        """Calculer l'empreinte des seuls textes exportés pour détecter toute modification après désidentification."""

        content = {field: row[field] for field in cls.FIELDS if field in row}

        # Calculer une empreinte pour identifier ce contenu.
        return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def redact(self, row, *, language=None):
        """Masquer les identifiants sur une copie, conserver la preuve Presidio et remettre les attestations de revue à refaire."""

        row = deepcopy(row)
        language = language or row.get("lang") or ("en" if row["identity"]["dataset"] in ("MedQuAD", "UltraMedical-Preference") else "fr")

        if language not in ("fr", "en"):
            raise ValueError("Langue Presidio explicite fr/en requise.")

        for field in self.FIELDS:
            if field in row:
                if not isinstance(row[field], str):
                    raise ValueError(f"Champ textuel attendu avant Presidio : {field}")

                if row[field].strip():
                    # Masquer les données personnelles avant de conserver ou d’utiliser le texte.
                    row[field] = self.redactor.redact(row[field], language=language)

        row["statut"] = "ia"

        for field in ("observations_verifiees", "justification_verifiee", "pertinence_triage_verifiee"):
            if field in row:
                row[field] = False

        row["desidentification"] = {"moteur": "presidio", "configuration_sha256": self.config_hash,
                                    "contenu_sha256": self.fingerprint(row), "langue": language}

        return row

    def validate(self, row):
        """Vérifier la preuve, la configuration et les textes ; refuser tout identifiant encore détecté."""

        proof = row.get("desidentification", {})

        if proof.get("moteur") != "presidio" or proof.get("configuration_sha256") != self.config_hash or proof.get("contenu_sha256") != self.fingerprint(row):
            raise ValueError("Passage Presidio obligatoire : texte modifié, preuve absente ou configuration différente.")

        language = proof.get("langue")

        if language not in ("fr", "en"):
            raise ValueError("Langue Presidio invalide.")

        for field in self.FIELDS:
            text = row.get(field)

            if isinstance(text, str) and text.strip() and self.redactor.redact(text, language=language) != text:
                raise ValueError("Presidio détecte encore un identifiant : désidentifier puis refaire la revue.")

    @classmethod
    def summarize(cls, before, after):
        """Compter les changements et marqueurs sans conserver les textes ni les identifiants."""

        if len(before) != len(after):
            raise ValueError("Comparer les mêmes conversations avant et après Presidio.")

        report = {"conversations_traitees": len(after),
                  "conversations_modifiees": sum(cls.fingerprint(old) != cls.fingerprint(new)
                                                for old, new in zip(before, after))}

        for field in cls.FIELDS:
            if any(field in row for row in after):
                report[f"textes_modifies_{field}"] = sum(old.get(field) != new.get(field)
                                                       for old, new in zip(before, after))
                report[f"marqueurs_presents_{field}"] = sum(row.get(field, "").count("[IDENTIFIANT_MASQUE]")
                                                          for row in after)

        return report
