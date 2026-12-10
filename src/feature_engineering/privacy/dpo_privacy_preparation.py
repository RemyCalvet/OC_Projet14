"""Désidentifier les messages des préférences DPO avec le moteur partagé."""

from copy import deepcopy

from .privacy_preparation import PrivacyPreparation


class DpoPrivacyPreparation(PrivacyPreparation):
    """Conserver les rôles et préférences, masquer seulement le contenu textuel."""

    FIELDS = ("prompt", "chosen", "rejected")

    def redact_batch(self, rows, *, batch_size=128, cache=None):
        """Dédupliquer les messages du lot et réutiliser les résultats stabilisés en cache."""

        rows = deepcopy(rows)
        texts = dict.fromkeys(message['content'] for row in rows for field in self.FIELDS
                              for message in row[field] if message['content'].strip())
        missing = []

        for text in texts:
            texts[text] = cache.get(text) if cache is not None else None

            if texts[text] is None:
                missing.append(text)

        if missing:
            # Masquer les données personnelles dans tout le lot de textes.
            masked = self.redactor.redact_batch(missing, language='en', batch_size=batch_size)

            if len(masked) != len(missing):
                raise ValueError('Effectif du lot anonymisé incohérent.')

            texts.update(zip(missing, masked))

            if cache is not None:
                cache.put_many(zip(missing, masked))

        for row in rows:
            for field in self.FIELDS:
                for message in row[field]:
                    if message['content'].strip():
                        message['content'] = texts[message['content']]

            row['desidentification'] = {
                'moteur': 'presidio', 'configuration_sha256': self.config_hash,
                'contenu_sha256': self.fingerprint(row), 'langue': 'en'}

        return rows

    def redact(self, row, *, language="en"):
        """Anonymiser chaque message et figer une preuve liée aux textes exportés."""

        row = deepcopy(row)

        for field in self.FIELDS:
            for message in row[field]:
                if message["content"].strip():
                    # Masquer les données personnelles avant de conserver ou d’utiliser le texte.
                    message["content"] = self.redactor.redact(message["content"], language=language)

        row["desidentification"] = {
            "moteur": "presidio", "configuration_sha256": self.config_hash,
            "contenu_sha256": self.fingerprint(row), "langue": language,
        }

        return row

    @classmethod
    def verify_proof(cls, row, configuration_hash):
        """Refuser les preuves absentes ou incompatibles avec le contenu et la configuration."""

        proof = row.get("desidentification", {})

        if (proof.get("moteur") != "presidio" or proof.get("langue") != "en"
                or proof.get("configuration_sha256") != configuration_hash
                or proof.get("contenu_sha256") != cls.fingerprint(row)):
            raise ValueError("Passage Presidio DPO obligatoire : preuve absente ou texte modifié.")

    def validate(self, row):
        """Contrôler la preuve et l'absence d'identifiants encore détectés."""

        self.verify_proof(row, self.config_hash)

        for field in self.FIELDS:
            for message in row[field]:
                text = message["content"]

                if text.strip() and self.redactor.redact(text, language="en") != text:
                    raise ValueError("Presidio détecte encore un identifiant DPO.")
