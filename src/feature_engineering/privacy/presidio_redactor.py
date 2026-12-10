"""Analyse Presidio et masquage des identifiants directs, sans journaliser le texte."""

import re


class PresidioRedactor:
    """Un moteur FR configuré est requis ; aucune fausse garantie d'anonymat."""

    ENTITIES = (
        "PERSON",
        "PHONE_NUMBER",
        "EMAIL_ADDRESS",
        "IBAN_CODE",
        "CREDIT_CARD",
        "IP_ADDRESS",
    )

    def __init__(self, analyzer=None, *, configuration=None):
        if analyzer is None:
            if configuration is None:
                raise ValueError(
                    "Fournir la configuration NLP Presidio et ses modèles locaux, notamment pour le français."
                )

            try:
                from importlib.util import find_spec

                from presidio_analyzer import AnalyzerEngine
                from presidio_analyzer.nlp_engine import NlpEngineProvider

                for model in configuration["models"]:
                    if find_spec(model["model_name"]) is None:
                        raise RuntimeError(
                            f"Modèle linguistique Presidio absent : {model['model_name']}. Installer les modèles configurés avant la préparation."
                        )

                provider = NlpEngineProvider(nlp_configuration=configuration)
                languages = [item["lang_code"] for item in configuration["models"]]
                analyzer = AnalyzerEngine(
                    nlp_engine=provider.create_engine(), supported_languages=languages
                )
            except ImportError as error:
                raise RuntimeError(
                    "Installer presidio-analyzer et configurer son moteur français avant la désidentification."
                ) from error

        self.analyzer = analyzer

    def redact(self, text: str, *, language: str = "fr") -> str:
        """Masquer jusqu'à stabilisation : le contexte modifié peut révéler une autre détection."""

        for _ in range(8):
            redacted = self._redact_once(text, language=language)

            if redacted == text:
                return redacted

            text = redacted

        raise ValueError("Désidentification Presidio non stabilisée après huit passages.")

    def _redact_once(self, text: str, *, language: str) -> str:
        """Retourner le texte masqué sans journalisation ni écriture sur disque.

        Fusionner les détections chevauchantes ; lever ValueError si le moteur
        fournit une position hors du texte. Les erreurs du moteur sont propagées.
        """

        results = self.analyzer.analyze(
            text=text, language=language, entities=list(self.ENTITIES)
        )

        return self._mask(text, results)

    def redact_batch(self, texts, *, language="en", batch_size=128):
        """Analyser par lots, puis réanalyser seulement les textes modifiés jusqu'à stabilisation."""

        from presidio_analyzer import BatchAnalyzerEngine

        # Analyser plusieurs textes ensemble pour réduire le temps passé à chercher les données personnelles.
        engine = BatchAnalyzerEngine(self.analyzer)
        output = list(texts)
        pending = list(range(len(output)))

        for _ in range(8):
            if not pending:
                return output

            results = engine.analyze_iterator(
                [output[i] for i in pending], language=language, batch_size=batch_size,
                n_process=1, entities=list(self.ENTITIES))

            if len(results) != len(pending):
                raise ValueError("Effectif du lot Presidio incohérent.")

            changed = []

            for index, detections in zip(pending, results):
                masked = self._mask(output[index], detections)

                if masked != output[index]:
                    changed.append(index)
                    output[index] = masked

            # Recontrôler uniquement les textes modifiés : un masquage peut révéler une nouvelle détection.
            pending = changed

        if pending:
            raise ValueError("Désidentification Presidio non stabilisée après huit passages.")

        return output

    @staticmethod
    def _mask(text, results):
        """Fusionner les détections et préserver les marqueurs déjà insérés."""

        spans = sorted((r.start, r.end) for r in results)
        masks = [match.span() for match in re.finditer(re.escape("[IDENTIFIANT_MASQUE]"), text)]
        merged = []

        for start, end in spans:
            if not 0 <= start < end <= len(text):
                raise ValueError("Position de détection Presidio invalide.")

            # Les marqueurs déjà insérés ne sont pas de nouvelles données personnelles.
            if any(left <= start and end <= right for left, right in masks):
                continue

            # Réunir les zones qui se chevauchent pour ne pas masquer deux fois le même passage.
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))

        result = text

        # Remplacer les zones de droite à gauche pour conserver les positions des passages restants.
        for start, end in reversed(merged):
            result = result[:start] + "[IDENTIFIANT_MASQUE]" + result[end:]

        return result
