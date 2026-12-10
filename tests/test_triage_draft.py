"""Réutilisation fidèle des annotations dans les brouillons de réponse SFT."""

import unittest

from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.feature_engineering.annotations.annotation_record import AnnotationRecord
from src.supervised_fine_tuning.data.triage_draft import TriageDraft


class TriageDraftTests(unittest.TestCase):
    @staticmethod
    def annotation(level):
        """Construire une annotation technique sans observation médicale réelle."""

        identity = AnnotationIdentity.from_record("MediQAl", "train.json", {"id": "fixture"})

        return AnnotationRecord.proposed(identity, niveau_french=level,
                                        justification="Fait présent.\nAbsence explicitement documentée.",
                                        reference_grille="Page et rubrique de test.")

    def test_french_levels_reuse_business_mapping_and_existing_justification(self):
        expected = {"1": "URGENCE_VITALE", "2": "URGENCE_VITALE", "3A": "URGENCE_MODEREE",
                    "3B": "URGENCE_MODEREE", "4": "URGENCE_MODEREE", "5": "CONSULTATION_DIFFEREE"}

        for french, priority in expected.items():
            with self.subTest(french=french):
                annotation = self.annotation(french)
                draft = TriageDraft.build(annotation, "Observations de test.")
                self.assertEqual(draft["niveau_urgence"], priority)
                self.assertEqual(draft["answer"].splitlines()[0], "Niveau de priorité: " + priority)
                self.assertEqual(draft["answer"].splitlines()[1],
                                 "Justification: Fait présent. Absence explicitement documentée.")
                self.assertEqual(draft["annotation_sha256"], AnnotationIdentity.fingerprint(annotation))
                self.assertEqual(draft["user"], "Observations de test.")
                self.assertNotIn("Recommandation:", draft["answer"])
                self.assertNotIn(TriageDraft.MISSING_RECOMMENDATION, draft["answer"])
                self.assertFalse(draft["justification_verifiee"])

    def test_null_does_not_create_a_priority_or_uncertainty_example(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIsNone(TriageDraft.build(self.annotation(None), "Observations de test."))

    def test_verified_annotation_does_not_validate_conversation_or_invent_input(self):
        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIsNone(TriageDraft.build(self.annotation("3B") | {"statut": "ok"}, None))
