"""Les préférences de longueur restent subordonnées aux quotas et à la provenance."""

from collections import Counter
import random
import unittest
from unittest.mock import Mock

from src.feature_engineering.annotations.annotation_identity import AnnotationIdentity
from src.supervised_fine_tuning.configuration.sft_dataset_plan import SftDatasetPlan
from src.supervised_fine_tuning.data.sft_dataset_selector import SftDatasetSelector


class ShortAnswerSelectionTests(unittest.TestCase):
    @staticmethod
    def _encode_words(text, **kwargs):
        return text.split()

    def selector(self):
        tokenizer = Mock()
        tokenizer.encode.side_effect = self._encode_words
        plan = SftDatasetPlan(5000, 42,
                              {"triage": 75, "clinical_analysis": 12.5, "medical_question": 12.5},
                              {"URGENCE_VITALE": 1, "URGENCE_MODEREE": 1, "CONSULTATION_DIFFEREE": 1})

        # Préparer la sélection des exemples selon les quotas du projet.
        return SftDatasetSelector(plan, tokenizer)

    def test_full_5000_selection_preserves_quotas_and_prefers_short_answers(self):
        selector = self.selector()
        rows = []

        for category, quota in selector.plan.bucket_quotas().items():
            for index in range(quota * 2):
                identifier = f'{category}-{index}'
                length = 30 if index < quota else 180

                # Rattacher l’enregistrement à son identité dans le corpus source.
                rows.append({'identity': AnnotationIdentity.from_record('MediQAl', 'train.json', {'id': identifier}),
                    'group_id': identifier, 'split': 'train', 'statut': 'ok',
                    'observations_verifiees': True, 'justification_verifiee': True,
                    'user': identifier, 'answer': identifier + ' mot' * (length - 1),
                    'task': 'triage' if category in selector.plan.priorities else category,
                    'niveau_urgence': category if category in selector.plan.priorities else None})

        chosen, report = selector.select(rows)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(Counter(row['task'] for row in chosen),
                         {'triage': 3750, 'clinical_analysis': 625, 'medical_question': 625})
        selector.validate_selected(chosen)
        self.assertGreaterEqual(sum(len(row['answer'].split()) <= 128 for row in chosen), 4000)
        self.assertTrue(report['complet'])
        self.assertEqual(chosen, selector.select(list(reversed(rows)))[0])

    def test_shortage_uses_complete_long_answers_without_duplication(self):
        selector = self.selector()
        rows = [{'answer': 'mot ' * n} for n in [20, 180, 300, 400, 500]]
        chosen = selector._sample(rows, 4, random.Random(42))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(sorted(len(row['answer'].split()) for row in chosen), [20, 180, 300, 400])
        self.assertEqual(len({id(row) for row in chosen}), 4)
        self.assertTrue(all(row in rows for row in chosen))

    def test_source_representation_survives_short_preference(self):
        selector = self.selector()
        rows = []

        for source, length in [('MediQAl', 20), ('MedQuAD', 350)]:
            for index in range(5):
                # Rattacher l’enregistrement à son identité dans le corpus source.
                rows.append({'identity': AnnotationIdentity.from_record(source, 'train.json', {AnnotationIdentity.ID_FIELDS[source]: index}),
                             'task': 'medical_question', 'answer': 'mot ' * length})

        chosen = selector._sample_questions(rows, 4, random.Random(42))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual({r['identity']['dataset'] for r in chosen}, {'MediQAl', 'MedQuAD'})


if __name__ == '__main__':
    unittest.main()
