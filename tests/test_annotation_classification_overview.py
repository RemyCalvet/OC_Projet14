"""Vérifier regroupement, filtres et dénominateurs des répartitions d'annotations."""

import unittest

import matplotlib.pyplot as plt

from src.analyse_exploratoire.annotation_classification_overview import AnnotationClassificationOverview


class AnnotationClassificationOverviewTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        report = {"datasets": {"A": {}, "B": {}, "Vide": {}}, "classifications": [
            {"dataset": "A", "statut": "ia", "niveau_french": "1", "nombre": 2},
            {"dataset": "A", "statut": "ok", "niveau_french": "2", "nombre": 1},
            {"dataset": "A", "statut": "en_cours", "niveau_french": None, "nombre": 1},
            {"dataset": "B", "statut": "ia", "niveau_french": "4", "nombre": 6},
            {"dataset": "B", "statut": "ok", "niveau_french": "5", "nombre": 2},
        ]}
        self.view = AnnotationClassificationOverview(report)
        self.addCleanup(plt.close, "all")

    def test_global_french_and_priority_totals_match(self):
        french = self.view.table()
        priorities = self.view.table("priorities")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(french["Annotations"].sum(), 12)
        self.assertEqual(priorities["Annotations"].sum(), 12)
        self.assertEqual(priorities.loc["URGENCE_VITALE", "Annotations"], 3)
        self.assertEqual(priorities.loc["URGENCE_MODEREE", "Annotations"], 6)
        self.assertEqual(priorities.loc["CONSULTATION_DIFFEREE", "Annotations"], 2)
        self.assertEqual(priorities.loc[self.view.NULL, "Annotations"], 1)
        self.assertAlmostEqual(priorities["Part (%)"].sum(), 100)

    def test_dataset_denominators_and_empty_dataset(self):
        table = self.view.table(by_dataset=True)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(table.loc[("A", "1"), "Part (%)"], 50)
        self.assertEqual(table.loc[("B", "4"), "Part (%)"], 75)
        self.assertEqual(table.loc["Vide", "Part (%)"].sum(), 0)
        self.assertFalse(table.isna().any().any())

    def test_verified_filter_and_null_exclusion_change_denominator(self):
        verified = self.view.table("priorities", statuses=("ok",))

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(verified["Annotations"].sum(), 3)
        self.assertNotIn("Présaisies IA", verified.columns)
        classified = self.view.table(include_null=False)
        self.assertNotIn(self.view.NULL, classified.index)
        self.assertEqual(classified["Annotations"].sum(), 11)
        self.assertAlmostEqual(classified["Part (%)"].sum(), 100)

        with self.assertRaises(ValueError):
            self.view.table(statuses=("obsolete",))

    def test_global_and_dataset_plots_keep_null_separate(self):
        global_plot = self.view.plot_global("priorities")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(global_plot.axes[0].patches), 4)
        dataset_plot = self.view.plot_by_dataset()
        self.assertEqual(len(dataset_plot.axes[0].containers), 7)
        self.assertAlmostEqual(sum(c.patches[0].get_width() for c in dataset_plot.axes[0].containers), 100)
