"""Contrôler les dénominateurs et les états présentés dans le notebook transversal."""

import unittest

import matplotlib.pyplot as plt

from src.analyse_exploratoire.annotation_overview import AnnotationOverview
from src.feature_engineering.annotations.annotation_progress import AnnotationProgress


class AnnotationOverviewTests(unittest.TestCase):
    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.a = dict(total=10, ia=6, ok=2, en_cours=2, obsoletes=0, absentes=0)
        self.b = dict(total=90, ia=9, ok=0, en_cours=0, obsoletes=2, absentes=79)
        total = {key: self.a[key] + self.b[key] for key in AnnotationProgress.FIELDS}
        self.report = {"datasets": {"A": self.a, "B": self.b}, "total": total,
                       "fichiers": [{"dataset": "A", "arborescence": "train.json", **self.a}],
                       "hors_sources": 0, "avertissements": []}
        self.view = AnnotationOverview(self.report)
        self.addCleanup(plt.close, "all")

    def test_global_coverage_is_weighted_and_pending_is_included(self):
        table = self.view.coverage_table()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(table.loc["A", "Couverture (%)"], 100)
        self.assertEqual(table.loc["B", "Couverture (%)"], 10)
        self.assertEqual(table.loc["TOTAL", "Couverture (%)"], 19)
        self.assertEqual(table.loc["TOTAL", "Vérifiées (%)"], 2)
        self.assertEqual(table.loc["TOTAL", "Analysées"], 19)
        self.assertEqual(table.loc["TOTAL", "Obsolètes"], 2)
        self.assertEqual(self.view.distribution_table().loc["A", "Part du corpus (%)"], 10)

    def test_file_filter_does_not_change_dataset_denominators(self):
        table = self.view.file_table("A")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(len(table), 1)
        self.assertEqual(table.loc[("A", "train.json"), "Couverture (%)"], 100)

        with self.assertRaisesRegex(ValueError, "Dataset inconnu"):
            self.view.file_table("Inconnu")

    def test_empty_sources_have_zero_percent_without_missing_values(self):
        empty = AnnotationProgress.empty_counts()
        view = AnnotationOverview({"datasets": {"Vide": empty}, "fichiers": [],
                                   "total": empty, "hors_sources": 0, "avertissements": []})
        table = view.coverage_table()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertFalse(table.isna().any().any())
        self.assertEqual(table.loc["TOTAL", "Couverture (%)"], 0)
        self.assertTrue(view.file_table().empty)
        self.assertEqual(view.distribution_table().loc["Vide", "Part du corpus (%)"], 0)

    def test_coverage_table_style_preserves_label(self):
        html = self.view.style_table(self.view.coverage_table()).to_html()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIn("Couverture (%)", html)
