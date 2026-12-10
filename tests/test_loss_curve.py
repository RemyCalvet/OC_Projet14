"""Vérifier que le graphe conserve les mesures et les pas après réorganisation."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from src.supervised_fine_tuning.callbacks.loss_curve import CourbeLogLoss


class LossCurveTests(unittest.TestCase):
    @patch("src.supervised_fine_tuning.callbacks.loss_curve.display")
    def test_measurements_smoothing_and_epoch_boundaries(self, display):
        """Le lissage reste visuel ; les frontières suivent les époques enregistrées."""

        history = [
            {"step": 1, "epoch": 0.5, "loss": 4.0},
            {"step": 2, "epoch": 1.0, "loss": 2.0, "eval_loss": 3.0},
            {"step": 4, "epoch": 2.0, "loss": 1.0, "eval_loss": 2.0},
        ]
        original = deepcopy(history)
        curve = CourbeLogLoss(fenetre_lissage=2)
        curve.tracer(history)
        raw, smoothed, validation, first_epoch, second_epoch = curve.axes.lines

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(list(raw.get_xdata()), [1, 2, 4])
        self.assertEqual(list(raw.get_ydata()), [4.0, 2.0, 1.0])
        self.assertEqual(list(smoothed.get_ydata()), [4.0, 3.0, 1.5])
        self.assertEqual(list(validation.get_xdata()), [2, 4])
        self.assertEqual(list(first_epoch.get_xdata()), [2, 2])
        self.assertEqual(list(second_epoch.get_xdata()), [4, 4])
        curve.tracer(history)
        self.assertEqual(len(curve.axes.lines), 5)
        display.assert_called_once()
        display.return_value.update.assert_called_once_with(curve.figure)
        self.assertEqual(history, original)
