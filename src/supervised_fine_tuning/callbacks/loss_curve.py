"""Callback de visualisation ; le lissage ne modifie aucune métrique du Trainer."""

import time

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from transformers import TrainerCallback


class CourbeLogLoss(TrainerCallback):
    """Affiche la cross-entropy par token déjà calculée par le Trainer."""

    def __init__(self, fenetre_lissage=50):
        if type(fenetre_lissage) is not int or fenetre_lissage < 1:
            raise ValueError("fenetre_lissage doit être un entier positif.")

        self.fenetre_lissage = fenetre_lissage

        # Préparer la figure et les axes du graphique.
        self.figure, self.axes = plt.subplots(figsize=(9, 4.5))
        self.affichage = None
        self.dernier_trace = 0.0
        plt.close(self.figure)  # Évite un deuxième affichage automatique.

    def tracer(self, historique):
        """Dessiner les pertes et les frontières d'époque sans changer les métriques."""

        self.axes.clear()
        self._plot_losses(historique)
        self._plot_epochs(historique)
        self._display_curve()

    def _plot_losses(self, historique):
        """Placer chaque série à ses propres pas de mesure."""

        series = (
            (("loss", "train_loss"), "Entraînement", "tab:blue", None),
            (("eval_loss", "eval_validation_loss"), "Validation", "tab:orange", "o"),
        )

        for cles, label, couleur, marqueur in series:
            points = []

            for ligne in historique:
                cle = next((c for c in cles if ligne.get(c) is not None), None)

                if cle is not None and ligne.get("step") is not None:
                    points.append((ligne["step"], ligne[cle]))

            if points:
                x, y = zip(*sorted(points))

                if label == "Entraînement":
                    self._plot_training_loss(x, y, couleur)
                else:
                    self.axes.plot(
                        x,
                        y,
                        color=couleur,
                        marker=marqueur,
                        markersize=4,
                        linewidth=1.5,
                        label=label,
                    )
            elif label == "Entraînement":
                self.axes.text(
                    0.02,
                    0.03,
                    "Perte d'entraînement absente de l'historique",
                    transform=self.axes.transAxes,
                    color=couleur,
                    fontsize=9,
                )

    def _plot_training_loss(self, x, y, couleur):
        """Afficher ensemble les pertes brutes et leur moyenne mobile visuelle."""

        # Lissage visuel uniquement : les métriques enregistrées restent intactes.
        self.axes.plot(
            x,
            y,
            color=couleur,
            alpha=0.12,
            linewidth=0.7,
            label="Entraînement brut",
        )
        moyenne = (
            pd.Series(y).rolling(self.fenetre_lissage, min_periods=1).mean()
        )
        self.axes.plot(
            x,
            moyenne,
            color=couleur,
            linewidth=2,
            label=f"Entraînement — moyenne mobile ({self.fenetre_lissage} mesures)",
        )

    def _plot_epochs(self, historique):
        """Interpoler les frontières d'époque depuis les points réellement enregistrés."""

        # Positions des frontières d'époque d'après l'historique réel.
        positions = {}

        for ligne in historique:
            if ligne.get("epoch") is not None and ligne.get("step") is not None:
                positions[ligne["step"]] = ligne["epoch"]

        precedent_step, precedente_epoque = 0, 0.0
        prochaine_epoque = 1

        for step, epoque in sorted(positions.items()):
            while epoque >= prochaine_epoque:
                fraction = (prochaine_epoque - precedente_epoque) / (
                    epoque - precedente_epoque
                )
                frontiere = precedent_step + fraction * (step - precedent_step)
                self.axes.axvline(frontiere, color="gray", linestyle="--", alpha=0.6)
                self.axes.text(
                    frontiere,
                    0.98,
                    f"Fin époque {prochaine_epoque}",
                    transform=self.axes.get_xaxis_transform(),
                    rotation=90,
                    va="top",
                    ha="right",
                    fontsize=9,
                )
                prochaine_epoque += 1

            precedent_step, precedente_epoque = step, epoque

    def _display_curve(self):
        """Configurer les axes et mettre à jour le même affichage dans le notebook."""

        self.axes.set(
            xlabel="Mises à jour de l'optimiseur",
            ylabel="Log-loss (cross-entropy par token)",
            title="Évolution de la perte pendant l'entraînement",
        )
        self.axes.grid(alpha=0.25)

        if self.axes.lines:
            self.axes.legend()

        # Ajuster l’espacement du graphique pour garder les libellés lisibles.
        self.figure.tight_layout()

        if self.affichage is None:
            # Afficher les résultats dans le notebook.
            self.affichage = display(self.figure, display_id=True)
        else:
            self.affichage.update(self.figure)

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Rafraîchir au plus toutes les deux secondes sur le processus principal."""

        if not state.is_world_process_zero or not logs:
            return

        if not any(cle in logs for cle in ("loss", "eval_loss")):
            return

        # Limite le coût de rafraîchissement sans perdre de points de mesure.
        maintenant = time.monotonic()

        if maintenant - self.dernier_trace >= 2:
            self.tracer(state.log_history)
            self.dernier_trace = maintenant

    def on_train_end(self, args, state, control, **kwargs):
        """Conserver le dernier état de la courbe à la fin de l’entraînement."""

        if state.is_world_process_zero:
            self.tracer(state.log_history)
