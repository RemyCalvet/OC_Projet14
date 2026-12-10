"""Répartition des niveaux FRENCH et priorités dérivées, sur les annotations actuelles."""

from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

from ..feature_engineering.base.processing.annotation_joiner import AnnotationJoiner


class AnnotationClassificationOverview:
    """Présenter des classifications proposées ou vérifiées, sans les assimiler à une validation.

    Le rapport est construit par AnnotationProgress lors du même parcours que
    la couverture : mêmes sources, empreintes et déduplication des lots en cours.
    null reste une catégorie sans niveau, jamais une priorité supplémentaire.
    """

    STATES = {"ia": "Présaisies IA", "ok": "Vérifiées", "en_cours": "Sauvegardées en lot"}
    NULL = "Sans niveau (null)"
    FRENCH = ("1", "2", "3A", "3B", "4", "5")
    PRIORITIES = ("URGENCE_VITALE", "URGENCE_MODEREE", "CONSULTATION_DIFFEREE")
    COLORS = ("#C24E49", "#DD8353", "#CFAC4E", "#55A4AA", "#468AB4", "#679B70", "#AAB4C1")

    def __init__(self, report):
        self.report = report

    def _colors(self, kind, include_null):
        """Garder le gris pour null et des couleurs stables entre les deux périmètres."""

        colors = self.COLORS[:-1] if kind == "french" else (self.COLORS[0], self.COLORS[2], self.COLORS[5])

        return (*colors, self.COLORS[-1]) if include_null else colors

    def categories(self, kind="french", *, include_null=True):
        """Retourner l'ordre clinique ou métier, en ajoutant explicitement le niveau absent."""

        if kind not in ("french", "priorities"):
            raise ValueError("Choisir french ou priorities.")

        categories = self.FRENCH if kind == "french" else self.PRIORITIES

        return (*categories, self.NULL) if include_null else categories

    def _counts(self, kind, statuses, include_null):
        """Agréger seulement les états choisis ; aucune annotation obsolète n'entre dans le rapport."""

        if "classifications" not in self.report:
            raise ValueError("Recharger la vue pour calculer les classifications.")

        counts = Counter()

        for row in self.report["classifications"]:
            if row["statut"] not in statuses or (row["niveau_french"] is None and not include_null):
                continue

            level = row["niveau_french"]
            label = self.NULL if level is None else level if kind == "french" else AnnotationJoiner.PRIORITIES[level]
            counts[(row["dataset"], label, row["statut"])] += row["nombre"]
            counts[("TOTAL", label, row["statut"])] += row["nombre"]

        return counts

    def table(self, kind="french", *, by_dataset=False, statuses=None, include_null=True):
        """Retourner effectifs et pourcentages parmi les annotations sélectionnées, par périmètre."""

        categories = self.categories(kind, include_null=include_null)
        statuses = tuple(self.STATES) if statuses is None else tuple(statuses)

        if not statuses or set(statuses) - self.STATES.keys():
            raise ValueError("Choisir au moins un statut parmi ia, ok et en_cours.")

        counts = self._counts(kind, statuses, include_null)
        datasets = tuple(self.report["datasets"]) if by_dataset else ("TOTAL",)
        rows = []

        for dataset in datasets:
            denominator = sum(counts[(dataset, label, state)] for label in categories for state in statuses)

            for label in categories:
                states = {self.STATES[state]: counts[(dataset, label, state)] for state in statuses}
                total = sum(states.values())
                rows.append({"Dataset": dataset, "Classification": label, **states,
                             "Annotations": total, "Part (%)": 100 * total / denominator if denominator else 0.0})

        index = ["Dataset", "Classification"] if by_dataset else ["Classification"]

        # Rassembler les résultats dans un tableau pour les analyser.
        frame = pd.DataFrame(rows, columns=["Dataset", "Classification", *[self.STATES[s] for s in statuses], "Annotations", "Part (%)"])

        return frame.set_index(index).drop(columns=[] if by_dataset else ["Dataset"])

    def plot_global(self, kind="french", *, statuses=None, include_null=True):
        """Tracer effectifs et parts globaux avec un dénominateur identique au tableau."""

        table = self.table(kind, statuses=statuses, include_null=include_null)

        # Préparer la figure et les axes du graphique.
        figure, axis = plt.subplots(figsize=(12, 5), layout="constrained")
        bars = axis.barh(table.index, table["Annotations"], color=self._colors(kind, include_null))
        labels = [f"{count:,} ({share:.1f} %)".replace(",", " ") for count, share in zip(table["Annotations"], table["Part (%)"])]
        axis.bar_label(bars, labels=labels, padding=6)
        axis.invert_yaxis()
        axis.set_xlim(0, max(int(table["Annotations"].max()), 1) * 1.35)
        axis.set(xlabel="Annotations sélectionnées (pas tous les enregistrements sources)",
                 title="Répartition globale — " + ("niveaux FRENCH" if kind == "french" else "priorités métier dérivées"))

        return figure

    def plot_by_dataset(self, kind="french", *, statuses=None, include_null=True):
        """Comparer les parts au sein de chaque corpus ; conserver les effectifs dans l'étiquette."""

        table = self.table(kind, by_dataset=True, statuses=statuses, include_null=include_null)
        categories = self.categories(kind, include_null=include_null)
        counts = table["Annotations"].unstack("Classification").reindex(columns=categories)
        totals = counts.sum(axis=1)
        shares = counts.div(totals.where(totals > 0), axis=0).fillna(0) * 100

        # Préparer la figure et les axes du graphique.
        figure, axis = plt.subplots(figsize=(14, 5.7), layout="constrained")
        left = pd.Series(0.0, index=counts.index)

        for category, color in zip(categories, self._colors(kind, include_null)):
            axis.barh(counts.index, shares[category], left=left, label=category, color=color)
            left += shares[category]

        for position, total in enumerate(totals):
            axis.text(102, position, f"n = {int(total):,}".replace(",", " "), va="center")

        axis.invert_yaxis()
        axis.set(xlim=(0, 120), xticks=(0, 20, 40, 60, 80, 100),
                 xlabel="Part des annotations sélectionnées du dataset (%)",
                 title="Classifications par dataset — " + ("niveaux FRENCH" if kind == "french" else "priorités métier dérivées"))
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, frameon=False)

        return figure
