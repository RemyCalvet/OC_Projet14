"""Mesurer les conversations SFT avec le tokenizer local et le template d'entraînement."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ..supervised_fine_tuning.data.clinical_corpus import ClinicalData
from ..feature_engineering.base.formatting.prompt_selector import PromptSelector


class TokenLengthOverview:
    """Comparer les longueurs complètes sans tronquer ni modifier les conversations."""

    def __init__(self, frame, limits):
        self.frame = frame
        self.limits = tuple(limits)

    @classmethod
    def load(cls, path, *, limits=(2048, 4096, 8192), tokenizer=None):
        """Compter système, utilisateur, réponse et marqueurs ChatML, sans charger de poids."""

        # Préparer l’outil de découpage du texte utilisé par le modèle.
        tokenizer = tokenizer if tokenizer is not None else ClinicalData.create_tokenizer()
        records = []

        for row in ClinicalData.read_jsonl(Path(path)):
            # Choisir les consignes correspondant à la tâche demandée.
            messages = [
                {"role": "system", "content": PromptSelector.for_task(row["task"]).strip()},
                {"role": "user", "content": row["user"]},
                {"role": "assistant", "content": row["answer"]},
            ]

            # Mettre les messages au format de dialogue attendu par le modèle.
            encoded = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)
            records.append({"Dataset": row["identity"]["dataset"], "Tâche": row["task"],
                            "Tokens": len(encoded["input_ids"])})

        if not records:
            raise ValueError("Aucune conversation à mesurer dans le fichier SFT.")

        # Rassembler les résultats dans un tableau pour les analyser.
        return cls(pd.DataFrame(records), limits)

    def summary(self, by=None):
        """Présenter effectifs, moyenne, minimum, médiane, P90/P95/P99 et maximum."""

        values = self.frame.groupby(by)["Tokens"] if by else self.frame["Tokens"]
        result = values.describe(percentiles=[0.5, 0.9, 0.95, 0.99])

        if by is None:
            result = result.to_frame("GLOBAL").T

        return result.rename(columns={"count": "Conversations", "mean": "Moyenne", "std": "Écart type",
                                      "min": "Minimum", "50%": "Médiane", "90%": "P90", "95%": "P95",
                                      "99%": "P99", "max": "Maximum"}).round(1)

    def exceedances(self, by=None):
        """Compter les longueurs strictement supérieures aux seuils, avec leur pourcentage."""

        groups = self.frame.groupby(by) if by else [("GLOBAL", self.frame)]
        rows = []

        for name, frame in groups:
            for limit in self.limits:
                count = int((frame["Tokens"] > limit).sum())
                rows.append({by or "Périmètre": name, "Limite (tokens)": limit,
                             "Conversations": len(frame), "Dépassements": count,
                             "Conservées": len(frame) - count, "Dépassements (%)": round(100 * count / len(frame), 2)})

        # Rassembler les résultats dans un tableau pour les analyser.
        return pd.DataFrame(rows)

    def plot_distribution(self):
        """Tracer l'histogramme et la distribution cumulée des longueurs complètes."""

        # Préparer la figure et les axes du graphique.
        figure, axes = plt.subplots(1, 2, figsize=(12, 4))
        values = self.frame["Tokens"].sort_values().to_numpy()
        axes[0].hist(values, bins=50, color="#189AB4")
        axes[0].set(xlabel="Tokens par conversation", ylabel="Conversations", title="Distribution des longueurs")
        axes[1].step(values, 100 * (pd.RangeIndex(1, len(values) + 1).to_numpy() / len(values)))
        axes[1].set(xlabel="Tokens par conversation", ylabel="Conversations cumulées (%)", title="Couverture selon la longueur")

        for axis in axes:
            for limit in self.limits:
                if limit <= values.max():
                    axis.axvline(limit, linestyle="--", color="#C24E49", alpha=0.7)

            axis.grid(alpha=0.2)

        # Ajuster l’espacement du graphique pour garder les libellés lisibles.
        figure.tight_layout()

        return figure

    def plot_exceedances(self, by="Tâche"):
        """Comparer les conversations dépassant chaque limite selon la tâche ou le dataset."""

        table = self.exceedances(by).pivot(index="Limite (tokens)", columns=by, values="Dépassements")
        axis = table.plot.bar(figsize=(10, 4), rot=0)
        axis.set(ylabel="Conversations dépassant la limite", title=f"Dépassements par {by.lower()}")

        # Ajuster l’espacement du graphique pour garder les libellés lisibles.
        axis.figure.tight_layout()

        return axis.figure
