"""Tableaux et graphiques du même avancement que le lanceur etat_annotations.bat."""

from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ..feature_engineering.annotations.annotation_progress import AnnotationProgress
from ..feature_engineering.annotations.annotation_repository import AnnotationRepository
from ..feature_engineering.annotations.annotation_sources import AnnotationSources
from .annotation_classification_overview import AnnotationClassificationOverview


class AnnotationOverview:
    """Présenter des compteurs issus des sources actuelles, sans écrire d'annotation.

    Une annotation de niveau null compte comme analysée. Une annotation obsolète
    ne couvre plus sa source. Les réponses des lots en cours sont dédupliquées
    par AnnotationProgress ; elles ne sont pas ajoutées aux propositions importées.
    """

    LABELS = {
        "total": "Enregistrements", "ia": "Présaisies IA", "ok": "Vérifiées",
        "en_cours": "Sauvegardées en lot", "obsoletes": "Obsolètes", "absentes": "Absentes",
    }

    def __init__(self, report, *, started_at=None):
        self.report = report
        self.classifications = AnnotationClassificationOverview(report)
        self.finished_at = datetime.now(timezone.utc)
        self.started_at = started_at or self.finished_at
        self.datasets = self._frame([
            {"Dataset": name, **counts} for name, counts in report["datasets"].items()
        ], ("Dataset",))
        self.files = self._frame([
            {"Dataset": row["dataset"], "Fichier": row["arborescence"],
             **{field: row[field] for field in AnnotationProgress.FIELDS}}
            for row in report["fichiers"]
        ], ("Dataset", "Fichier"))

    @classmethod
    def load(cls, root, *, source_root=None, annotations_path=None):
        """Relire les corpus et le référentiel, comme le .bat, sans importer les réponses."""

        root = Path(root).resolve()
        source_root = Path(source_root) if source_root is not None else root / "data/datasets"
        annotations_path = Path(annotations_path) if annotations_path is not None else root / "data/processed_annotations/annotations.jsonl"
        started = datetime.now(timezone.utc)
        print("Lecture des sources et rapprochement des annotations en cours…", flush=True)

        # Ouvrir le référentiel des annotations existantes.
        progress = AnnotationProgress(AnnotationSources.triage(source_root),
                                      AnnotationRepository(annotations_path), annotations_path.parent / "lots")

        return cls(progress.build(include_classifications=True), started_at=started)

    @classmethod
    def _frame(cls, rows, identifiers):
        """Calculer des pourcentages sur les effectifs, en gardant des colonnes numériques."""

        columns = [*identifiers, *AnnotationProgress.FIELDS]

        # Rassembler les résultats dans un tableau pour les analyser.
        frame = pd.DataFrame(rows, columns=columns)
        frame[list(AnnotationProgress.FIELDS)] = frame[list(AnnotationProgress.FIELDS)].astype("int64")
        frame["analyses"] = frame["ia"] + frame["ok"] + frame["en_cours"]
        denominator = frame["total"].where(frame["total"] > 0)
        frame["Couverture (%)"] = (100 * frame["analyses"] / denominator).fillna(0)
        frame["Vérifiées (%)"] = (100 * frame["ok"] / denominator).fillna(0)

        return frame

    def display_summary(self):
        """Expliquer le périmètre du comptage et signaler les anomalies sans les masquer."""

        counts = self.report["total"]
        print(AnnotationProgress.format_line("TOTAL", counts))
        print(f"Lecture : {self.started_at:%Y-%m-%d %H:%M:%S} à {self.finished_at:%H:%M:%S} UTC.")
        print("Analysées = présaisies IA + vérifiées + réponses sauvegardées en lot ; niveaux null inclus.")
        print("La couverture ne mesure ni la qualité clinique ni le nombre d'exemples prêts pour le SFT.")

        if self.report["hors_sources"]:
            print(f"Attention : {self.report['hors_sources']} annotations sans source correspondante.")

        for warning in self.report["avertissements"]:
            print("Attention : " + warning)

    def distribution_table(self):
        """Retourner la part de chaque corpus dans le nombre total d'enregistrements."""

        frame = self.datasets[["Dataset", "total"]].copy()
        total = int(frame["total"].sum())
        frame["Part du corpus (%)"] = 100 * frame["total"] / total if total else 0.0

        return frame.rename(columns=self.LABELS).set_index("Dataset")

    def coverage_table(self, *, include_total=True):
        """Afficher les états exclusifs et le taux global pondéré par les effectifs."""

        frame = self.datasets.copy()

        if include_total:
            total = self._frame([{"Dataset": "TOTAL", **self.report["total"]}], ("Dataset",))
            frame = pd.concat([frame, total], ignore_index=True)

        return frame.rename(columns=self.LABELS | {"analyses": "Analysées"}).set_index("Dataset")

    def file_table(self, dataset=None):
        """Détailler les mêmes compteurs par fichier, éventuellement pour un corpus."""

        frame = self.files.copy()

        if dataset is not None:
            if dataset not in self.report["datasets"]:
                raise ValueError(f"Dataset inconnu : {dataset}")

            frame = frame.loc[frame["Dataset"] == dataset]

        return frame.rename(columns=self.LABELS | {"analyses": "Analysées"}).set_index(["Dataset", "Fichier"])

    @staticmethod
    def style_table(frame):
        """Formater les valeurs françaises sans convertir les données numériques en texte."""

        formats = {column: "{:.1f}" if column.endswith("(%)") else "{:,.0f}" for column in frame.columns}

        return frame.style.format(formats, decimal=",", thousands=" ")

    def plot_distribution(self):
        """Tracer les effectifs et parts des corpus, sans confondre lignes et patients."""

        frame = self.distribution_table().sort_values("Enregistrements", ascending=False)

        # Préparer la figure et les axes du graphique.
        figure, axis = plt.subplots(figsize=(12, 4.8), layout="constrained")
        bars = axis.barh(frame.index, frame["Enregistrements"], color="#189AB4")
        labels = [f"{count:,} ({share:.1f} %)".replace(",", " ")
                  for count, share in zip(frame["Enregistrements"], frame["Part du corpus (%)"])]
        axis.bar_label(bars, labels=labels, padding=7)
        axis.invert_yaxis()
        axis.set(xlabel="Nombre d'enregistrements (occurrences, pas patients uniques)",
                 title="Répartition des enregistrements par dataset")
        axis.set_xlim(0, max(int(frame["Enregistrements"].max()) if not frame.empty else 0, 1) * 1.35)
        axis.grid(axis="x", alpha=0.15)
        axis.set_axisbelow(True)

        return figure
