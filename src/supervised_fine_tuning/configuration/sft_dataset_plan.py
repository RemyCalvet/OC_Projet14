"""Quotas explicites des conversations SFT et équilibre des priorités de triage."""

import tomllib
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class SftDatasetPlan:
    """Compter des conversations distinctes ; les labels null ne remplissent pas un quota classable."""

    total: int
    seed: int
    tasks: dict
    priorities: dict

    def __post_init__(self):
        if type(self.total) is not int or self.total < 1 or type(self.seed) is not int:
            raise ValueError("Taille positive et graine entière requises.")

        if set(self.tasks) != {"triage", "clinical_analysis", "medical_question"}:
            raise ValueError("Les trois tâches SFT sont requises.")

        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in self.tasks.values()) or sum(Fraction(str(v)) for v in self.tasks.values()) != 100:
            raise ValueError("Les pourcentages des tâches doivent être positifs et totaliser 100.")

        if set(self.priorities) != {"URGENCE_VITALE", "URGENCE_MODEREE", "CONSULTATION_DIFFEREE"}:
            raise ValueError("Les trois priorités métier sont requises.")

        for value in self.priorities.values():
            if type(value) not in (int, float) or value <= 0 or (type(value) is float and not math.isfinite(value)):
                raise ValueError("Les poids des priorités doivent être des nombres positifs et finis.")

    @classmethod
    def load(cls, path=None):
        """Lire le plan versionné, sans parcourir les corpus ni charger de modèle."""

        path = Path(path) if path is not None else Path(__file__).with_name("sft_dataset.toml")

        # Lire le contenu du fichier en mémoire.
        return cls(**tomllib.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def _allocate(total, weights):
        """Répartir un entier par plus forts restes, avec départage stable par ordre déclaré."""

        names = list(weights)

        # Calcul rationnel : 1.75 / 1 / 1 produit des restes exactement égaux,
        # sans que les imprécisions flottantes changent le bénéficiaire de l'arrondi.
        exact_weights = {name: Fraction(str(weights[name])) for name in names}
        weight = sum(exact_weights.values())
        shares = {name: total * exact_weights[name] / weight for name in names}
        quotas = {name: shares[name].numerator // shares[name].denominator for name in names}

        # Le rang initial rend le départage des ex aequo reproductible.
        remainders = [(-(shares[name] - quotas[name]), rank, name) for rank, name in enumerate(names)]

        for _, _, name in sorted(remainders)[:total - sum(quotas.values())]:
            quotas[name] += 1

        return quotas

    def task_quotas(self):
        """Répartir la cible globale selon les pourcentages configurés, y compris décimaux."""

        return self._allocate(self.total, self.tasks)

    def bucket_quotas(self):
        """Répartir le quota triage proportionnellement aux poids, sans modifier son total."""

        tasks = self.task_quotas()

        return self._allocate(tasks["triage"], self.priorities) | {
            "clinical_analysis": tasks["clinical_analysis"],
            "medical_question": tasks["medical_question"],
        }

    def describe(self):
        """Fournir un manifeste lisible du plan et de ses conventions de comptage."""

        return {"total": self.total, "seed": self.seed, "percentages": dict(self.tasks), "tasks": self.task_quotas(),
                "quotas": self.bucket_quotas(), "priority_weights": dict(self.priorities), "null_triage_inclus": False,
                "comptage": "Conversations distinctes avant répétition ; partitions sources conservées."}
