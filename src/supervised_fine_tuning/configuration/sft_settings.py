"""Paramètres explicites d'une expérience SFT, indépendants du notebook."""

from dataclasses import dataclass, field
from pathlib import Path
from .token_settings import TokenSettings


@dataclass
class SftSettings:
    """Regrouper les choix de l'expérience sans charger de modèle.

    Le mode essai limite les mises à jour et interdit l'évaluation finale du test.
    current est remplacé après export réussi et son prédécesseur est archivé.
    """

    root: Path
    output: Path
    trial_mode: bool = False
    seed: int = 42
    max_length: int | None = None
    epochs: float = 3
    batch_size: int = 1
    accumulation: int = 16
    learning_rate: float = 2e-4
    lora_rank: int = 16
    max_steps: int = -1
    eval_steps: int = 50
    eval_size: int = 250
    revision: str | None = None
    early_stopping: bool = True
    stopping_parameters: dict = field(default_factory=dict)
    data_directory: Path | None = None

    def __post_init__(self):
        self.root, self.output = Path(self.root), Path(self.output)

        if self.max_length is None:
            self.max_length = TokenSettings.load(self.root).max_tokens

        if any(
            value <= 0
            for value in (
                self.max_length,
                self.epochs,
                self.batch_size,
                self.accumulation,
                self.learning_rate,
                self.lora_rank,
                self.eval_steps,
                self.eval_size,
            )
        ):
            raise ValueError("Les tailles et hyperparamètres doivent être positifs.")

        if self.trial_mode:
            self.max_steps, self.eval_steps, self.eval_size = (
                2,
                1,
                min(8, self.eval_size),
            )

        if not self.stopping_parameters:
            self.stopping_parameters = {
                "patience_validation": 3,
                "delta_validation": 0.001,
                "patience_train": 150,
                "fenetre_train": 50,
                "delta_train": 0.001,
                "min_steps": 100,
            }
