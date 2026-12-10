"""Paramètres de poursuite DPO d'un adaptateur SFT existant."""

from dataclasses import dataclass
from pathlib import Path



@dataclass
class DpoSettings:
    """Rendre explicites les sources, la destination et les hyperparamètres DPO."""

    root: Path
    sft_run: Path
    output: Path
    trial_mode: bool = False
    seed: int = 42
    max_length: int | None = None
    beta: float = 0.1
    learning_rate: float = 5e-6
    epochs: float = 1
    accumulation: int = 16
    data_directory: Path | None = None
    batch_size: int = 1

    def __post_init__(self):
        if self.sft_run is None:
            raise ValueError(
                "Renseigner le dossier SFT contenant manifest.json et LORA/."
            )

        self.root, self.sft_run, self.output = (
            Path(self.root),
            Path(self.sft_run),
            Path(self.output),
        )

        if self.max_length is not None and self.max_length <= 0:
            raise ValueError("max_length doit être positif ou None.")

        if self.data_directory is not None:
            self.data_directory = Path(self.data_directory)

        if any(
            value <= 0
            for value in (

                self.beta,
                self.learning_rate,
                self.epochs,
                self.accumulation,
                self.batch_size,
            )
        ):
            raise ValueError(
                "Les tailles et hyperparamètres DPO doivent être positifs."
            )
