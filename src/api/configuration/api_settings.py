"""Paramètres locaux lus dans .env et paramètres fournis au conteneur Docker."""

import os
import shlex
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ApiSettings:
    """Ne télécharger aucun poids par défaut ; choisir CPU ou CUDA à la demande."""

    root: Path
    sft_run: Path | None = None
    dpo_run: Path | None = None
    device: str = "auto"
    local_files_only: bool = True
    max_input_tokens: int = 2048
    audit_path: Path | None = None
    audit_token: str | None = None
    audit_content_key: str | None = None
    application_revision: str = "local"
    port: int = 8000
    backend: str = "transformers"
    vllm_url: str = "http://vllm:8000/v1"
    vllm_policy: str = "sft_dpo"
    vllm_max_model_len: int = 8192

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).resolve())
        object.__setattr__(self, "audit_path", self.root / (self.audit_path or "data/audit/events.sqlite3"))

        for name in ("sft_run", "dpo_run"):
            value = getattr(self, name)

            if value is not None:
                path = Path(value).expanduser()
                object.__setattr__(self, name, (self.root / path).resolve())

        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("API_DEVICE doit valoir auto, cpu ou cuda.")

        if self.backend not in {"transformers", "vllm"}:
            raise ValueError("API_BACKEND doit valoir transformers ou vllm.")
        if self.vllm_policy not in {"baseline", "sft", "sft_dpo"}:
            raise ValueError("API_VLLM_POLICY invalide.")
        if self.vllm_max_model_len < 1:
            raise ValueError("API_VLLM_MAX_MODEL_LEN doit être positif.")

        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("API_PORT doit être un entier entre 1 et 65535.")

        if type(self.max_input_tokens) is not int or self.max_input_tokens < 1:
            raise ValueError("API_MAX_INPUT_TOKENS doit être un entier positif.")

    @classmethod
    def from_environment(cls, *, env_path=None, use_process_environment=False):
        """Lire uniquement .env en local ; Docker fournit explicitement son environnement."""

        root = Path(__file__).resolve().parents[3]
        values = (dict(os.environ) if use_process_environment else
                  cls._read_dotenv(Path(env_path) if env_path is not None else root / ".env"))
        local = values.get("API_LOCAL_FILES_ONLY", "true").casefold()

        if local not in {"true", "false", "1", "0"}:
            raise ValueError("API_LOCAL_FILES_ONLY doit valoir true ou false.")

        return cls(
            root=root,
            backend=values.get("API_BACKEND", "transformers"),
            vllm_url=values.get("API_VLLM_URL", "http://vllm:8000/v1"),
            vllm_policy=values.get("API_VLLM_POLICY", "sft_dpo"),
            vllm_max_model_len=int(values.get("API_VLLM_MAX_MODEL_LEN", "8192")),
            port=int(values.get("API_PORT", "8000")),
            sft_run=values.get("API_SFT_RUN") or None,
            dpo_run=values.get("API_DPO_RUN") or None,
            device=values.get("API_DEVICE", "auto").casefold(),
            local_files_only=local in {"true", "1"},
            max_input_tokens=int(values.get("API_MAX_INPUT_TOKENS", "2048")),
            audit_path=Path(values["API_AUDIT_PATH"]) if values.get("API_AUDIT_PATH") else None,
            audit_token=values.get("API_AUDIT_TOKEN"),
            audit_content_key=values.get("API_AUDIT_CONTENT_KEY"),
            application_revision=values.get("API_APPLICATION_REVISION", "local"),
        )

    @staticmethod
    def _read_dotenv(path):
        """Lire les paramètres API littéralement, sans modifier l'environnement."""

        values = {}

        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                key, separator, raw = line.strip().removeprefix("export ").partition("=")
                key = key.strip()

                if not separator or not key.startswith("API_"):
                    continue

                try:
                    tokens = shlex.split(raw, comments=True)
                except ValueError:
                    raise ValueError(f"{key} : valeur .env invalide.") from None

                if len(tokens) > 1:
                    raise ValueError(f"{key} : valeur .env invalide.")

                values[key] = tokens[0] if tokens else ""

        return values
