"""Chargement commun des adaptateurs pour les évaluations SFT et DPO."""

import json
from pathlib import Path

from ...common.generation.base_model_cache import base_model_cache
from ..data.clinical_corpus import CORPUS, MODEL
from .generation_evaluation import EvaluationGenerations
from ..training.run_directory import RunDirectory
from ...feature_engineering.base.formatting.prompt_selector import TRIAGE_SYSTEM


class GenerationEvaluationFactory:
    """Réutiliser un Trainer en mémoire ou recharger une expérience sauvegardée.

    En DPO, l'adaptateur SFT est chargé sous le nom ref pour comparer les trois
    états Base/SFT/DPO avec les mêmes scénarios et paramètres de génération.
    """

    @staticmethod
    def _read_manifest(run):
        # Transformer le texte JSON en données utilisables par le programme.
        manifest = json.loads((Path(run) / "manifest.json").read_text(encoding="utf-8"))

        if manifest.get("corpus") != CORPUS or manifest.get("model") != MODEL:
            raise ValueError("Le run doit identifier le corpus clinique et Qwen3 Base.")

        return manifest

    @classmethod
    def from_trainer(cls, trainer, tokenizer, run, *, stage="sft", max_new_tokens=512):
        """Évaluer le modèle déjà chargé avec le système courant, comme l'API."""

        cls._read_manifest(run)

        return EvaluationGenerations(
            trainer.model,
            tokenizer,
            run,
            nom_adapte=stage,
            system_prompt=TRIAGE_SYSTEM.strip(),
            max_new_tokens=max_new_tokens,
        )

    @classmethod
    def from_saved_run(cls, run, *, stage="sft", max_new_tokens=512):
        """Recharger les adaptateurs locaux ; les poids Base suivent la révision du run."""

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if stage not in ("sft", "dpo"):
            raise ValueError("Choisir sft ou dpo.")

        run = Path(run)
        manifest = cls._read_manifest(run)
        adapter = run / "LORA"

        if not (adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Adaptateur exporté introuvable : {adapter}")

        root = Path(__file__).resolve().parents[3]
        reference = (RunDirectory.sft_reference(manifest, root) / "LORA"
                     if stage == "dpo" else None)

        if reference is not None and not (reference / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Adaptateur SFT de référence introuvable : {reference}"
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        precision = torch.float32

        if device == "cuda":
            precision = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )

        tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            manifest["model"],
            revision=manifest["revision"],
            cache_dir=base_model_cache(root),
            local_files_only=True,
            dtype=precision,
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, adapter, is_trainable=False).to(device)

        if reference is not None:
            # Charger l’adaptateur qui contient les ajustements appris à l’entraînement.
            model.load_adapter(reference, adapter_name="ref", is_trainable=False)

            # Activer l’adaptateur demandé pour les prochains calculs.
            model.set_adapter("default")

        return EvaluationGenerations(
            model,
            tokenizer,
            run,
            nom_adapte=stage,
            system_prompt=TRIAGE_SYSTEM.strip(),
            max_new_tokens=max_new_tokens,
        )
