"""Fusionner PEFT, y compris les tokens entraînables, avant le service vLLM."""

import argparse
import json
from pathlib import Path

from src.api.configuration.api_settings import ApiSettings
from src.api.inference.model_catalog import ModelCatalog
from src.common.generation.base_model_cache import base_model_cache
from src.common.generation.model_version import ModelVersion
from src.supervised_fine_tuning.data.clinical_corpus import CHAT_TEMPLATE


def export(output, policy):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    settings = ApiSettings.from_environment(use_process_environment=True)
    catalog = ModelCatalog(settings)
    artifact = catalog.resolve(ModelVersion(policy))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = AutoModelForCausalLM.from_pretrained(
        artifact.model_id, revision=artifact.revision, local_files_only=True,
        cache_dir=base_model_cache(settings.root),
        dtype=torch.float32, device_map="cpu")
    if artifact.adapter_directory:
        model = PeftModel.from_pretrained(model, artifact.adapter_directory).merge_and_unload()
    model.to(dtype=torch.bfloat16)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(settings.root / "data/tokenizer/qwen3-base.json"),
        eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(output)
    # La pile d'entraînement Transformers 5 emploie des noms absents de
    # Transformers 4, embarqué dans l'image vLLM fixée pour cette livraison.
    tokenizer_config_path = output / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    tokenizer_config["tokenizer_class"] = "PreTrainedTokenizerFast"
    tokenizer_config.pop("backend", None)
    tokenizer_config_path.write_text(json.dumps(tokenizer_config, indent=2), encoding="utf-8")
    config_path = output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["torch_dtype"] = "bfloat16"
    rope = config.get("rope_parameters", {})
    if rope.get("rope_type", "default") != "default":
        raise ValueError("La conversion de cette configuration RoPE doit être qualifiée.")
    config["rope_theta"] = rope.get("rope_theta", config.get("rope_theta", 1000000))
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    catalog.verify_artifact(artifact)
    (output / "export_manifest.json").write_text(json.dumps({
        "policy": policy, "model": artifact.model_id, "revision": artifact.revision,
        "run_id": artifact.run_id, "source_files": artifact.file_hashes,
        "merge": "PEFT merge_and_unload including trainable token deltas",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy", choices=[v.value for v in ModelVersion], default="sft_dpo")
    args = parser.parse_args()
    export(args.output, args.policy)
