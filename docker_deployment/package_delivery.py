"""Créer une livraison immuable de données JSONL compressées et d'adaptateurs."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    # Shards de 10 000 lignes pour rester sous la limite GitHub par fichier.
    for family, prefix in (("sft_stratifie", "sft"), ("dpo", "dpo")):
        for split in ("train", "validation", "test"):
            source = ROOT / "data/processed_training" / family / f"{prefix}_{split}.jsonl"
            destination = output / "dataset" / prefix
            destination.mkdir(parents=True, exist_ok=True)
            count = 0
            handle = None
            try:
                with source.open("rb") as stream:
                    for line in stream:
                        json.loads(line)
                        if count % 10000 == 0:
                            if handle:
                                handle.close()
                            target = destination / f"{split}-{count // 10000:04d}.jsonl.gz"
                            handle = gzip.GzipFile(filename=str(target), mode="wb", mtime=0)
                        handle.write(line)
                        count += 1
            finally:
                if handle:
                    handle.close()
            counts[f"{prefix}/{split}"] = count
        names = ("selection_sft.json", "bilan_dataset_cible.json") if prefix == "sft" else ("preparation_dpo.json",)
        for name in names:
            shutil.copyfile(ROOT / "data/processed_training" / family / name, destination / name)
    for family in ("clinical_triage_sft", "clinical_triage_dpo"):
        source = ROOT / "runs" / family / "current"
        destination = output / "models" / family
        shutil.copytree(source / "LORA", destination / "LORA")
        for name in ("manifest.json", "bilan.json", "validation_results.json", "comparaison_baseline.json"):
            if (source / name).is_file():
                shutil.copyfile(source / name, destination / name)
    shutil.copytree(ROOT / "data/tokenizer", output / "tokenizer")
    manifest = {"format_version": 1, "counts": counts, "files": {}}
    for path in sorted(output.rglob("*")):
        if path.is_file():
            if path.stat().st_size >= 100_000_000:
                raise ValueError(f"Fichier trop volumineux pour GitHub : {path.name}")
            manifest["files"][path.relative_to(output).as_posix()] = {
                "sha256": fingerprint(path), "bytes": path.stat().st_size}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "counts": counts, "files": len(manifest["files"])}))


def verify(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for name, metadata in manifest["files"].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or fingerprint(path) != metadata["sha256"]:
            raise ValueError(f"Empreinte invalide : {name}")
    print("Livraison vérifiée :", len(manifest["files"]), "fichiers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["package", "verify"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    (package if args.action == "package" else verify)(args.output)
