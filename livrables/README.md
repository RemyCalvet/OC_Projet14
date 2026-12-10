# Livraison

La version `v1.0.0` contient les données préparées et les adaptateurs
entraînés, sans checkpoints intermédiaires. Taille totale : environ
338 Mo. Les fichiers sont suivis par Git directement, sans dépendance à Git LFS.
Chaque fichier reste sous 100 Mo. Ne pas modifier une version publiée : créer
un nouveau répertoire pour la version suivante.

Les fiches des modèles SFT et SFT+DPO ont été complétées le 9 décembre 2026 à
partir des fichiers de cette livraison. Seules ces deux fiches et leurs entrées
dans le manifeste ont changé ; les données, poids et résultats sont inchangés.

## Données

| Corpus | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| SFT | 3 741 | 469 | 466 |
| DPO | 109 353 | 2 232 | 777 |

Les fichiers `dataset/sft/*.jsonl.gz` contiennent des conversations `messages`.
Les fichiers `dataset/dpo/*.jsonl.gz` contiennent les préférences conversationnelles
`prompt`, `chosen`, `rejected`. Le train DPO est réparti en fragments de 10 000
lignes maximum. La compression ne modifie ni les lignes ni les partitions.

Chargement avec Hugging Face Datasets depuis la racine du dépôt :

```python
from datasets import load_dataset

sft = load_dataset("json", data_files={
    split: f"livrables/v1.0.0/dataset/sft/{split}-*.jsonl.gz"
    for split in ("train", "validation", "test")
})
dpo = load_dataset("json", data_files={
    split: f"livrables/v1.0.0/dataset/dpo/{split}-*.jsonl.gz"
    for split in ("train", "validation", "test")
})
```

Sources SFT : MediQAl et FrenchMedMCQA (français), MedQuAD (anglais).
Source DPO : UltraMedical-Preference (anglais, sans traduction).
« Bilingue » décrit la présence des deux langues, pas des traductions alignées
ni une répartition équilibrée. Les rapports de préparation sont joints.
Les annotations de triage assistées par IA ne constituent pas une validation
clinique humaine. Cette livraison reproduit les partitions utilisées à l'entraînement.
Les droits et conditions des corpus sources restent applicables ; cette
livraison n'attribue pas une nouvelle licence globale aux données.

## Modèles

`models/clinical_triage_sft/LORA` contient le SFT ;
`models/clinical_triage_dpo/LORA` contient la politique complète SFT+DPO.
Les manifestes identifient le modèle de base, sa révision et le run parent.
Le modèle de base Qwen3-1.7B-Base doit être préparé sous `data/baseModel`
comme indiqué dans le [README du projet](../README.md).

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B-Base", revision="ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
    cache_dir="data/baseModel/hub", local_files_only=True)
model = PeftModel.from_pretrained(base,
    "livrables/v1.0.0/models/clinical_triage_dpo/LORA")
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "livrables/v1.0.0/models/clinical_triage_dpo/LORA")
```

Utiliser l'environnement verrouillé du projet. Les adaptateurs incluent aussi
des deltas de tokens entraînables : pour vLLM, utiliser l'export fusionné décrit
dans le [guide de livraison](documents/GuideLivraison.md).

## Intégrité

```powershell
uv run python -m docker_deployment.package_delivery verify --output livrables/v1.0.0
```

`v1.0.0/manifest.json` contient les empreintes SHA-256 et les tailles. Pour
régénérer une nouvelle version depuis les artefacts locaux :

```powershell
uv run python -m docker_deployment.package_delivery package --output livrables/v1.0.1
```
