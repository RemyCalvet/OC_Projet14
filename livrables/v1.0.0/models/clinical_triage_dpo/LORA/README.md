---
base_model: Qwen/Qwen3-1.7B-Base
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen3-1.7B-Base
- dpo
- lora
- transformers
- trl
---

# Modèle de triage médical — SFT+DPO

Adaptateur LoRA obtenu en poursuivant le SFT médical par DPO sur les préférences UltraMedical-Preference. Il contient la politique SFT+DPO complète et se charge directement sur le modèle Base, sans ajouter l’adaptateur SFT séparément.

Ce modèle fait partie du prototype OC_Projet14. Il est destiné à l’expérimentation et à la comparaison des réponses Base, SFT et SFT+DPO. Son utilisation pour orienter des patients nécessite une évaluation clinique indépendante et une supervision humaine.

## Modèle et provenance

| Élément | Valeur |
| --- | --- |
| Modèle de base | `Qwen/Qwen3-1.7B-Base` |
| Révision du modèle de base | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| Run | `20261128T190222133996Z` |
| Format | Adaptateur PEFT LoRA et tokenizer ; poids de base à fournir séparément |
| Rang / alpha / dropout LoRA | 16 / 32 / 0.05 |
| Couches adaptées | Projections d’attention `q_proj`, `k_proj`, `v_proj`, `o_proj` et MLP `gate_proj`, `up_proj`, `down_proj` |
| Tokens de dialogue adaptés | `<|im_start|>` (151644) et `<|im_end|>` (151645), avec partage entrée/sortie |
| Run SFT parent | `20261127T112507627638Z` |

La configuration complète est dans le [manifeste du run](../manifest.json) et [adapter_config.json](adapter_config.json).

## Données

Le DPO utilise les paires anglaises originales d’UltraMedical-Preference, sans traduction ni réannotation clinique. Les messages sont désidentifiés avec Presidio. Une préférence `chosen` n’atteste pas une validation par un expert du triage.

| Partition de cette livraison | Paires |
| --- | ---: |
| Entraînement | 109 353 |
| Validation | 2 232 |
| Test réservé | 777 |

Ces effectifs sont ceux du run du 28 novembre 2026 et du [rapport de préparation livré](../../../dataset/dpo/preparation_dpo.json). Les exports locaux préparés le 6 décembre ont des effectifs différents et n’ont pas servi à ce run. Le modèle hérite aussi des limites des données SFT de son parent, notamment des annotations de triage encore au statut `ia`.

## Entraînement

| Paramètre | Valeur |
| --- | --- |
| Taux d’apprentissage | `5e-06` |
| Batch par appareil | 2 |
| Accumulation de gradients | 8 |
| Précision | BF16 |
| Graine | 42 |
| Objectif DPO | Loss `sigmoid`, `beta=0.1` |
| Époques prévues | 1 |
| Longueur maximale | `None` dans la configuration du run |
| Référence | SFT parent figé |
| Checkpoint retenu | 6835 |

L’absence de plafond configuré ne dispense pas de vérifier les limites de contexte et de mémoire à l’exécution.

## Résultats

| Mesure de validation | Valeur |
| --- | ---: |
| Loss DPO | 0,3905 |
| Exactitude de préférence | 83,11 % |
| Marge moyenne de récompense | 1,9177 |

Source : [résultats de validation](../validation_results.json). L’exactitude de préférence mesure l’ordre des récompenses implicites entre les réponses préférées et rejetées. Elle ne représente pas un taux de réussite clinique. Aucun résultat de triage indépendant n’est fourni avec cet adaptateur ; sa supériorité clinique sur SFT reste à établir.

## Chargement

Depuis la racine du dépôt, dans l’environnement verrouillé du projet :

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

adapter_path = "livrables/v1.0.0/models/clinical_triage_dpo/LORA"
tokenizer = PreTrainedTokenizerFast.from_pretrained(adapter_path)
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B-Base",
    revision="ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
)
model = PeftModel.from_pretrained(base, adapter_path)
model.eval()
```

Pour générer, utiliser le template du tokenizer et les prompts de tâche du projet. Pour vLLM, fusionner l’adaptateur avec le modèle Base en suivant le [guide de livraison](../../../../documents/GuideLivraison.md) ; les poids LoRA seuls ne suffisent pas à reprendre les deltas des tokens de dialogue.

## Limites et conditions d’utilisation

Les réponses peuvent contenir des faits inventés, des justifications stéréotypées ou une priorité incorrecte. Les performances par classe, les erreurs critiques et les biais restent à évaluer avec des cliniciens. Le modèle ne doit pas servir seul à une décision de triage ou à une prescription.

Les conditions du modèle de base et des corpus sources restent applicables. Aucune licence propre à cet adaptateur n’est indiquée dans les fichiers de livraison. Les auteurs, le financement et une adresse de contact ne sont pas renseignés dans le manifeste. La consommation électrique et les émissions carbone n’ont pas été mesurées dans les résultats disponibles.

Les détails d’évaluation sont présentés dans le [rapport technique](../../../../documents/RapportTechnique.md).

## Format PEFT

L’adaptateur a été exporté avec PEFT 0.21.2, selon `adapter_config.json`. Utiliser l’environnement verrouillé du dépôt pour le chargement.
