---
base_model: Qwen/Qwen3-1.7B-Base
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen3-1.7B-Base
- lora
- sft
- transformers
- trl
---

# Modèle de triage médical — SFT

Adaptateur LoRA de Qwen3-1.7B-Base entraîné sur trois tâches : triage, analyse clinique et question médicale.

Ce modèle fait partie du prototype OC_Projet14. Il est destiné à l’expérimentation et à la comparaison des réponses Base, SFT et SFT+DPO. Son utilisation pour orienter des patients nécessite une évaluation clinique indépendante et une supervision humaine.

## Modèle et provenance

| Élément | Valeur |
| --- | --- |
| Modèle de base | `Qwen/Qwen3-1.7B-Base` |
| Révision du modèle de base | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| Run | `20261127T112507627638Z` |
| Format | Adaptateur PEFT LoRA et tokenizer ; poids de base à fournir séparément |
| Rang / alpha / dropout LoRA | 16 / 32 / 0.05 |
| Couches adaptées | Projections d’attention `q_proj`, `k_proj`, `v_proj`, `o_proj` et MLP `gate_proj`, `up_proj`, `down_proj` |
| Tokens de dialogue adaptés | `<|im_start|>` (151644) et `<|im_end|>` (151645), avec partage entrée/sortie |

La configuration complète est dans le [manifeste du run](../manifest.json) et [adapter_config.json](adapter_config.json).

## Données

Le SFT utilise MediQAl et FrenchMedMCQA en français, ainsi que MedQuAD en anglais. La présence des deux langues ne correspond pas à des traductions alignées. Les cibles de triage sont préparées avec des annotations FRENCH assistées par IA. Les 4 676 conversations sélectionnées portent encore le statut `ia` ; leur revue humaine reste à effectuer.

| Partition | Conversations |
| --- | ---: |
| Entraînement | 3 741 |
| Validation disponible | 469 |
| Test | 466 |

Le corpus contient 3 426 triages, 625 analyses cliniques et 625 questions médicales. Presidio masque les identifiants détectés avant export ; des identifiants résiduels restent possibles. Le [rapport de sélection](../../../dataset/sft/selection_sft.json) décrit les quotas et les contrôles.

## Entraînement

| Paramètre | Valeur |
| --- | --- |
| Taux d’apprentissage | `0.0002` |
| Batch par appareil | 1 |
| Accumulation de gradients | 16 |
| Précision | BF16 |
| Graine | 42 |
| Longueur maximale | 4 096 tokens par conversation |
| Supervision | Réponses assistant et fin de tour ; `assistant_only_loss=True` |
| Packing | Désactivé |
| Époques prévues | 3 |
| Arrêt / checkpoint retenu | Étape 600 / checkpoint 450 |

Le meilleur checkpoint est sélectionné sur la loss de validation. Les mesures de validation portent sur 411 conversations parmi les 469 disponibles, avec leurs indices enregistrés dans le manifeste.

## Résultats

| Mesure | Base | SFT |
| --- | ---: | ---: |
| Loss de validation, 411 conversations | 2,4363 | 1,1139 |
| Loss de test, 466 conversations | 2,5054 | 1,1348 |
| Perplexité de test | 12,2487 | 3,1105 |
| Exactitude des tokens de test | 59,11 % | 73,28 % |

Source : [comparaison avec la baseline](../comparaison_baseline.json). Ces mesures évaluent la prédiction des réponses de référence, et non la proportion de patients correctement orientés. La revue médicale des générations exploratoires reste incomplète.

## Chargement

Depuis la racine du dépôt, dans l’environnement verrouillé du projet :

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

adapter_path = "livrables/v1.0.0/models/clinical_triage_sft/LORA"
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

## Environnement enregistré

torch 2.11.0+cu128, transformers 5.22.2, trl 1.17.1, peft 0.21.2, datasets 5.2.0, accelerate 1.15.0.
