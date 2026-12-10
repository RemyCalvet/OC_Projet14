"""Vérification des fins de réponse, sans chargement des poids du modèle."""

import json
import re
from collections import Counter
from pathlib import Path

from ...common.files.file_fingerprint import FileFingerprint
from ...feature_engineering.base.formatting.prompt_selector import PromptSelector
from ..data.conversation_data import ConversationData


class SftTerminationAudit:
    """Auditer les masques natifs et les labels effectivement consommés par TRL."""

    @staticmethod
    def audit_token_adapter(model, tokenizer):
        """Refuser un EOS gelé ou des mises à jour distinctes en entrée et sortie."""

        expected = tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
        embedding = getattr(model.get_input_embeddings(), "token_adapter", None)
        output = getattr(model.get_output_embeddings(), "token_adapter", None)

        if embedding is None or output is None:
            raise ValueError("Les tokens ChatML doivent être entraînables en entrée et en sortie.")

        if embedding.token_indices.get("default") != expected:
            raise ValueError("L'adaptateur doit entraîner les deux tokens ChatML.")

        delta = embedding.trainable_tokens_delta["default"]

        if not delta.requires_grad or delta is not output.trainable_tokens_delta["default"]:
            raise ValueError("Embeddings et tête doivent partager les mêmes tokens entraînables.")

        if embedding.base_layer.weight.requires_grad or output.base_layer.weight.requires_grad:
            raise ValueError("Les matrices de base doivent rester gelées.")

        return {"ids": expected, "parametres": delta.numel(),
                "entree_sortie_partagees": True, "poids_base_geles": True}

    @staticmethod
    def audit_labels(dataset, tokenizer, collator):
        """Contrôler les vrais labels TRL et un batch paddé, sans inférence."""

        count = 0
        examples = []

        for row in dataset:
            ids, labels = row["input_ids"], row["labels"]
            decoded = tokenizer.decode(ids, skip_special_tokens=False)
            messages = [{"role": role, "content": content} for role, content in re.findall(
                r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>\n", decoded, re.DOTALL
            )]

            # Vérifier que seules les réponses attendues servent au calcul de la perte.
            enc = ConversationData.validate_assistant_mask(messages, tokenizer, len(ids))
            expected = [t if m else -100 for t, m in zip(enc["input_ids"], enc["assistant_masks"])]

            if enc["input_ids"] != ids or expected != labels:
                raise ValueError("Labels TRL différents des réponses et EOS attendus.")

            # Le dernier token peut être le saut de ligne après la fin du tour.
            eos_positions = [i for i, t in enumerate(ids) if t == tokenizer.eos_token_id]

            if not eos_positions or labels[eos_positions[-1]] != tokenizer.eos_token_id:
                raise ValueError("EOS final absent des labels TRL (troncature ou masque).")

            targets = [t for t in labels if t != -100]

            if not targets or targets[-1] != tokenizer.eos_token_id:
                raise ValueError("La dernière cible TRL doit être EOS.")

            if any(t != -100 and t != ids[i] for i, t in enumerate(labels)):
                raise ValueError("Labels TRL désalignés.")

            count += 1

            if len(examples) < 2:
                examples.append({"input_ids": ids, "labels": labels})

        if not count:
            raise ValueError("Dataset TRL vide.")

        batch = collator(examples)

        for i, row in enumerate(examples):
            size = len(row["labels"])

            if batch["labels"][i, :size].tolist() != row["labels"]:
                raise ValueError("Le collator modifie les labels supervisés.")

            if any(t != -100 for t in batch["labels"][i, size:].tolist()):
                raise ValueError("Padding supervisé par le collator.")

        return {"conversations": count, "eos_final_supervise": count, "batch_verifie": len(examples)}

    @staticmethod
    def audit_saved_run(run):
        """Reconstituer les masques natifs sur tout le corpus du run exporté.

        Les labels TRL historiques n'étant pas exportés, ce contrôle ne les atteste pas.
        """

        from transformers import AutoTokenizer

        run = Path(run)

        # Transformer le texte JSON en données utilisables par le programme.
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(run / "LORA", local_files_only=True)
        adapter = json.loads((run / "LORA/adapter_config.json").read_text(encoding="utf-8"))
        template = run / "chat_template.jinja"

        if FileFingerprint.compute_sha256(template) != manifest["template_sha256"]:
            raise ValueError("Template du run modifié.")

        if tokenizer.chat_template != template.read_text(encoding="utf-8"):
            raise ValueError("Templates export et entraînement différents.")

        if tokenizer.eos_token != "<|im_end|>" or tokenizer.eos_token_id == tokenizer.pad_token_id:
            raise ValueError("EOS de dialogue ou padding incohérent.")

        counts = Counter()

        for name, meta in manifest["fichiers"].items():
            path = Path(meta["path"])

            if FileFingerprint.compute_sha256(path) != meta["sha256"]:
                raise ValueError(f"Corpus modifié : {path}")

            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    # Transformer le texte JSON en données utilisables par le programme.
                    row = json.loads(line)

                    if "messages" in row:
                        messages = row["messages"]
                    else:
                        # Choisir les consignes correspondant à la tâche demandée.
                        system = (PromptSelector.for_task(row["task"]).strip()
                                  if "task" in row else manifest["preparation"]["system_prompt"])
                        messages = [
                            {"role": "system", "content": system},
                            {"role": "user", "content": row.get("user", row.get("user_turn")).strip()},
                            {"role": "assistant", "content": row.get("answer", row.get("completion")).strip()},
                        ]

                    try:
                        # Vérifier que seules les réponses attendues servent au calcul de la perte.
                        ConversationData.validate_assistant_mask(
                            messages, tokenizer, manifest["sft_config"]["max_length"]
                        )
                    except ValueError as exc:
                        raise ValueError(f"{path.name}, ligne {number}, tâche {row.get('task')} : {exc}") from exc

                    counts[row.get("split", name)] += 1

        return {"eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
                "tokens_entrainables_configures": adapter.get("trainable_token_indices"),
                "partage_demande": adapter.get("ensure_weight_tying", False),
                "conversations_verifiees": dict(counts), "template_identique": True,
                "prefixe_generation_identique": True,
                "labels_trl_historiques": "non sauvegardés ; voir audit à la création du Trainer"}
