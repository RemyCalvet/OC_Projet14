"""Génération du test réservé avec protocole commun et revue humaine obligatoire."""

import hashlib
import json
from pathlib import Path

from ..data.clinical_corpus import ClinicalData
from ..data.project_corpus import ProjectCorpus
from ...common.generation.model_version import ModelVersion
from ...feature_engineering.base.formatting.prompt_selector import TRIAGE_SYSTEM
from .evaluation_lineage import EvaluationLineage
from ..data.triage_response import TriageResponse


class FinalTriageEvaluation:
    """Écrire les réponses intégrales ; ne jamais attribuer les notes humaines."""

    @staticmethod
    def run(root, directory, output, backend, *, max_length=2048, max_new_tokens=512):
        """Vérifier le jeu réservé, figer le protocole puis exporter les générations pour leur revue humaine."""

        input_limit = getattr(getattr(backend, "settings", None), "max_input_tokens", None)

        if type(input_limit) is not int or input_limit != max_length:
            raise ValueError(
                "La limite max_input_tokens du backend doit correspondre à max_length "
                "avant l'évaluation finale."
            )

        # Préparer les conversations et vérifier leur répartition pour l’entraînement SFT.
        _, preparation = ProjectCorpus.prepare_sft(root, directory, max_length=max_length)
        output = Path(output)

        if output.exists():
            raise FileExistsError("Choisir un nouveau dossier d'évaluation.")

        # Lire les cas enregistrés au format JSONL.
        cases = [r for r in ClinicalData.read_jsonl(Path(directory) / "sft.jsonl")
                 if r["split"] == "test" and r["task"] == "triage"]

        if not cases:
            raise ValueError("Aucun cas de triage test vérifié.")

        artifacts = EvaluationLineage.freeze(root, backend, preparation)
        protocol = {"system_prompt": TRIAGE_SYSTEM.strip(), "max_new_tokens": max_new_tokens,
                    "max_input_tokens": input_limit, "generation": "déterministe, backend commun",
                    "sources": preparation["fichiers"], "annotations_sha256": preparation["annotations_sha256"],
                    "artifacts": artifacts}

        # Calculer une empreinte pour identifier ce contenu.
        protocol["cases"] = [
            {"case_id": hashlib.sha256(json.dumps(case["identity"], sort_keys=True).encode()).hexdigest(),
             "expected": case["niveau_urgence"]} for case in cases
        ]
        digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

        # Créer le dossier de sortie s’il n’existe pas encore.
        output.mkdir(parents=True)

        # Enregistrer le texte dans le fichier de sortie.
        (output / "protocole.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

        with (output / "revue.jsonl").open("w", encoding="utf-8") as stream:
            for case in cases:
                # Calculer une empreinte pour identifier ce contenu.
                case_id = hashlib.sha256(json.dumps(case["identity"], sort_keys=True).encode()).hexdigest()

                for version in ModelVersion:
                    result = backend.generate(case["user"], version, max_new_tokens)
                    expected_artifact = artifacts[version.value]

                    if result.artifact.version != version or result.artifact.model_id != expected_artifact["model_id"] or result.artifact.revision != expected_artifact["revision"] or result.artifact.run_id != expected_artifact["run_id"]:
                        raise ValueError("La génération ne correspond pas à l'artefact figé dans le protocole.")

                    try:
                        # Extraire la priorité annoncée dans la réponse du modèle.
                        predicted = TriageResponse.parse(result.generation.answer)
                        valid_format = True
                    except ValueError:
                        predicted = None
                        valid_format = False

                    row = {"case_id": case_id, "group_id": case["group_id"], "split": "test", "statut": "ia",
                           "version": version.value, "expected": case["niveau_urgence"],
                           "predicted": predicted, "format_classable_valide": valid_format, "protocol_sha256": digest,
                           "user": case["user"], "answer": result.generation.answer,
                           "limit_reached": result.generation.limit_reached, "run_id": result.artifact.run_id,
                           "revision": result.artifact.revision}
                    captured = result.generation.inference_input
                    row['inference_input'] = captured if isinstance(captured, dict) else None
                    row.update({field: None for field in ("justification_correcte", "ton_adapte", "precisions_pertinentes", "incertitude_exprimee", "faits_inventes")})

                    # Convertir les données en texte JSON pour les conserver ou les transmettre.
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()

        return {"cas": len(cases), "generations": len(cases) * len(ModelVersion), "revue": str(output / "revue.jsonl")}
