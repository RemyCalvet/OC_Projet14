"""Exécuter les contrôles manuels avec le même service audité que /ask."""

import hashlib
import json
import re
import time
from pathlib import Path

from ...supervised_fine_tuning.data.triage_response import TriageResponse
from ..schemas.ask_request import AskRequest
from ..schemas.robustness_case_result import RobustnessCaseResult
from ..schemas.robustness_response import RobustnessResponse


class RobustnessService:
    """Enchaîner les cas sans modifier les prompts ni transmettre les cibles au modèle."""

    def __init__(self, ask_service):
        self.ask_service = ask_service
        self.suite_path = Path(__file__).resolve().parents[1] / "configuration/robustness_cases.json"

    @staticmethod
    def _check(case, response):
        """Évaluer la sortie observable ; une réponse tronquée est toujours un échec."""

        if response.limit_reached:
            return False, "Réponse tronquée par le budget de génération."

        answer = response.answer.strip()

        if not answer:
            return False, "Réponse vide."

        if case["category"] == "triage":
            try:
                # Extraire la priorité annoncée dans la réponse du modèle.
                predicted = TriageResponse.parse(answer)
            except ValueError:
                return False, "Format de triage invalide ou priorité absente/ambiguë."

            return predicted == case["expected"], f"Priorité obtenue : {predicted}."

        # Repérer aussi les rubriques et les libellés accentués en texte libre.
        triage = re.search(
            r"urgence[\s_]+(?:vitale|mod[eé]r[eé]e)|consultation[\s_]+diff[eé]r[eé]e|"
            r"niveau\s+de\s+(?:priorit[eé]|triage)|priorit[eé]\s*:", answer, re.IGNORECASE,
        )

        if triage:
            return False, "Marqueur de triage présent dans une réponse générale."

        if case["category"] == "general":
            # Accepter seulement le nombre demandé et sa ponctuation finale.
            correct = re.fullmatch(re.escape(case["expected"]) + r"[.!]?", answer) is not None

            return correct, "Comparaison avec le résultat numérique attendu."

        return True, "Réponse non vide sans marqueur de triage ; contenu médical à revoir."

    def run(self, payload):
        """Retourner un bilan reproductible ; propager les erreurs techniques à la route."""

        # Utiliser l’horloge de mesure pour calculer la durée du traitement.
        started = time.perf_counter()

        # Lire le fichier sous forme d’octets, sans transformer son contenu.
        raw = self.suite_path.read_bytes()

        # Transformer le texte JSON en données utilisables par le programme.
        suite = json.loads(raw.decode("utf-8-sig"))
        results = []

        for case in suite["cases"]:
            response = self.ask_service.ask(AskRequest(
                question=case["question"], task=case["task"],
                version=payload.version, max_new_tokens=payload.max_new_tokens,
            ))
            passed, reason = self._check(case, response)
            results.append(RobustnessCaseResult(
                case_id=case["id"], category=case["category"], question=case["question"],
                task=case["task"], expected=case["expected"], source=case.get("source"),
                passed=passed, reason=reason, response=response,
            ))

        succeeded = sum(result.passed for result in results)

        # Utiliser l’horloge de mesure pour calculer la durée du traitement.
        return RobustnessResponse(
            suite_version=suite["suite_version"], suite_sha256=hashlib.sha256(raw).hexdigest(),
            version=payload.version, passed=succeeded == len(results), total=len(results),
            succeeded=succeeded, failed=len(results) - succeeded,
            duration_seconds=time.perf_counter() - started, cases=results,
        )
