"""Tester le service HTTP et chaque politique après démarrage du conteneur."""

import json
import urllib.request
import os

from src.common.generation.model_version import ModelVersion


class DeploymentSmokeTest:
    """Vérifier une inférence courte sans écrire de question ou réponse médicale dans les logs."""

    @staticmethod
    def run() -> None:
        """Appeler les trois versions puis revenir à Base pour vérifier la désactivation de LoRA."""

        versions = ([ModelVersion(os.environ.get("API_VLLM_POLICY", "sft_dpo"))]
                    if os.environ.get("API_BACKEND") == "vllm" else [*ModelVersion, ModelVersion.BASELINE])
        for version in versions:
            # Convertir les données en texte JSON pour les conserver ou les transmettre.
            body = json.dumps(
                {"question": "Bonjour.", "version": version.value, "max_new_tokens": 8}
            ).encode("utf-8")

            # Préparer la requête HTTP à envoyer au service.
            request = urllib.request.Request(
                "http://127.0.0.1:8000/ask",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            # Envoyer la requête HTTP et lire la réponse du service.
            with urllib.request.urlopen(request, timeout=180) as response:
                # Lire les données JSON du fichier ouvert.
                result = json.load(response)

            if (
                result["version"] != version.value
                or not 1 <= result["generated_tokens"] <= 8
            ):
                raise ValueError(
                    f"Réponse d'inférence incohérente pour {version.value}."
                )

            print(
                f"HTTP /ask vérifié : {version.value}, tokens={result['generated_tokens']}"
            )


if __name__ == "__main__":
    DeploymentSmokeTest.run()
