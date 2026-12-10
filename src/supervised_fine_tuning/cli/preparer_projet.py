"""Brouillons de revue et vérification du corpus cible, sans entraînement."""

import argparse
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..data.clinical_corpus import ClinicalData
from ..data.project_corpus import ProjectCorpus
from ..data.review_packet import ReviewPacket
from ..data.source_provenance import SourceProvenance
from ...feature_engineering.base.processing.target_dataset_pipeline import TargetDatasetPipeline
from ..configuration.sft_dataset_plan import SftDatasetPlan
from ..configuration.token_settings import TokenSettings
from ..evaluation.triage_metrics import TriageMetrics
from ...feature_engineering.annotations.annotation_repository import AnnotationRepository
from ...feature_engineering.privacy.privacy_preparation import PrivacyPreparation


class PreparerProjetCli:
    """Les brouillons restent ia jusqu'à une revue explicite de leur contenu."""

    @staticmethod
    def parse_arguments(argv=None):
        """Lire les paramètres communs sans parcourir les données ni créer de sortie."""

        # Définir les paramètres que l’utilisateur peut fournir en ligne de commande.
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("command", choices=("build-sft", "draft", "select-sft", "validate", "score", "redact", "generate"))
        parser.add_argument("--input", type=Path, help="Vivier relu pour build-sft ; entrée requise pour les autres commandes")
        parser.add_argument("--output", type=Path, help="Nouvelle sortie ; automatique pour build-sft")
        parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
        parser.add_argument("--max-length", type=int, default=TokenSettings.load(Path(__file__).resolve().parents[3]).max_tokens)
        parser.add_argument("--language", choices=("fr", "en"), default="fr")
        parser.add_argument("--presidio-config", type=Path)
        parser.add_argument("--max-new-tokens", type=int, default=512)
        parser.add_argument("--plan", type=Path, help="Plan de sélection SFT ; sinon configuration/sft_dataset.toml")

        # Lire les paramètres donnés au lancement du programme.
        args = parser.parse_args(argv)

        if args.command != "build-sft" and (args.input is None or args.output is None):
            parser.error("--input et --output sont requis pour cette commande")

        if args.output is None:
            name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
            args.output = args.root / "data/processed_training" / ("preparation_" + name)

        return args

    @classmethod
    def run(cls, argv=None):
        """Diriger une commande vers son traitement, en protégeant les sorties existantes."""

        args = cls.parse_arguments(argv)

        if args.output.exists():
            raise FileExistsError("Choisir une nouvelle sortie pour conserver les revues.")

        handlers = {
            "generate": cls._generate,
            "redact": cls._redact,
            "draft": cls._draft,
            "validate": cls._validate,
            "score": cls._score,
            "select-sft": cls._select_sft,
            "build-sft": cls._build_sft,
        }

        return handlers[args.command](args)

    @classmethod
    def _build_sft(cls, args):
        """Relier les sources annotées aux brouillons, ou finaliser un vivier déjà relu."""

        reviewed = args.root / "data/reviewed_training/candidats_sft.jsonl"

        if args.input is None and reviewed.is_file():
            args.input = reviewed

        if args.input is not None:
            print(f"Sélection SFT depuis le vivier relu : {args.input}", flush=True)

            return cls._select_sft(args)

        return TargetDatasetPipeline(args.root, SftDatasetPlan.load(args.plan)).build_drafts(args.output)

    @staticmethod
    def _select_sft(args):
        """Sélectionner exactement les quotas et publier le jeu seulement après validation."""

        return TargetDatasetPipeline(args.root, SftDatasetPlan.load(args.plan)).select_reviewed(
            args.input, args.output, max_length=args.max_length)

    @staticmethod
    def _generate(args):
        """Assembler le moteur commun au niveau CLI et toujours libérer ses ressources."""

        # Seule cette commande a besoin du moteur d'inférence de l'application.
        from ..evaluation.final_triage_evaluation import FinalTriageEvaluation
        from ...api.configuration.api_settings import ApiSettings
        from ...api.inference.local_qwen_backend import LocalQwenBackend

        # Remplacer le fichier cible par le fichier préparé.
        settings = replace(ApiSettings.from_environment(), root=args.root, max_input_tokens=args.max_length)
        backend = LocalQwenBackend(settings)

        try:
            return FinalTriageEvaluation.run(
                args.root, args.input, args.output, backend,
                max_length=args.max_length, max_new_tokens=args.max_new_tokens,
            )
        finally:
            backend.close()

    @staticmethod
    def _redact(args):
        """Désidentifier les textes avec la configuration centrale avant une nouvelle revue."""

        if args.presidio_config is not None and args.presidio_config.resolve() != (args.root / PrivacyPreparation.CONFIG).resolve():
            raise ValueError("Utiliser la configuration centrale du projet pour toutes les étapes Presidio.")

        # Préparer la désidentification à partir de la configuration du projet.
        privacy = PrivacyPreparation.from_root(args.root)

        # Masquer les données personnelles avant de conserver ou d’utiliser le texte.
        redacted = [privacy.redact(row, language=args.language) for row in ClinicalData.read_jsonl(args.input)]

        # Créer le dossier de sortie s’il n’existe pas encore.
        args.output.parent.mkdir(parents=True, exist_ok=True)

        # Enregistrer le texte dans le fichier de sortie.
        args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in redacted), encoding="utf-8")

        return {"lignes": len(redacted), "revue_a_refaire": True}

    @staticmethod
    def _draft(args):
        """Préparer les brouillons SFT après contrôle de leur provenance."""

        # Préparer la désidentification à partir de la configuration du projet.
        privacy = PrivacyPreparation.from_root(args.root)

        # Transformer le texte JSON en données utilisables par le programme.
        packet = json.loads(args.input.read_text(encoding="utf-8"))
        jobs = packet["enregistrements"]
        SourceProvenance.validate(args.root, [{"identity": job["identite"]} for job in jobs])

        # Ouvrir le référentiel des annotations existantes.
        repository = AnnotationRepository(args.root / "data/processed_annotations/annotations.jsonl")
        sft = ReviewPacket.build(jobs, repository, privacy=privacy)

        # Créer le dossier de sortie s’il n’existe pas encore.
        args.output.mkdir(parents=True)

        # Enregistrer le texte dans le fichier de sortie.
        (args.output / "sft.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sft), encoding="utf-8")

        return {"sft": len(sft), "statut": "ia"}

    @classmethod
    def _validate(cls, args):
        """Valider les conversations relues et écrire leur rapport sans entraîner."""

        # Préparer les conversations et vérifier leur répartition pour l’entraînement SFT.
        _, report = ProjectCorpus.prepare_sft(args.root, args.input, max_length=args.max_length)
        cls._write_report(args.output, report)

        return report

    @classmethod
    def _score(cls, args):
        """Comparer les trois politiques uniquement sur des cas et un protocole communs."""

        try:
            # Transformer le texte JSON en données utilisables par le programme.
            protocol = json.loads((args.input.parent / "protocole.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError("Le protocole.json original est requis à côté de la revue.") from error

        if not isinstance(protocol, dict) or not protocol.get("cases"):
            raise ValueError("Protocole sans liste de cas : régénérer l'évaluation finale.")

        expected_cases = {(case["case_id"], case["expected"]) for case in protocol["cases"]}

        if len(expected_cases) != len(protocol["cases"]):
            raise ValueError("Cas dupliqués dans le protocole.")

        # Calculer une empreinte pour identifier ce contenu.
        expected_digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

        # Lire les cas enregistrés au format JSONL.
        rows = list(ClinicalData.read_jsonl(args.input))
        report, cases, protocols = {}, {}, set()

        for version in ("baseline", "sft", "sft_dpo"):
            selected = [row for row in rows if row["version"] == version]

            if not selected:
                raise ValueError("Les trois politiques sont requises pour comparer.")

            cases[version] = {(row["case_id"], row["expected"]) for row in selected}
            protocols.update(row["protocol_sha256"] for row in selected)

            # Calculer les scores à partir des décisions relues.
            report[version] = TriageMetrics.compute(selected)

        if protocols != {expected_digest} or any(case != expected_cases for case in cases.values()):
            raise ValueError("Protocole modifié ou revue incomplète : tous les cas prévus sont requis.")

        if len(rows) != sum(report[v]["effectifs"]["total"] for v in report):
            raise ValueError("Politique de comparaison inconnue.")

        cls._write_report(args.output, report)

        return report

    @staticmethod
    def _write_report(output, report):
        """Écrire le rapport seulement après réussite des contrôles."""

        output.parent.mkdir(parents=True, exist_ok=True)

        # Enregistrer le texte dans le fichier de sortie.
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    result = PreparerProjetCli.run()

    # Convertir les données en texte JSON pour les conserver ou les transmettre.
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if isinstance(result, dict) and result.get("complet") is False:
        raise SystemExit(2)
