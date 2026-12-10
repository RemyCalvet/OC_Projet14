"""Jeu versionné et détection lexicale des recouvrements avant génération."""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from ...common.files.file_fingerprint import FileFingerprint


class MedicalEvaluationSuite:
    """Charger un protocole figé et signaler ses proximités avec le corpus préparé."""

    DEFAULT_PATH = Path(__file__).parent / "scenarios/medical-v1.json"

    @staticmethod
    def load(path=None):
        """Vérifier l'empreinte et les champs requis du jeu versionné."""

        path = Path(path or MedicalEvaluationSuite.DEFAULT_PATH)

        # Même empreinte après un checkout Git Windows (CRLF) ou Linux (LF).
        raw = path.read_bytes().replace(b"\r\n", b"\n")

        # Calculer une empreinte pour identifier ce contenu.
        digest = hashlib.sha256(raw).hexdigest()

        if digest != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
            raise ValueError("Jeu modifié : créer une nouvelle version et son empreinte.")

        # Transformer le texte JSON en données utilisables par le programme.
        suite = json.loads(raw)
        ids = [c["id"] for c in suite["cas"]]

        if len(ids) != len(set(ids)) or not ids:
            raise ValueError("Identifiants des scénarios invalides.")

        for case in suite["cas"]:
            if not all(case.get(k) for k in ("groupe", "categorie", "question", "reference", "attendus", "erreurs_critiques")):
                raise ValueError("Scénario incomplet.")

        return suite, digest

    @staticmethod
    def normalize(text):
        """Neutraliser casse, accents, ponctuation et espaces pour la comparaison."""

        text = unicodedata.normalize("NFKD", text.casefold())

        return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))

    @staticmethod
    def _grams(text):
        words = text.split()

        return set(zip(words, words[1:]))

    @classmethod
    def check_overlap(cls, suite, sources, *, threshold=0.35):
        """Comparer les prompts au corpus préparé : exact, inclusion et Jaccard bigrammes.

        Une similarité est une alerte à relire, jamais une preuve d'identité clinique.
        Les réponses ne sont pas comparées, car elles contiennent des formules communes.
        """

        queries = {c["id"]: cls.normalize(c["question"]) for c in suite["cas"]}
        query_grams = {key: cls._grams(q) for key, q in queries.items()}
        alerts, files, counts = [], {}, Counter()

        for label, metadata in sources.items():
            path = Path(metadata["path"])

            # Calculer une empreinte pour pouvoir détecter une modification du fichier.
            digest = FileFingerprint.compute_sha256(path)

            if digest != metadata["sha256"]:
                raise ValueError(f"Corpus du run modifié : {path}")

            files[label] = {"path": str(path), "sha256": digest}

            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    # Transformer le texte JSON en données utilisables par le programme.
                    row = json.loads(line)

                    if "messages" in row:
                        text = "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")
                    elif isinstance(row.get("prompt"), list):
                        text = "\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")
                    else:
                        text = row.get("user", row.get("user_turn"))

                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f"Prompt corpus absent : {path}:{number}")

                    normalized, split = cls.normalize(text), row.get("split", label)
                    counts[split] += 1
                    candidates = cls._grams(normalized)

                    for key, query in queries.items():
                        score = len(candidates & query_grams[key]) / max(1, len(candidates | query_grams[key]))
                        exact = query == normalized
                        inclusion = min(len(query.split()), len(normalized.split())) >= 6 and (query in normalized or normalized in query)

                        if exact or inclusion or score >= threshold:
                            alerts.append({"id": key, "source": label, "ligne": number,
                                           "split": split, "exact": exact, "inclusion": inclusion,
                                           "jaccard_bigrammes": round(score, 4)})

        return {"methode": "normalisation_accents_casse_ponctuation_inclusion_jaccard_bigrammes",
                "seuil": threshold, "fichiers": files, "effectifs": dict(counts),
                "alertes": alerts, "statut": "a_revoir" if alerts else "aucune_alerte_lexicale",
                "limites": "Corpus préparé du run uniquement ; paraphrases et sources brutes non contrôlées sémantiquement."}

    @classmethod
    def prepare(cls, run, path=None):
        """Figer les cas et contrôler les sources déclarées avant toute génération."""

        run = Path(run)
        suite, digest = cls.load(path)

        # Transformer le texte JSON en données utilisables par le programme.
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        sources = dict(manifest.get("fichiers") or manifest["preparation"]["fichiers"])
        preparation = manifest.get("preparation", {})
        dpo = preparation.get("dpo_dataset")

        if manifest.get("sft_run") and not dpo:
            raise ValueError("Les sources DPO sont requises pour contrôler le recouvrement du run.")

        if dpo:
            directory = dpo.get("directory")

            if directory is None and preparation.get("root"):
                directory = str(Path(preparation["root"]) / "data/processed_training/dpo")

            for name in ("dpo_train", "dpo_validation", "dpo_test"):
                metadata = dict(dpo.get("fichiers", {}).get(name, {}))

                if not metadata.get("path") and directory:
                    metadata["path"] = str(Path(directory) / f"{name}.jsonl")

                if not metadata.get("path") or not metadata.get("sha256"):
                    raise ValueError(f"Source {name} absente du manifeste ; renseigner le chemin de l'export figé.")

                sources[name] = metadata

        report = cls.check_overlap(suite, sources)

        return suite, {"version": suite["version"], "sha256": digest,
                       "validation_medicale": suite["validation_medicale"],
                       "groupes": len({c["groupe"] for c in suite["cas"]}),
                       "recouvrement": report}
