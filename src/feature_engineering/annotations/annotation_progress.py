"""Avancement des annotations, calculé en lecture seule sur les sources actuelles."""

import json
from collections import Counter

from .annotation_identity import AnnotationIdentity
from .annotation_record import AnnotationRecord
from .source_identity_audit import SourceIdentityAudit


class AnnotationProgress:
    """Compter chaque occurrence une fois, y compris les réponses non importées."""

    FIELDS = ("total", "ia", "ok", "en_cours", "obsoletes", "absentes")

    def __init__(self, datasets, repository, lots_directory):
        # Préparer le contrôle de l’identité et du contenu des fichiers sources.
        self.audit = SourceIdentityAudit(datasets)
        self.repository = repository
        self.lots_directory = lots_directory

    @classmethod
    def empty_counts(cls):
        """Créer un compteur indépendant pour chaque état d'avancement."""

        return dict.fromkeys(cls.FIELDS, 0)

    @staticmethod
    def read_pending(batch_path, warnings, *, records=None):
        """Lire les réponses d'un lot inachevé sans les importer ; signaler une dernière ligne incomplète."""

        responses = batch_path.parent / "reponses.jsonl"

        if not responses.exists():
            return set()

        # Transformer le texte JSON en données utilisables par le programme.
        packet = json.loads(batch_path.read_text(encoding="utf-8"))
        expected = {AnnotationIdentity.key(job["identite"]): job["identite"]["empreinte_contenu"]
                    for job in packet["enregistrements"]}

        # Lire le fichier sous forme d’octets, sans transformer son contenu.
        lines = responses.read_bytes().splitlines(keepends=True)
        pending = set()

        for index, line in enumerate(lines):
            if not line.strip():
                continue

            try:
                # Transformer le texte JSON en données utilisables par le programme.
                item = json.loads(line.decode("utf-8-sig"))
            except (ValueError, UnicodeError):
                if index == len(lines) - 1 and not line.endswith((b"\n", b"\r")):
                    warnings.append(f"Dernière ligne incomplète ignorée : {responses}")
                    break

                raise ValueError(f"Réponses illisibles : {responses}, ligne {index + 1}.") from None

            # Vérifier que l’annotation contient les champs et les valeurs attendus.
            item = AnnotationRecord.validate(item)
            key = AnnotationIdentity.key(item)
            fingerprint = item["empreinte_contenu"]

            if item["statut"] != "ia" or expected.get(key) != fingerprint:
                raise ValueError(f"Réponse étrangère au lot ou statut invalide : {responses}.")

            pending.add((key, fingerprint))

            if records is not None:
                signature = (key, fingerprint)

                if signature in records and records[signature]["niveau_french"] != item["niveau_french"]:
                    raise ValueError(f"Classifications divergentes entre lots : {responses}.")

                records[signature] = item

        return pending

    def build(self, *, include_classifications=False):
        """Rapprocher les sources actuelles des annotations importées et en cours, sans compter une clé deux fois."""

        warnings, pending = [], set()
        pending_records = {} if include_classifications else None
        classifications = Counter()

        for batch in sorted(self.lots_directory.glob("*/lot.jsonl")):
            if not (batch.parent / "termine.json").exists():
                pending.update(self.read_pending(batch, warnings, records=pending_records))

        files, datasets, seen = [], {}, set()

        for name, dataset, path, relative in self.audit.files():
            counts = self.empty_counts()

            for _, _, identity in AnnotationIdentity.iterate_records(name, dataset, path):
                key = AnnotationIdentity.key(identity)
                seen.add(key)
                state = self.repository.state(identity)

                if state == "obsolete":
                    field = "obsoletes"
                elif state in ("ia", "ok"):
                    field = state
                elif (key, identity["empreinte_contenu"]) in pending:
                    field = "en_cours"
                else:
                    field = "absentes"

                counts["total"] += 1
                counts[field] += 1

                if include_classifications and field in ("ia", "ok", "en_cours"):
                    record = pending_records[(key, identity["empreinte_contenu"])] if field == "en_cours" else self.repository.records[key]
                    classifications[(name, field, record["niveau_french"])] += 1

            files.append({"dataset": name, "arborescence": relative, **counts})
            summary = datasets.setdefault(name, self.empty_counts())

            for field in self.FIELDS:
                summary[field] += counts[field]

        total = self.empty_counts()

        for counts in datasets.values():
            for field in self.FIELDS:
                total[field] += counts[field]

        report = {"total": total, "datasets": datasets, "fichiers": files,
                  "hors_sources": len(set(self.repository.records) - seen), "avertissements": warnings}

        if include_classifications:
            report["classifications"] = [{"dataset": name, "statut": state, "niveau_french": level, "nombre": count}
                                         for (name, state, level), count in classifications.items()]

        return report

    @staticmethod
    def format_line(label, counts):
        """Formater le nombre de lignes analysées et leur pourcentage ; exclure les annotations obsolètes."""

        done = counts["ia"] + counts["ok"] + counts["en_cours"]
        percentage = 100 * done / counts["total"] if counts["total"] else 0

        return (f"{label} : {done} / {counts['total']} ({percentage:.1f}%) "
                f"[ia={counts['ia']}, ok={counts['ok']}, en cours={counts['en_cours']}, "
                f"obsolètes={counts['obsoletes']}]")

    @classmethod
    def display(cls, report):
        """Afficher les totaux par corpus et fichier, puis les limites et avertissements du comptage."""

        print(cls.format_line("TOTAL", report["total"]))

        for name, counts in report["datasets"].items():
            print("\n" + cls.format_line(name, counts))

            for item in report["fichiers"]:
                if item["dataset"] == name:
                    label = name + ">" + item["arborescence"].replace("/", ">")
                    print("  " + cls.format_line(label, item))

        print("\nAnalysees = ia + ok + reponses sauvegardees des lots automatiques en cours.")
        print("Les niveaux null comptent comme analyses ; les annotations obsoletes sont exclues.")
        print("Instantane en lecture seule ; relancer pour actualiser.")

        if report["hors_sources"]:
            print(f"Attention : {report['hors_sources']} annotations sans ligne correspondante dans les sources.")

        for warning in report["avertissements"]:
            print("Attention : " + warning)
