"""Sélection SFT reproductible selon les quotas de tâches et de priorités."""

import hashlib
import random
from collections import Counter

from ...feature_engineering.annotations.annotation_identity import AnnotationIdentity
from .grouped_splitter import GroupedSplitter


class SftDatasetSelector:
    """Sélectionner des conversations relues sans dupliquer des lignes pour remplir les quotas.

    Ce service sélectionne, mais ne génère pas de réponse clinique et ne change
    aucun statut. La validation de provenance, Presidio et du contenu clinique
    reste obligatoire avant entraînement dans ProjectCorpus.
    """

    def __init__(self, plan, tokenizer=None):
        self.plan = plan
        self._tokenizer = tokenizer
        self._lengths = {}

    def _answer_length(self, row):
        text = row['answer'].strip()

        # Réutiliser la longueur déjà calculée pour ne pas découper plusieurs fois la même réponse.
        if text not in self._lengths:
            if self._tokenizer is None:
                from .clinical_corpus import ClinicalData

                # Préparer l’outil de découpage du texte utilisé par le modèle.
                self._tokenizer = ClinicalData.create_tokenizer()

            self._lengths[text] = len(self._tokenizer.encode(text, add_special_tokens=False))

        return self._lengths[text]

    def _sample(self, pool, quota, generator):
        """Viser 80 % de réponses <=128 tokens, puis <=256, sans couper ni dupliquer."""

        if quota == 0:
            return []

        short, medium, long = [], [], []

        # Regrouper les exemples avant de choisir ceux qui rempliront les quotas.
        for row in pool:
            length = self._answer_length(row)
            (short if length <= 128 else medium if length <= 256 else long).append(row)

        for group in (short, medium, long):
            generator.shuffle(group)

        # Viser d’abord 80 % de réponses courtes, puis compléter sans couper les réponses.
        short_count = min(len(short), (quota * 4 + 4) // 5)
        chosen = short[:short_count]
        medium_count = min(len(medium), quota - len(chosen))
        chosen.extend(medium[:medium_count])
        chosen.extend(short[short_count:short_count + quota - len(chosen)])

        # En dernier recours, compléter avec les réponses longues les plus courtes.
        chosen.extend(sorted(long, key=self._answer_length)[:quota - len(chosen)])

        return chosen

    def length_report(self, rows):
        """Tracer les longueurs effectivement retenues, hors EOS et prompt."""

        categories = {}

        for row in rows:
            counts = categories.setdefault(row['task'], Counter())
            length = self._answer_length(row)
            counts['total'] += 1
            counts['tokens_reponse'] += length
            counts['jusqua_128' if length <= 128 else '129_a_256' if length <= 256 else 'plus_de_256'] += 1

        return {'unite': 'tokens de la réponse complète, hors EOS',
                'cible_courtes_pourcent': 80, 'seuil_court': 128, 'seuil_intermediaire': 256,
                'repli': 'compléter les quotas sans troncature ; réponses >256 en dernier recours',
                'par_tache': {name: dict(counts) for name, counts in categories.items()}}

    def _bucket(self, row, *, drafts=False):
        """Exclure les brouillons, les réponses vides et les cas sans niveau attribuable."""

        # Écarter le corpus réservé au DPO : il ne doit pas entrer dans le SFT.
        if row.get("identity", {}).get("dataset") == "UltraMedical-Preference":
            return None

        # Accepter les propositions IA seulement lorsque le mode brouillons est demandé.
        statuses = ("ia", "ok") if drafts else ("ok",)
        fields = ("user", "answer", "group_id")

        if row.get("statut") not in statuses or not all(isinstance(row.get(key), str) and row[key].strip() for key in fields):
            return None

        task = row.get("task")

        if not drafts and task in ("triage", "clinical_analysis") and not all(
            row.get(key) is True for key in ("observations_verifiees", "justification_verifiee")
        ):
            return None

        if task == "triage":
            if not drafts and row.get("recommandation_a_completer") is True:
                return None

            level = row.get("niveau_urgence")

            return level if level in self.plan.priorities else None

        return task if task in ("clinical_analysis", "medical_question") else None

    @staticmethod
    def _sort_key(row):
        """Stabiliser le tirage indépendamment de l'ordre du fichier d'entrée."""

        return (*AnnotationIdentity.key(row["identity"]), row["task"])

    def _candidates(self, rows, *, drafts=False):
        """Dédupliquer les conversations et refuser les groupes traversant les partitions."""

        buckets = {name: [] for name in self.plan.bucket_quotas()}
        seen, contents, owners = set(), set(), {}
        excluded = Counter()

        for row in rows:
            bucket = self._bucket(row, drafts=drafts)

            if bucket is None:
                excluded["non_eligible"] += 1
                continue

            key = AnnotationIdentity.key(row["identity"])
            split = row.get("split")

            if split not in ("train", "validation", "test"):
                raise ValueError("Partition explicite train/validation/test requise.")

            user = GroupedSplitter.normalize_patient(row["user"])

            # Refuser qu’un même cas, sa source ou son texte apparaisse dans plusieurs partitions.
            for link in (("source", key), ("group", row["group_id"]), ("user", user)):
                if owners.setdefault(link, split) != split:
                    raise ValueError("Un groupe, une source ou un texte traverse plusieurs partitions.")

            signature = (key, row["task"])

            # Calculer une empreinte pour identifier ce contenu.
            text = hashlib.sha256((row["task"] + "\n" + user + "\n" + row["answer"]).encode("utf-8")).hexdigest()

            # Écarter les doublons d’identité ou de contenu au lieu de les compter dans le quota.
            if signature in seen or text in contents:
                excluded["doublons"] += 1
                continue

            seen.add(signature)
            contents.add(text)
            buckets[bucket].append(row)

        return buckets, dict(excluded)

    def _sample_questions(self, pool, quota, generator):
        """Réserver une place à chaque source disponible dans le quota des questions."""

        groups = {}

        for row in pool:
            groups.setdefault(row["identity"]["dataset"], []).append(row)

        if quota < len(groups):
            raise ValueError("Quota de questions insuffisant pour représenter les sources disponibles.")

        # Réserver une question par source avant de compléter le reste du quota.
        chosen = [self._sample(groups[name], 1, generator)[0] for name in sorted(groups)]
        keys = {self._sort_key(row) for row in chosen}
        remaining = [row for row in pool if self._sort_key(row) not in keys]

        return chosen + self._sample(remaining, quota - len(chosen), generator)

    def select(self, rows, *, drafts=False, allow_partial=False):
        """Retourner la sélection et le bilan ; une pénurie laisse la sélection finale vide."""

        buckets, excluded = self._candidates(rows, drafts=drafts)
        quotas = self.plan.bucket_quotas()
        available = {name: len(pool) for name, pool in buckets.items()}

        # Calculer les places manquantes dans chaque catégorie pour rendre les pénuries visibles.
        missing = {name: max(0, quotas[name] - available[name]) for name in quotas}
        report = self.plan.describe() | {"disponibles": available,
                                      "manquants": missing, "exclus": excluded, "complet": not any(missing.values())}

        if not report["complet"] and not drafts and not allow_partial:
            return [], report

        # Préparer un tirage aléatoire reproductible à partir de la graine choisie.
        generator = random.Random(self.plan.seed)
        selected = []

        for name, quota in quotas.items():
            pool = sorted(buckets[name], key=self._sort_key)

            if drafts or allow_partial:
                quota = min(quota, len(pool))

            if name == "medical_question":
                if quota == 0:
                    continue

                selected.extend(self._sample_questions(pool, quota, generator))
            else:
                selected.extend(self._sample(pool, quota, generator))

        generator.shuffle(selected)
        report["questions_par_dataset"] = dict(Counter(row["identity"]["dataset"] for row in selected if row["task"] == "medical_question"))
        report['preference_reponses_courtes'] = self.length_report(selected)

        return selected, report

    def validate_selected(self, rows, *, drafts=False, allow_partial=False):
        """Revérifier taille, éligibilité et unicité sans refaire un tirage ni accepter un surplus."""

        buckets, excluded = self._candidates(rows, drafts=drafts)
        counts = {name: len(pool) for name, pool in buckets.items()}

        if allow_partial:
            if not rows or excluded or any(counts[name] > quota for name, quota in self.plan.bucket_quotas().items()):
                raise ValueError("Sélection partielle vide, non éligible ou dépassant les quotas.")

            return

        if len(rows) != self.plan.total or counts != self.plan.bucket_quotas() or excluded:
            raise ValueError("Le jeu SFT ne respecte plus les 5000 conversations distinctes et les quotas configurés.")
