"""Stratifier les conversations sélectionnées sans réduire les catégories rares."""

from collections import Counter
import random

from .grouped_splitter import GroupedSplitter
from .sft_dataset_selector import SftDatasetSelector


class StratifiedSftSelector:
    """Affecter un cas et ses variantes à une seule partition, indépendamment des splits sources."""

    RATIOS = {"train": 80, "validation": 10, "test": 10}

    def __init__(self, plan):
        self.plan = plan

    def select(self, rows, *, drafts=False):
        """Sélectionner globalement, puis répartir tous les cas retenus sans exiger de ratios exacts."""

        # Préparer la sélection des exemples selon les quotas du projet.
        selector = SftDatasetSelector(self.plan)

        # La provenance source reste distincte de la nouvelle partition d'apprentissage.
        copies = [row | {"source_split": row.get("source_split", row["split"]), "split": "train"} for row in rows]
        buckets, excluded = selector._candidates(copies, drafts=drafts)
        available = {name: len(pool) for name, pool in buckets.items()}

        # Appliquer les quotas même si le vivier global est incomplet : une tâche
        # abondante ne compense pas la pénurie d'une autre catégorie.
        selected, selection_report = selector.select(copies, drafts=drafts, allow_partial=True)
        buckets, _ = selector._candidates(selected, drafts=drafts)
        counts = {name: len(pool) for name, pool in buckets.items()}
        report = self.plan.describe() | {
            "disponibles": available, "exclus": excluded,
            "manquants": {name: max(0, quota - counts[name]) for name, quota in self.plan.bucket_quotas().items()},
            "complet": all(counts[name] == quota for name, quota in self.plan.bucket_quotas().items()),
            "preference_reponses_courtes": selection_report['preference_reponses_courtes'],
        }
        result = self._assign(selected, counts, drafts=drafts)
        partitions = {}

        for split in self.RATIOS:
            categories = Counter(selector._bucket(row, drafts=drafts) for row in result if row["split"] == split)
            partitions[split] = {"total": sum(categories.values()),
                                 "categories": {name: categories[name] for name in counts}}

        report.update(repartition_stratifiee=True, stratification_approximative=True,
                      proportions_par_partition=False, ratios_partitions=dict(self.RATIOS),
                      comptage="Conversations distinctes ; partitions reconstruites par groupes liés.",
                      partitions=partitions, conversations_selectionnees=len(result),
                      categories_globales=counts, ecart_cible=self.plan.total - len(result),
                      ecartes_equilibrage=sum(available.values()) - len(result))

        return result, report

    def validate_selected(self, rows, *, drafts=False):
        """Contrôler éligibilité, unicité et taille sans imposer de proportions exactes."""

        _, excluded = SftDatasetSelector(self.plan)._candidates(rows, drafts=drafts)

        if not rows or excluded or len(rows) > self.plan.total:
            raise ValueError("Sélection stratifiée vide, non éligible ou dépassant la cible globale.")

    def _assign(self, rows, available, *, drafts):
        """Viser les mêmes proportions de catégories dans chaque partition, par groupes entiers."""

        # Préparer la sélection des exemples selon les quotas du projet.
        selector = SftDatasetSelector(self.plan)

        # Calculer les effectifs visés par catégorie dans chaque partition.
        allocations = {name: self.plan._allocate(size, self.RATIOS) for name, size in available.items()}
        targets = {split: {name: sizes[split] for name, sizes in allocations.items()} for split in self.RATIOS}
        assigned = {split: Counter() for split in self.RATIOS}
        eligible = sorted(rows, key=selector._sort_key)

        # Préparer un tirage aléatoire reproductible à partir de la graine choisie.
        generator, ranked = random.Random(self.plan.seed), []

        # Traiter en priorité les groupes contenant les catégories les plus rares, puis les plus grands groupes.
        for index, group in enumerate(GroupedSplitter.connected_groups(eligible, GroupedSplitter.conversation_keys)):
            counts = Counter(selector._bucket(row, drafts=drafts) for row in group)
            rarity = min(available[name] for name in counts)
            ranked.append((rarity, -len(group), generator.random(), index, group, counts))

        result = []

        for _, _, _, _, group, counts in sorted(ranked):
            scores = []

            # Comparer les partitions pour choisir celle où ce groupe comble le mieux les manques.
            for split, quotas in targets.items():
                gain = sum(min(count, max(0, quotas[name] - assigned[split][name])) / max(1, available[name])
                           for name, count in counts.items())
                remaining = sum(max(0, quota - assigned[split][name]) for name, quota in quotas.items())
                scores.append((gain, remaining, -list(self.RATIOS).index(split), split))

            # Placer tout le groupe dans la même partition pour éviter une fuite entre entraînement et test.
            destination = max(scores)[-1]
            assigned[destination].update(counts)
            result.extend(row | {"split": destination} for row in group)

        # Mélanger l’ordre final de manière reproductible, sans modifier les partitions.
        random.Random(self.plan.seed).shuffle(result)

        return result
