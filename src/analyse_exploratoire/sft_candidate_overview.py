"""Comparer le vivier SFT actuel, les quotas et l'export, sans modifier les données."""

from collections import Counter
from pathlib import Path

import pandas as pd

from ..feature_engineering.annotations.annotation_repository import AnnotationRepository
from ..feature_engineering.annotations.annotation_sources import AnnotationSources
from ..feature_engineering.annotations.source_identity_audit import SourceIdentityAudit
from ..feature_engineering.base.processing.target_dataset_pipeline import TargetDatasetPipeline
from ..supervised_fine_tuning.configuration.sft_dataset_plan import SftDatasetPlan
from ..supervised_fine_tuning.data.clinical_corpus import ClinicalData
from ..supervised_fine_tuning.data.sft_dataset_selector import SftDatasetSelector


class SftCandidateOverview:
    """Compter avant quotas, avec les mêmes règles que la préparation des brouillons."""

    @classmethod
    def load(cls, root, *, export_directory=None):
        root = Path(root)
        plan = SftDatasetPlan.load(root / 'src/supervised_fine_tuning/configuration/sft_dataset.toml')
        pipeline = TargetDatasetPipeline(root, plan)

        # Ouvrir le référentiel des annotations existantes.
        repository = AnnotationRepository(root / 'data/processed_annotations/annotations.jsonl')

        # Préparer le contrôle de l’identité et du contenu des fichiers sources.
        audit = SourceIdentityAudit(AnnotationSources.create(root / 'data/datasets'))
        candidates = pipeline._collect(repository, audit)
        clean = pipeline._without_partition_conflicts(candidates)

        # Préparer la sélection des exemples selon les quotas du projet.
        selector = SftDatasetSelector(plan)
        buckets, excluded = selector._candidates(clean, drafts=True)
        export_directory = Path(export_directory) if export_directory else root / 'data/processed_training/sft_stratifie'
        export_path = export_directory / 'sft.jsonl'
        exported = Counter()

        if export_path.is_file():
            for row in ClinicalData.read_jsonl(export_path):
                bucket = selector._bucket(row, drafts=True)

                if bucket is not None:
                    exported[bucket] += 1

        rows = []

        for name, quota in plan.bucket_quotas().items():
            available = len(buckets[name])
            rows.append({'Catégorie': name, 'Candidats avant quotas': available,
                         'Quota demandé': quota, 'Sélection possible avant contrôles finaux': min(available, quota),
                         'Manquants': max(0, quota - available),
                         'Export existant': exported[name] if export_path.is_file() else None})

        # Rassembler les résultats dans un tableau pour les analyser.
        table = pd.DataFrame(rows).set_index('Catégorie')
        table.loc['TOTAL'] = table.sum(min_count=1)

        return table, {'conflits_partition': len(candidates) - len(clean),
                       'exclus': excluded, 'export': str(export_path),
                       'export_present': export_path.is_file()}
