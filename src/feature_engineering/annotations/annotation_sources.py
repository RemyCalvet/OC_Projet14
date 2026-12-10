"""Construction des lecteurs : aucun parcours implicite des corpus."""

from ..implementations.frenchmedmcqa.french_med_mcqa_dataset import FrenchMedMCQADataset
from ..implementations.mediqal.mediqal_dataset import MediQAlDataset
from ..implementations.medquad.medquad_dataset import MedQuADDataset
from ..implementations.ultramedicalpreference.ultramedical_preference_dataset import UltraMedicalPreferenceDataset


class AnnotationSources:
    """Réutiliser les lecteurs par lots déjà présents dans les implémentations."""

    @classmethod
    def triage(cls, source_root):
        """Réserver UltraMedical-Preference au DPO, hors annotation FRENCH."""

        return {name: dataset for name, dataset in cls.create(source_root).items()
                if name != "UltraMedical-Preference"}

    @staticmethod
    def create(source_root):
        """Construire les quatre lecteurs de corpus sans parcourir leurs fichiers."""

        return {"MediQAl": MediQAlDataset(source_root=source_root),
                "FrenchMedMCQA": FrenchMedMCQADataset(source_root=source_root),
                "MedQuAD": MedQuADDataset(source_root=source_root),
                "UltraMedical-Preference": UltraMedicalPreferenceDataset(source_root=source_root)}
