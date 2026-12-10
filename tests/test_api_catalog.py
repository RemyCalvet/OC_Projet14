"""Découverte et validation des modèles sur un répertoire temporaire."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from src.api.configuration.api_settings import ApiSettings
from src.api.errors.model_unavailable_error import ModelUnavailableError
from src.api.inference.model_catalog import ModelCatalog
from src.api.inference.model_loader import ModelLoader
from src.api.inference.loaded_model import LoadedModel
from src.common.generation.model_version import ModelVersion
from src.feature_engineering.base.formatting.prompt_selector import SYSTEM
from src.supervised_fine_tuning.data.clinical_corpus import CHAT_TEMPLATE, CORPUS, MODEL


class ApiCatalogTests(unittest.TestCase):
    def replace_adapter_during_load(self, *args, **kwargs):
        # Enregistrer les octets dans le fichier de sortie.
        (self.changed_run / 'LORA/adapter_model.safetensors').write_bytes(b'changed during load')

        return Mock()

    def test_adapter_changed_during_loading_is_refused(self):
        self.changed_run = self._write_run('current')
        artifact = ModelCatalog(ApiSettings(self.root)).resolve(ModelVersion.SFT)

        # Exécuter le scénario avec les dépendances contrôlées par le test.
        with patch('peft.PeftModel.from_pretrained', side_effect=self.replace_adapter_during_load):
            with self.assertRaisesRegex(ModelUnavailableError, 'Artefact modifié'):
                # Charger l’adaptateur qui contient les ajustements appris à l’entraînement.
                ModelLoader(ApiSettings(self.root)).load_adapter(LoadedModel(Mock(), Mock()), artifact)

    def test_changed_cached_adapter_is_refused_before_loading(self):
        run = self._write_run("current")
        catalog = ModelCatalog(ApiSettings(self.root))
        artifact = catalog.resolve(ModelVersion.SFT)
        (run / "LORA/adapter_model.safetensors").write_bytes(b"new weights")

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertIs(catalog.resolve(ModelVersion.SFT), artifact)

        with patch("peft.PeftModel.from_pretrained") as load:
            with self.assertRaisesRegex(ModelUnavailableError, "Artefact modifié"):
                # Charger l’adaptateur qui contient les ajustements appris à l’entraînement.
                ModelLoader(ApiSettings(self.root)).load_adapter(None, artifact)

        load.assert_not_called()

    def setUp(self):
        # Préparer un environnement indépendant pour chaque test.
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.revision = "a" * 40
        metadata = self.root / "data/tokenizer/qwen3-base.metadata.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(
            json.dumps({"repo_id": MODEL, "revision": self.revision}), encoding="utf-8"
        )

    def _write_run(self, name, version=ModelVersion.SFT, *, trial=False, complete=True):
        family = (
            "clinical_triage_sft"
            if version == ModelVersion.SFT
            else "clinical_triage_dpo"
        )
        run = self.root / "runs" / family / name

        # Créer le dossier de sortie s’il n’existe pas encore.
        (run / "LORA").mkdir(parents=True)
        manifest = {
            "corpus": CORPUS,
            "model": MODEL,
            "revision": self.revision,
            "preparation": {"system_prompt": SYSTEM.strip()},
            "mode_essai": trial,
        }

        if version == ModelVersion.SFT_DPO:
            manifest["sft_run"] = "ancien_run_sft"

        # Enregistrer le texte dans le fichier de sortie.
        (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (run / "LORA/adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": MODEL, "peft_type": "LORA"}),
            encoding="utf-8",
        )

        # Enregistrer les octets dans le fichier de sortie.
        (run / "LORA/adapter_model.safetensors").write_bytes(
            b"marqueur : aucun poids charge dans ce test"
        )

        # Enregistrer le texte dans le fichier de sortie.
        (run / "LORA/chat_template.jinja").write_text(
            CHAT_TEMPLATE, encoding="utf-8"
        )

        if complete:
            # Enregistrer le texte dans le fichier de sortie.
            (run / "bilan.json").write_text("{}", encoding="utf-8")

        return run

    def test_baseline_does_not_require_any_adapter(self):
        artifact = ModelCatalog(ApiSettings(self.root)).resolve(ModelVersion.BASELINE)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(artifact.revision, self.revision)
        self.assertIsNone(artifact.adapter_directory)

    def test_selection_uses_only_current_even_when_it_is_a_trial(self):
        self._write_run("20260101")
        expected = self._write_run("current", trial=True)
        self._write_run("20260301", trial=True)
        self._write_run("20260401", complete=False)
        artifact = ModelCatalog(ApiSettings(self.root)).resolve(ModelVersion.SFT)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(artifact.run_id, expected.name)
        self.assertTrue(artifact.trial_mode)

    def test_explicit_run_overrides_automatic_selection_and_is_cached(self):
        chosen = self._write_run("20260101", trial=True)
        self._write_run("20260201")
        catalog = ModelCatalog(
            ApiSettings(self.root, sft_run=chosen.relative_to(self.root))
        )
        artifact = catalog.resolve(ModelVersion.SFT)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(artifact.run_id, chosen.name)
        self.assertTrue(artifact.trial_mode)
        self.assertIs(catalog.resolve(ModelVersion.SFT), artifact)

    def test_dpo_policy_is_usable_without_reference_sft_files(self):
        run = self._write_run("current", ModelVersion.SFT_DPO, trial=True)
        artifact = ModelCatalog(ApiSettings(self.root)).resolve(ModelVersion.SFT_DPO)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(artifact.adapter_directory, run / "LORA")

    def test_missing_or_explicitly_incomplete_version_is_refused(self):
        # Vérifier que ce cas déclenche bien l’erreur attendue.
        with self.assertRaises(ModelUnavailableError):
            ModelCatalog(ApiSettings(self.root)).resolve(ModelVersion.SFT)

        incomplete = self._write_run("20260101", complete=False)
        self._write_run("20260201")

        with self.assertRaisesRegex(ModelUnavailableError, "API_SFT_RUN"):
            ModelCatalog(ApiSettings(self.root, sft_run=incomplete)).resolve(
                ModelVersion.SFT
            )

    def test_training_prompt_is_preserved_when_current_inference_prompt_changes(self):
        run = self._write_run("current", ModelVersion.SFT_DPO)
        path = run / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["preparation"]["system_prompt"] = "Ancien système"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        artifact = ModelCatalog(ApiSettings(self.root)).resolve(ModelVersion.SFT_DPO)

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(artifact.system_prompt, 'Ancien système')

    def test_changed_revision_system_or_template_is_refused(self):
        for field, value in [
            ("revision", "b" * 40),
            ("model", "autre-modele"),
            ("preparation", {"system_prompt": 42}),
        ]:
            with self.subTest(field=field):
                run = self._write_run(field)

                # Transformer le texte JSON en données utilisables par le programme.
                manifest = json.loads(
                    (run / "manifest.json").read_text(encoding="utf-8")
                )
                manifest[field] = value

                # Enregistrer le texte dans le fichier de sortie.
                (run / "manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )

                with self.assertRaises(ModelUnavailableError):
                    ModelCatalog(ApiSettings(self.root, sft_run=run)).resolve(
                        ModelVersion.SFT
                    )

        run = self._write_run("template")
        (run / "LORA/chat_template.jinja").write_text(
            "autre template", encoding="utf-8"
        )

        with self.assertRaises(ModelUnavailableError):
            ModelCatalog(ApiSettings(self.root, sft_run=run)).resolve(ModelVersion.SFT)
