"""Exercer le vrai déploiement vLLM et ses échecs avec un Docker simulé."""

import os
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class DeploymentScriptTests(unittest.TestCase):
    def run_deployment(self, *, delivery=False, **overrides):
        """Exécuter le vrai script avec des volumes et images simulés."""

        shell = (str(Path('C:/Program Files/Git/bin/bash.exe')) if os.name == 'nt'
                 else shutil.which('sh'))

        if not shell or not Path(shell).is_file():
            self.skipTest('Shell POSIX indisponible')

        root = Path(__file__).resolve().parents[1]

        # Utiliser un dossier temporaire qui sera supprimé après le traitement.
        with TemporaryDirectory() as directory:
            temporary = Path(directory)
            docker = temporary / 'docker'
            shutil.copyfile(root / 'tests/fakes/deployment_docker.sh', docker)
            docker.chmod(0o755)
            log = temporary / 'commands.log'
            environment = dict(os.environ, API_IMAGE='candidate-image',
                               DEPLOY_LOG=log.as_posix(), PATH=str(temporary) + os.pathsep + os.environ['PATH'])
            for name in ('DELIVERY_PATH', 'RUNS_VOLUME', 'COMPOSE_PROJECT_NAME', 'VLLM_IMAGE', 'VLLM_POLICY'):
                environment.pop(name, None)

            environment.update(RUNS_VOLUME='custom-runs', TOKENIZER_VOLUME='custom-tokenizer',
                               HF_CACHE_VOLUME='custom-hf')
            if delivery:
                candidate = temporary / 'delivery with spaces'
                candidate.mkdir()
                environment['DELIVERY_PATH'] = candidate.as_posix()

            environment.update(overrides)
            result = subprocess.run([shell, str(root / 'docker_deployment/deploy_vllm.sh')],
                                    cwd=temporary, env=environment, capture_output=True, text=True, timeout=30)

            # Lire le contenu du fichier en mémoire.
            return result, log.read_text(encoding='utf-8') if log.exists() else ''

    def test_resolved_custom_volumes_and_isolated_release(self):
        result, commands = self.run_deployment()

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('volume inspect custom-tokenizer custom-hf', commands)
        self.assertIn('volume inspect custom-runs', commands)
        self.assertIn('source=custom-runs,target=/source,readonly', commands)
        self.assertIn('|runs=oc-projet14-vllm-runs-', commands)
        self.assertIn('-f compose.yaml -f compose.vllm.yaml', commands)
        self.assertNotIn('compose.gpu.yaml', commands)
        self.assertNotIn('source=previous-runs,target=/destination', commands)

    def test_smoke_failure_restores_previous_image_and_models(self):
        result, commands = self.run_deployment(FAIL_SMOKE='1')

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('image=previous-image|runs=previous-runs|merged=previous-merged|server=previous-vllm-image|policy=sft|compose', commands)

    def test_preflight_failure_keeps_previous_service(self):
        result, commands = self.run_deployment(FAIL_PREFLIGHT='1')

        # Vérifier que le résultat correspond au comportement attendu.
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(' up -d', commands)
        self.assertNotIn('volume create', commands)

    def test_delivery_is_transferred_via_docker_api_and_verified_before_merge(self):
        result, commands = self.run_deployment(delivery=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('docker_deployment.package_delivery verify --output /tmp/delivery', commands)
        self.assertIn('delivery with spaces/. delivery-container:/tmp/delivery', commands)
        self.assertNotIn('type=bind', commands)
        self.assertNotIn('volume inspect custom-runs', commands)
        self.assertLess(commands.index('start --attach'), commands.index('docker_deployment.export_vllm'))
        self.assertIn('rm delivery-container', commands)

    def test_invalid_delivery_is_cleaned_without_changing_service(self):
        result, commands = self.run_deployment(delivery=True, FAIL_DELIVERY='1')

        self.assertNotEqual(result.returncode, 0)
        self.assertIn('rm -f delivery-container', commands)
        self.assertNotIn('docker_deployment.export_vllm', commands)
        self.assertNotIn(' up -d', commands)

    def test_failed_merge_leaves_previous_service_running(self):
        result, commands = self.run_deployment(FAIL_MERGE='1')

        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(' up -d', commands)
        self.assertNotIn('stop api vllm', commands)

    def test_failed_first_deployment_stops_both_new_services(self):
        result, commands = self.run_deployment(NO_PREVIOUS='1', FAIL_SMOKE='1')

        self.assertNotEqual(result.returncode, 0)
        self.assertIn('stop api vllm', commands)
        self.assertNotIn('image=previous-image', commands)

    def test_failed_start_restores_both_images_and_model_volumes(self):
        result, commands = self.run_deployment(FAIL_START='1')

        self.assertNotEqual(result.returncode, 0)
        self.assertIn('image=previous-image|runs=previous-runs|merged=previous-merged|server=previous-vllm-image|policy=sft|compose', commands)

    def test_gitlab_and_github_deploy_the_same_vllm_script(self):
        root = Path(__file__).resolve().parents[1]
        gitlab = (root / '.gitlab-ci.yml').read_text(encoding='utf-8')
        github = (root / '.github/workflows/local.yml').read_text(encoding='utf-8')

        self.assertIn('sh docker_deployment/deploy_vllm.sh', gitlab)
        self.assertIn('sh docker_deployment/deploy_vllm.sh', github)
        self.assertIn('$CI_PROJECT_DIR/livrables/v1.0.0', gitlab)
        self.assertNotIn('API_USE_GPU', gitlab)
        self.assertFalse((root / 'docker_deployment/deploy.sh').exists())
        self.assertFalse((root / 'compose.gpu.yaml').exists())
