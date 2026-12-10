param(
    [ValidateSet('baseline', 'sft', 'sft_dpo')]
    [string]$Policy = 'sft_dpo'
)

# Construire l'image localement, puis réutiliser l'orchestration commune aux deux CI.
$ErrorActionPreference = 'Stop'
$projectDirectory = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$deployExitCode = 0
Push-Location -LiteralPath $projectDirectory

try {
    if ((docker info --format '{{.OSType}}') -ne 'linux' -or $LASTEXITCODE -ne 0) {
        throw 'Démarrer Docker Desktop en mode conteneurs Linux avec le GPU NVIDIA accessible.'
    }

    $env:VLLM_POLICY = $Policy
    if (-not $env:COMPOSE_PROJECT_NAME) { $env:COMPOSE_PROJECT_NAME = 'oc-projet14-vllm' }
    if (-not $env:API_HOST_PORT) { $env:API_HOST_PORT = '8001' }
    if (-not $env:TOKENIZER_VOLUME) { $env:TOKENIZER_VOLUME = 'oc-projet14-tokenizer' }
    if (-not $env:HF_CACHE_VOLUME) { $env:HF_CACHE_VOLUME = 'oc-projet14-huggingface' }

    # Préparer les volumes explicitement pour ne pas modifier ceux du service actif.
    docker volume inspect $env:TOKENIZER_VOLUME $env:HF_CACHE_VOLUME | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw 'Préparer les volumes avec docker_deployment/prepare_volumes.ps1 avant le premier déploiement.'
    }

    $timestamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
    $env:API_IMAGE = "oc-projet14-api:local-$timestamp"
    docker build --target production --tag $env:API_IMAGE .
    if ($LASTEXITCODE -ne 0) { throw 'Construction échouée ; le service existant est conservé.' }

    # Copier la livraison par l'API Docker, comme dans le runner GitLab.
    $dockerArguments = @(
        'run', '--rm',
        '--mount', "type=bind,source=$projectDirectory,target=/work,readonly",
        '--mount', 'type=bind,source=/var/run/docker.sock,target=/var/run/docker.sock',
        '--workdir', '/work',
        '--env', 'API_IMAGE', '--env', 'VLLM_POLICY', '--env', 'COMPOSE_PROJECT_NAME',
        '--env', 'API_HOST_PORT', '--env', 'TOKENIZER_VOLUME', '--env', 'HF_CACHE_VOLUME',
        '--env', 'DELIVERY_PATH=/work/livrables/v1.0.0'
    )

    foreach ($name in @('API_MAX_INPUT_TOKENS', 'AUDIT_VOLUME', 'VLLM_IMAGE', 'VLLM_MAX_MODEL_LEN',
                        'API_AUDIT_TOKEN', 'API_AUDIT_CONTENT_KEY')) {
        if (Test-Path -LiteralPath "Env:$name") { $dockerArguments += @('--env', $name) }
    }

    $dockerArguments += @('docker:29-cli', 'sh', 'docker_deployment/deploy_vllm.sh')
    docker @dockerArguments
    if ($LASTEXITCODE -ne 0) { throw 'Déploiement vLLM échoué ; consulter les contrôles ci-dessus.' }

    Write-Host "API vLLM : http://127.0.0.1:$($env:API_HOST_PORT)/"
    Write-Host "Swagger : http://127.0.0.1:$($env:API_HOST_PORT)/docs"
} catch {
    Write-Host "ERREUR : $($_.Exception.Message)" -ForegroundColor Red
    $deployExitCode = 1
} finally {
    Pop-Location
}

exit $deployExitCode
