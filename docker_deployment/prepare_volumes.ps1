param(
    [string]$TokenizerPath = (Join-Path $PSScriptRoot '..\data\tokenizer'),
    [string]$RunsPath = (Join-Path $PSScriptRoot '..\runs'),
    [string]$HuggingFaceModelPath = (Join-Path $PSScriptRoot '..\data\baseModel\hub\models--Qwen--Qwen3-1.7B-Base'),
    [ValidatePattern('^[a-z0-9][a-z0-9_.-]+$')]
    [string]$VolumePrefix = 'oc-projet14',
    [switch]$RefreshExisting,
    [switch]$RunsOnly,
    [string]$RunsVolumeName
)

$ErrorActionPreference = 'Stop'

# Décrire les dossiers à copier et le volume Docker associé à chacun.
$assets = @(
    @{ Name = "$VolumePrefix-tokenizer"; Source = $TokenizerPath; Target = '/destination' },
    @{ Name = "$VolumePrefix-runs"; Source = $RunsPath; Target = '/destination'; RunExports = $true },
    @{ Name = "$VolumePrefix-huggingface"; Source = $HuggingFaceModelPath; Target = '/destination/hub/models--Qwen--Qwen3-1.7B-Base'; ModelCache = $true }
)
if ($RunsOnly) { $assets = @($assets | Where-Object { $_.RunExports }) }
if ($RunsVolumeName) {
    if ($RunsVolumeName -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_.-]+$') { throw 'Nom du volume runs invalide.' }
    foreach ($asset in $assets) {
        if ($asset.RunExports) { $asset.Name = $RunsVolumeName }
    }
}

# Vérifier Docker avant de préparer les copies.
docker info --format '{{.OSType}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop doit etre demarre avec des conteneurs Linux.' }
$existingVolumes = @(docker volume ls --format '{{.Name}}')
if ($LASTEXITCODE -ne 0) { throw 'Impossible de lister les volumes Docker.' }

# Tout valider avant de creer ou modifier le moindre volume.
foreach ($asset in $assets) {
    $asset.Source = (Resolve-Path -LiteralPath $asset.Source).Path
    if (-not (Test-Path -LiteralPath $asset.Source -PathType Container)) {
        throw "Dossier source absent : $($asset.Source)"
    }
    $asset.MountSource = $asset.Source
    if ($asset.ModelCache) {
        $asset.ModelDirectory = Split-Path -Leaf $asset.Source
        $asset.MountSource = Split-Path -Parent $asset.Source
    }
    if (($existingVolumes -contains $asset.Name) -and -not $RefreshExisting) {
        throw "Le volume $($asset.Name) existe deja. Utiliser -RefreshExisting pour mettre a jour cette copie."
    }
}

# Télécharger la petite image utilisée pour copier les fichiers dans les volumes.
docker pull alpine:3.22
if ($LASTEXITCODE -ne 0) { throw 'Impossible de preparer l image de copie.' }

foreach ($asset in $assets) {
    # Créer le volume puis y copier les fichiers sans modifier le dossier source.
    docker volume create --label 'oc-projet14.asset=true' $asset.Name | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Impossible de creer $($asset.Name)." }
    Write-Host "Copie locale vers $($asset.Name)..."
    # Le client Docker Windows traduit le chemin hote. La CI utilisera ensuite
    # les noms de volumes, sans dependre d un chemin Windows depuis son job Linux.
    if ($asset.ModelCache) {
        $importScriptPath = Join-Path $PSScriptRoot 'import_hf_cache.sh'
        docker run --rm `
            --mount "type=bind,source=$($asset.MountSource),target=/source,readonly" `
            --mount "type=volume,source=$($asset.Name),target=/destination" `
            --mount "type=bind,source=$importScriptPath,target=/import_hf_cache.sh,readonly" `
            alpine:3.22 sh /import_hf_cache.sh $asset.ModelDirectory $asset.Target
    } elseif ($asset.RunExports) {
        $importScriptPath = Join-Path $PSScriptRoot 'import_runs.sh'
        docker run --rm `
            --mount "type=bind,source=$($asset.MountSource),target=/source,readonly" `
            --mount "type=volume,source=$($asset.Name),target=/destination" `
            --mount "type=bind,source=$importScriptPath,target=/import_runs.sh,readonly" `
            alpine:3.22 sh /import_runs.sh
    } else {
        docker run --rm `
            --mount "type=bind,source=$($asset.MountSource),target=/source,readonly" `
            --mount "type=volume,source=$($asset.Name),target=/destination" `
            alpine:3.22 sh -ec 'mkdir -p "$1"; cp -a /source/. "$1/"' copy $asset.Target
    }
    if ($LASTEXITCODE -ne 0) { throw "La copie vers $($asset.Name) a echoue." }
}

Write-Host 'Les volumes demandes sont prets. Les dossiers sources n ont pas ete modifies.'
