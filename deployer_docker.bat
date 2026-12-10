@echo off
setlocal
cd /d "%~dp0"

rem Lire la demande d’aide et vérifier les arguments du lancement.
if /I "%~1"=="--help" goto help
if /I "%~1"=="-h" goto help
if not "%~2"=="" goto invalid_arguments

rem Servir une politique fusionnee avec vLLM sur le GPU NVIDIA.
set "DEPLOY_POLICY=sft_dpo"
if "%~1"=="" goto prerequisites
if /I "%~1"=="sft_dpo" goto prerequisites
if /I "%~1"=="sft" (
    set "DEPLOY_POLICY=sft"
    goto prerequisites
)
if /I "%~1"=="baseline" (
    set "DEPLOY_POLICY=baseline"
    goto prerequisites
)
goto invalid_arguments

rem Vérifier les outils nécessaires avant de lancer le déploiement.
:prerequisites
where docker >nul 2>nul
if errorlevel 1 (
    echo Docker est introuvable. Installer puis demarrer Docker Desktop.
    pause
    exit /b 1
)

rem Préférer PowerShell récent lorsqu’il est installé.
set "DEPLOY_POWERSHELL=powershell.exe"
where pwsh.exe >nul 2>nul
if not errorlevel 1 set "DEPLOY_POWERSHELL=pwsh.exe"

rem Confier la construction et le déploiement au script PowerShell.
"%DEPLOY_POWERSHELL%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0docker_deployment\deploy_vllm.ps1" -Policy "%DEPLOY_POLICY%"
set "DEPLOY_EXIT_CODE=%ERRORLEVEL%"
if not "%DEPLOY_EXIT_CODE%"=="0" pause
exit /b %DEPLOY_EXIT_CODE%

:invalid_arguments
echo Usage : deployer_docker.bat [sft_dpo^|sft^|baseline]
exit /b 2

:help
echo Usage : deployer_docker.bat [sft_dpo^|sft^|baseline]
echo Sans argument : vLLM sur GPU avec la politique SFT+DPO, port 8001.
echo Preparer les volumes avec docker_deployment\prepare_volumes.ps1 avant le premier lancement.
echo Le script construit l image et deploie les modeles de livrables\v1.0.0.
exit /b 0
