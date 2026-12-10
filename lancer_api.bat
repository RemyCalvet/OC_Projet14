@echo off
setlocal
cd /d "%~dp0"

rem Vérifier la présence de l’outil qui prépare l’environnement Python.
where uv >nul 2>nul
if errorlevel 1 goto missing_uv

rem Installer les versions des dépendances fixées par le projet.
echo Synchronisation de l'environnement Python...
uv sync --locked
if errorlevel 1 goto sync_failed

echo.
echo Le modele sera charge au premier POST /ask. Arret : Ctrl+C.
echo.

rem Démarrer l’API ; les poids du modèle seront chargés au premier appel.
uv run --locked python -m src.api.local_server

rem Transmettre le résultat du serveur et laisser l’erreur visible si le lancement a échoué.
set "API_EXIT_CODE=%ERRORLEVEL%"
if not "%API_EXIT_CODE%"=="0" pause
exit /b %API_EXIT_CODE%

:missing_uv
echo uv est introuvable. Installer uv et le rendre accessible dans le PATH.
pause
exit /b 1

:sync_failed
echo La synchronisation a echoue. Consulter le message ci-dessus.
pause
exit /b 1
