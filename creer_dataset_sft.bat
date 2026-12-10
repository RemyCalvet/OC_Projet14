@echo off
setlocal

rem Se placer dans le projet avant de lancer la préparation.
pushd "%~dp0"
if errorlevel 1 exit /b 1

rem Vérifier que l’interpréteur Python du projet est disponible.
if not exist ".venv\Scripts\python.exe" goto missing_python

rem Construire le dataset SFT en transmettant les options données au script.
"%~dp0.venv\Scripts\python.exe" -X utf8 -u -m src.supervised_fine_tuning.cli.preparer_projet build-sft %*

rem Conserver le résultat de la préparation avant de restaurer le dossier de départ.
set "SFT_EXIT_CODE=%ERRORLEVEL%"
popd
if not defined ANNOTATION_NO_PAUSE pause
exit /b %SFT_EXIT_CODE%

rem Afficher une erreur claire si l’environnement Python est absent.
:missing_python
echo ERREUR : interpreteur .venv\Scripts\python.exe introuvable.
popd
if not defined ANNOTATION_NO_PAUSE pause
exit /b 1
