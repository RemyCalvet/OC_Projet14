@echo off
setlocal

rem Se placer à la racine du projet pour lire les corpus.
pushd "%~dp0"
if errorlevel 1 exit /b 1

rem Vérifier que l’interpréteur Python du projet est disponible.
if not exist ".venv\Scripts\python.exe" goto missing_python

echo Audit des identifiants et des empreintes des corpus...

rem Contrôler les identifiants et les empreintes sans modifier les corpus.
"%~dp0.venv\Scripts\python.exe" -m src.feature_engineering.cli.annoter_triage audit %*

rem Renvoyer le résultat du contrôle après avoir restauré le dossier de départ.
set "ANNOTATION_EXIT_CODE=%ERRORLEVEL%"
popd
pause
exit /b %ANNOTATION_EXIT_CODE%

:missing_python
echo ERREUR : interpreteur .venv\Scripts\python.exe introuvable.
popd
pause
exit /b 1
