@echo off
setlocal

rem Se placer dans le projet pour retrouver les sources.
pushd "%~dp0"
if errorlevel 1 exit /b 1

rem Vérifier que l’interpréteur Python du projet est disponible.
if not exist ".venv\Scripts\python.exe" goto missing_python

echo Tirage aleatoire equilibre ; taille configuree dans .env ou par --limit.
echo Tous les fichiers sources sont parcourus pour repartir les candidats.
echo Importer les reponses du lot precedent avant de preparer le suivant.
echo Le fichier de sortie existant ne sera pas remplace.

rem Tirer un lot de cas à annoter et transmettre les options fournies.
"%~dp0.venv\Scripts\python.exe" -m src.feature_engineering.cli.annoter_triage prepare --output data/processed_annotations/lot_manuel.jsonl %*

rem Conserver le résultat avant de revenir au dossier de départ.
set "ANNOTATION_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %ANNOTATION_EXIT_CODE%

:missing_python
echo ERREUR : interpreteur .venv\Scripts\python.exe introuvable.
popd
exit /b 1
