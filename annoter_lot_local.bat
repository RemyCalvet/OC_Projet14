@echo off
setlocal
rem Lire tout le bloc avant le lancement Python : une edition du .bat pendant
rem l'annotation ne doit pas deplacer la position de lecture de cmd.exe.
(
    rem Se placer dans le projet pour retrouver les chemins locaux.
    pushd "%~dp0"
    if errorlevel 1 exit /b 1

    rem Vérifier que l’interpréteur Python du projet est disponible.
    if not exist ".venv\Scripts\python.exe" (
        echo ERREUR : interpreteur .venv\Scripts\python.exe introuvable.
        popd
        if not defined ANNOTATION_NO_PAUSE pause
        exit /b 1
    )
    rem Lots jusqu'a epuisement ; taille et workers definis dans .env.
    rem Utiliser --once pour un lot, --sequential pour un seul appel a la fois.
    "%~dp0.venv\Scripts\python.exe" -X utf8 -u -m src.feature_engineering.cli.annoter_ollama %*

    rem Conserver un code d’échec et restaurer le dossier de départ si l’annotation échoue.
    if errorlevel 1 (
        popd
        if not defined ANNOTATION_NO_PAUSE pause
        exit /b 1
    )
    popd
    if not defined ANNOTATION_NO_PAUSE pause
    exit /b 0
)
