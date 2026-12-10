
@echo off
setlocal

rem Définir l’adresse de GitLab, le runner et son image par défaut.
set "GITLAB_URL=http://192.168.1.103"
set "CONTAINER_NAME=gitlab-runner"
set "DOCKER_IMAGE=alpine:latest"

rem Demander le jeton du runner sans l’inscrire dans ce script.
set /p "RUNNER_TOKEN=Runner authentication token : "

rem Enregistrer le runner avec les paramètres choisis.
docker exec %CONTAINER_NAME% gitlab-runner register ^
    --non-interactive ^
    --url "%GITLAB_URL%" ^
    --token "%RUNNER_TOKEN%" ^
    --executor "docker" ^
    --docker-image "%DOCKER_IMAGE%"

if errorlevel 1 (
    echo ERREUR : Echec de l'enregistrement du runner.
    pause
    exit /b 1
)

rem Redémarrer le runner puis vérifier son enregistrement.
docker restart %CONTAINER_NAME%

docker exec %CONTAINER_NAME% gitlab-runner verify

echo Enregistrement termine.
pause
endlocal
