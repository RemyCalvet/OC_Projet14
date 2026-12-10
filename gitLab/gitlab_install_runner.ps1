# Créer le runner qui exécutera les jobs GitLab et conserver sa configuration dans un volume.
docker run -d --name gitlab-runner --restart unless-stopped -v /var/run/docker.sock:/var/run/docker.sock -v gitlab-runner-config:/etc/gitlab-runner gitlab/gitlab-runner:latest

# Enregistrer le runner en répondant aux questions de GitLab.
docker exec -it gitlab-runner gitlab-runner register

# Autoriser les jobs du runner à utiliser le moteur Docker de la machine.
docker exec gitlab-runner sh -lc 'sed -i "s#volumes = \[\"/cache\"\]#volumes = [\"/var/run/docker.sock:/var/run/docker.sock\", \"/cache\"]#" /etc/gitlab-runner/config.toml'

# Redémarrer le runner pour prendre en compte sa nouvelle configuration.
docker restart gitlab-runner
pause
