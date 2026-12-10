# Démarrer GitLab avec ses ports réseau et des volumes persistants pour ses données.
docker run -d `
  --hostname 192.168.1.103 `
  --publish 80:80 `
  --publish 443:443 `
  --publish 22:22 `
  --name gitlab `
  --restart always `
  -e GITLAB_OMNIBUS_CONFIG="external_url 'http://192.168.1.103/'" `
  -v gitlab_config:/etc/gitlab `
  -v gitlab_logs:/var/log/gitlab `
  -v gitlab_data:/var/opt/gitlab `
  gitlab/gitlab-ce:latest