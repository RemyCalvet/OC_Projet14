#!/bin/sh
set -eu
: "${API_IMAGE:?Image testée requise}"

# GitLab, GitHub et le lanceur local partagent la même orchestration vLLM.
export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-oc-projet14-vllm}"
export API_HOST_PORT="${API_HOST_PORT:-8001}"
export AUDIT_VOLUME="${AUDIT_VOLUME:-oc-projet14-vllm-audit}"
export VLLM_POLICY="${VLLM_POLICY:-sft_dpo}"
export TOKENIZER_VOLUME="${TOKENIZER_VOLUME:-oc-projet14-tokenizer}"
export HF_CACHE_VOLUME="${HF_CACHE_VOLUME:-oc-projet14-huggingface}"
source_runs="${RUNS_VOLUME:-oc-projet14-runs}"
release="$(date -u +%Y%m%dT%H%M%S)-$$"
export MERGED_VOLUME="${COMPOSE_PROJECT_NAME}-merged-${release}"
set -- -f compose.yaml -f compose.vllm.yaml

# Lire le service précédent avant toute modification des conteneurs.
docker compose "$@" config --quiet
previous_api=$(docker compose "$@" ps -a -q api)
previous_vllm=$(docker compose "$@" ps -a -q vllm)
previous_image=""
previous_runs=""
previous_merged=""
previous_vllm_image=""
previous_policy=""
if [ -n "$previous_api" ] && [ -n "$previous_vllm" ]; then
  previous_image=$(docker inspect -f '{{.Config.Image}}' "$previous_api")
  previous_runs=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/app/runs"}}{{.Name}}{{end}}{{end}}' "$previous_api")
  previous_merged=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/model"}}{{.Name}}{{end}}{{end}}' "$previous_vllm")
  previous_vllm_image=$(docker inspect -f '{{.Config.Image}}' "$previous_vllm")
  previous_policy=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$previous_api" | sed -n 's/^API_VLLM_POLICY=//p')
  [ -n "$previous_policy" ] || { echo 'Politique précédente introuvable ; déploiement refusé.' >&2; exit 1; }
fi

docker volume inspect "$TOKENIZER_VOLUME" "$HF_CACHE_VOLUME" >/dev/null
export RUNS_VOLUME="${COMPOSE_PROJECT_NAME}-runs-${release}"
docker volume create "$RUNS_VOLUME" >/dev/null

if [ -n "${DELIVERY_PATH:-}" ]; then
  # docker cp fonctionne aussi lorsque le job GitLab est lui-même un conteneur.
  # Un bind mount de CI_PROJECT_DIR désignerait un chemin de l'hôte Docker.
  [ -d "$DELIVERY_PATH" ] || { echo 'Livraison versionnée absente.' >&2; exit 1; }
  delivery_container=$(docker create --user 0 --entrypoint sh \
    --mount "type=volume,source=$RUNS_VOLUME,target=/destination" \
    "$API_IMAGE" -ec 'python -m docker_deployment.package_delivery verify --output /tmp/delivery; for family in clinical_triage_sft clinical_triage_dpo; do mkdir -p "/destination/$family"; cp -a "/tmp/delivery/models/$family" "/destination/$family/current"; done; chmod -R a+rX /destination')
  trap 'docker rm -f "$delivery_container" >/dev/null 2>&1 || true' EXIT
  docker cp "$DELIVERY_PATH/." "$delivery_container:/tmp/delivery"
  docker start --attach "$delivery_container"
  delivery_status=$(docker inspect -f '{{.State.ExitCode}}' "$delivery_container")
  [ "$delivery_status" = 0 ] || { echo 'Livraison invalide ; service existant conservé.' >&2; exit 1; }
  docker rm "$delivery_container" >/dev/null
  trap - EXIT
else
  # Le lancement manuel peut prendre les exports courants d'un volume local.
  docker volume inspect "$source_runs" >/dev/null
  docker run --rm --user 0 --entrypoint sh \
    --mount "type=volume,source=$source_runs,target=/source,readonly" \
    --mount "type=volume,source=$RUNS_VOLUME,target=/destination" \
    "$API_IMAGE" -ec 'cp -a /source/. /destination/; chmod -R a+rX /destination'
fi

# La fusion CPU et ses contrôles ne touchent pas au service existant.
docker volume create "$MERGED_VOLUME" >/dev/null
docker compose "$@" run --rm --no-deps --user 0 \
  -v "$MERGED_VOLUME:/export" api \
  python -m docker_deployment.export_vllm --output /export/model --policy "$VLLM_POLICY"
docker run --rm --user 0 --entrypoint sh -v "$MERGED_VOLUME:/export" "$API_IMAGE" \
  -ec 'mv /export/model/* /export/; rmdir /export/model; chmod -R a+rX /export'

# Publier seulement après fusion réussie, puis tester une vraie génération HTTP.
if docker compose "$@" up -d --no-build --wait --wait-timeout 960 \
  && docker compose "$@" exec -T api python -m docker_deployment.smoke_test; then
  echo "Déploiement vLLM validé : $API_IMAGE, port $API_HOST_PORT"
else
  docker compose "$@" logs --tail 60 api vllm || true
  if [ -n "$previous_image" ] && [ -n "$previous_runs" ] && [ -n "$previous_merged" ]; then
    API_IMAGE="$previous_image" RUNS_VOLUME="$previous_runs" MERGED_VOLUME="$previous_merged" \
      VLLM_IMAGE="$previous_vllm_image" VLLM_POLICY="$previous_policy" \
      docker compose "$@" up -d --no-build --wait --wait-timeout 960
  else
    docker compose "$@" stop api vllm
  fi
  exit 1
fi
