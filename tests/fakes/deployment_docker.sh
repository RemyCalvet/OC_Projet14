#!/bin/sh
# Simuler Docker sans modifier de service ou de volume réels.
printf 'image=%s|runs=%s|merged=%s|server=%s|policy=%s|%s\n' "${API_IMAGE:-}" "${RUNS_VOLUME:-}" "${MERGED_VOLUME:-}" "${VLLM_IMAGE:-}" "${VLLM_POLICY:-}" "$*" >> "$DEPLOY_LOG"
case "$*" in
  'compose '*config*'--quiet'*) [ "${FAIL_PREFLIGHT:-0}" != 1 ] ;;
  'compose '*' ps -a -q api') [ "${NO_PREVIOUS:-0}" = 1 ] || printf 'previous-api\n' ;;
  'compose '*' ps -a -q vllm') [ "${NO_PREVIOUS:-0}" = 1 ] || printf 'previous-vllm\n' ;;
  inspect*Config.Image*previous-api*) printf 'previous-image\n' ;;
  inspect*Config.Image*previous-vllm*) printf 'previous-vllm-image\n' ;;
  inspect*Config.Env*) printf 'API_VLLM_POLICY=sft\n' ;;
  inspect*Mounts*previous-api*) printf 'previous-runs\n' ;;
  inspect*Mounts*previous-vllm*) printf 'previous-merged\n' ;;
  inspect*State.ExitCode*) printf '%s\n' "${FAIL_DELIVERY:-0}" ;;
  create*) printf 'delivery-container\n' ;;
  'compose '*export_vllm*) [ "${FAIL_MERGE:-0}" != 1 ] ;;
  'compose '*' up -d'*) [ "${FAIL_START:-0}" != 1 ] || [ "$API_IMAGE" = previous-image ] ;;
  'compose '*smoke_test*) [ "${FAIL_SMOKE:-0}" != 1 ] ;;
esac
exit_status=$?
# Les requêtes d'identifiants sans service sont des lectures réussies, même si elles renvoient le vide.
case "$*" in
  'compose '*' ps -a -q '*) exit 0 ;;
esac
exit "$exit_status"
