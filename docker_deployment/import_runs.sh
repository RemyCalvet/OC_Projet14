#!/bin/sh
set -eu

# Valider les deux exports avant de modifier le volume.
for family in clinical_triage_sft clinical_triage_dpo; do
  source_run="/source/$family/current"
  for file in manifest.json bilan.json training_date.txt LORA/adapter_config.json; do
    [ -f "$source_run/$file" ] || { echo "Export current incomplet : $source_run/$file" >&2; exit 1; }
  done
  [ -f "$source_run/LORA/adapter_model.safetensors" ] || [ -f "$source_run/LORA/adapter_model.bin" ] || exit 1
  tr -d '\r' < "$source_run/training_date.txt" | grep -Eq '^[0-9]{8}T[0-9]{12}Z$' || exit 1
done

for family in clinical_triage_sft clinical_triage_dpo; do
  source_run="/source/$family/current"

  # Préparer le dossier du modèle et ranger les anciens exports dans les archives.
  destination="/destination/$family"
  mkdir -p "$destination/archives"
  for legacy in "$destination"/*; do
    [ -d "$legacy" ] || continue
    legacy_date=${legacy##*/}
    printf '%s\n' "$legacy_date" | grep -Eq '^[0-9]{8}T[0-9]{12}Z$' || continue
    [ ! -e "$destination/archives/$legacy_date" ] || { echo 'Archive Docker déjà présente.' >&2; exit 1; }
    mv "$legacy" "$destination/archives/$legacy_date"
  done

  # Copier le nouvel export dans un dossier provisoire avant de remplacer le modèle courant.
  stage=$(mktemp -d "$destination/.incoming.XXXXXX")
  trap 'rm -rf "$stage"' EXIT HUP INT TERM
  cp -a "$source_run/manifest.json" "$source_run/bilan.json" "$source_run/training_date.txt" "$stage/"
  cp -a "$source_run/LORA" "$stage/"
  if [ -f "$source_run/chat_template.jinja" ]; then
    cp -a "$source_run/chat_template.jinja" "$stage/"
  fi
  # mktemp cree un dossier 700 ; l'API tourne avec l'UID non root 10001.
  # Normaliser aussi les fichiers copies avec leurs permissions sources.
  chmod -R a+rX "$stage"

  # Comparer les dates pour conserver l’historique et refuser deux contenus différents pour une même date.
  old_date=''
  if [ -d "$destination/current" ]; then
    old_date=$(tr -d '\r\n' < "$destination/current/training_date.txt")
    new_date=$(tr -d '\r\n' < "$stage/training_date.txt")
    printf '%s\n' "$old_date" | grep -Eq '^[0-9]{8}T[0-9]{12}Z$' || exit 1
    if [ "$old_date" = "$new_date" ]; then
      # Migrer les volumes historiques sans remplacer leurs artefacts.
      if [ -d "$destination/current/adapter" ] && [ ! -e "$destination/current/LORA" ]; then
        mv "$stage/LORA" "$stage/adapter"
        diff -qr "$destination/current" "$stage" || { echo 'Même date avec des artefacts différents.' >&2; exit 1; }
        mv "$stage/adapter" "$stage/LORA"
        mv "$destination/current/adapter" "$destination/current/LORA"
      fi
      diff -qr "$destination/current" "$stage" || { echo 'Même date avec des artefacts différents.' >&2; exit 1; }
      # Reparer egalement les volumes importes avant cette normalisation.
      chmod -R a+rX "$destination/current"
      rm -rf "$stage"
      trap - EXIT HUP INT TERM
      continue
    fi
    [ ! -e "$destination/archives/$old_date" ] || { echo 'Archive Docker déjà présente.' >&2; exit 1; }
    mv "$destination/current" "$destination/archives/$old_date"
  fi

  # Publier la copie préparée ; si cela échoue, remettre l’ancien modèle en place.
  if ! mv "$stage" "$destination/current"; then
    if [ -n "$old_date" ] && [ -d "$destination/archives/$old_date" ]; then
      mv "$destination/archives/$old_date" "$destination/current"
    fi
    exit 1
  fi
  trap - EXIT HUP INT TERM
done
