#!/bin/sh
set -eu

# Le cache HF récent peut placer un blob hors du sous-dossier du modèle.
# Monter le hub parent permet de suivre ces liens, sans copier les autres modèles.
source_model="/source/$1"
destination="$2"
mkdir -p "$destination"
cp -a "$source_model/." "$destination/"

# Conserver les liens snapshot -> blobs locaux et matérialiser uniquement les
# blobs qui pointent vers le stockage partagé. Aucun doublement du poids par snapshot.
for blob in "$source_model"/blobs/*; do
  [ -L "$blob" ] || continue
  resolved="$(readlink -f "$blob")"

  # Refuser un lien qui pointerait en dehors du cache monté.
  case "$resolved" in
    /source/*) ;;
    *) echo 'Un lien du cache sort du hub monte.' >&2; exit 1 ;;
  esac

  # Copier la cible du lien dans un fichier provisoire avant de la publier.
  target="$destination/blobs/${blob##*/}"
  cp -L "$blob" "$target.copying"
  mv -f "$target.copying" "$target"
done
