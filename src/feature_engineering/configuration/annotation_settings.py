"""Configuration commune des commandes de préparation et d'annotation."""

import shlex


def configured_positive_integer(env_path, name, default):
    """Lire le fichier .env, puis utiliser le défaut si le paramètre est absent."""

    value = None

    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            key, separator, raw = line.strip().removeprefix("export ").partition("=")

            if separator and key.strip() == name:
                try:
                    tokens = shlex.split(raw, comments=True)
                except ValueError:
                    raise ValueError(f"{name} : valeur .env invalide.") from None

                value = tokens[0] if len(tokens) == 1 else ""

    try:
        size = default if value is None else int(value)
    except ValueError:
        raise ValueError(f"{name} doit être un entier strictement positif.") from None

    if size < 1:
        raise ValueError(f"{name} doit être un entier strictement positif.")

    return size


def configured_batch_size(env_path):
    """Lire la taille des nouveaux lots dans .env, avec un défaut de 100."""

    return configured_positive_integer(env_path, "ANNOTATION_BATCH_SIZE", 100)


def configured_workers(env_path):
    """Lire le nombre maximal de requêtes simultanées ; utiliser 2 en l'absence de configuration."""

    return configured_positive_integer(env_path, "ANNOTATION_WORKERS", 2)


def configured_context(env_path):
    """Lire le contexte transmis à Ollama ; utiliser 32768 en l'absence de configuration."""

    return configured_positive_integer(env_path, "ANNOTATION_CONTEXT_LENGTH", 32768)
