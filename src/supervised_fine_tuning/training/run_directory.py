"""Publication des exports terminés et conservation de leur identité datée."""

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from ...common.files.process_file_lock import ProcessFileLock


class RunDirectory:
    """Entraîner à part, puis remplacer current en conservant l'ancien export."""

    def __init__(self, output):
        self.target = Path(output).resolve()
        self.training_date = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.managed = self.target.name == "current"
        self.published = False
        self.work = (self.target.parent / ".pending" / self.training_date
                     if self.managed else self.target)

        if self.work.exists():
            raise FileExistsError(f"Dossier de résultats déjà présent : {self.work}")

    def create(self):
        """Créer l'espace de travail et y fixer la date UTC de l'entraînement."""

        self.work.mkdir(parents=True, exist_ok=False)

        # Enregistrer le texte dans le fichier de sortie.
        (self.work / "training_date.txt").write_text(self.training_date + "\n", encoding="utf-8", newline="\n")

    @staticmethod
    def _move(source, destination, family):
        family = Path(family).resolve()

        if not source.resolve().is_relative_to(family) or not destination.resolve().is_relative_to(family):
            raise ValueError("Déplacement hors du dossier des runs refusé.")

        # OneDrive, l'indexeur ou un antivirus peuvent retenir un handle Windows
        # brièvement après l'écriture. Ne retenter que ces erreurs de partage.
        for attempt in range(5):
            try:
                source.rename(destination)

                return
            except OSError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 4:
                    raise

                # Attendre avant la prochaine tentative.
                time.sleep(0.25 * 2**attempt)

    @classmethod
    def resume_publish(cls, pending):
        """Publier un export sauvegardé dans .pending sans réentraîner le modèle."""

        pending = Path(pending).resolve()

        if pending.parent.name != ".pending":
            raise ValueError("La reprise attend un dossier de run dans .pending.")

        identity = cls.identity(pending)

        # Transformer le texte JSON en données utilisables par le programme.
        manifest = json.loads((pending / "manifest.json").read_text(encoding="utf-8"))

        if identity != pending.name or manifest.get("training_date") != identity:
            raise ValueError("L'identité du run ne correspond pas au dossier pending.")

        run = cls(pending.parent.parent / "current")
        run.training_date = identity
        run.work = pending

        return run.publish()



    @staticmethod
    def identity(run):
        """Lire la date stable du run, même après son déplacement vers les archives.

        Les anciens exports peuvent conserver cette date dans leur manifeste ;
        le nom current seul ne suffit jamais à identifier un entraînement.
        """

        run = Path(run)
        date = run / "training_date.txt"

        # Lire le contenu du fichier en mémoire.
        value = date.read_text(encoding="utf-8").strip() if date.is_file() else run.name

        if value == "current" and (run / "manifest.json").is_file():
            # Transformer le texte JSON en données utilisables par le programme.
            manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            config = manifest.get("sft_config", manifest.get("dpo_config", {}))
            value = manifest.get("training_date") or str(config.get("output_dir", "")).replace("\\", "/").split("/")[-1]

        if not re.fullmatch(r"\d{8}T\d{12}Z", value):
            raise ValueError(f"Date d'entraînement absente ou invalide : {run}")

        return value

    def publish(self):
        """Publier un export complet sous verrou et archiver le précédent.

        En cas d'échec du déplacement final, remettre l'ancien current en place.
        Un second appel reste sans effet si ce run est toujours le run courant.
        """

        if self.published:
            if self.identity(self.target) != self.training_date:
                raise ValueError("current a été remplacé par un autre entraînement.")

            return self.target

        if not self.managed:
            return self.work

        if not all((self.work / name).is_file() for name in (
            "manifest.json", "bilan.json", "LORA/adapter_config.json")) or not any(
                (self.work / "LORA" / name).is_file()
                for name in ("adapter_model.safetensors", "adapter_model.bin")):
            raise ValueError("Export incomplet : current est conservé.")

        # Empêcher deux processus de modifier ces fichiers en même temps.
        with ProcessFileLock(self.target.parent / ".publish.lock"):
            archive = None

            if self.target.exists():
                previous_date = self.identity(self.target)

                if self.training_date <= previous_date:
                    raise ValueError("Un entraînement plus récent occupe déjà current.")

                archive = self.target.parent / "archives" / previous_date

                # Créer le dossier de sortie s’il n’existe pas encore.
                archive.parent.mkdir(parents=True, exist_ok=True)

                if archive.exists():
                    raise FileExistsError(f"Archive déjà présente : {archive}")

                self._move(self.target, archive, self.target.parent)

            try:
                self._move(self.work, self.target, self.target.parent)
            except OSError:
                if archive is not None:
                    self._move(archive, self.target, self.target.parent)

                raise

        self.published = True

        return self.target

    @staticmethod
    def sft_reference(manifest, root):
        """Retrouver le même SFT après sa rotation de current vers archives."""

        original = Path(manifest["sft_run"])
        family = Path(root) / "runs/clinical_triage_sft"
        identity = manifest.get("sft_run_id", original.name)
        candidates = [original, family / "current", family / "archives" / identity]

        for candidate in candidates:
            if not (candidate / "manifest.json").is_file():
                continue

            if (candidate == original and original.name != "current" and "sft_run_id" not in manifest
                    or RunDirectory.identity(candidate) == identity):
                return candidate

        raise FileNotFoundError(f"SFT de référence introuvable : {identity}")
