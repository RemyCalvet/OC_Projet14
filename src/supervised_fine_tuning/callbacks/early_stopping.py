"""Arrêt SFT sur validation sans progrès ou plateau d'apprentissage."""

import math
from collections import deque

from transformers import TrainerCallback


class ArretAnticipe(TrainerCallback):
    """Comparer les pertes enregistrées, sans lancer de passage supplémentaire.

    La patience validation compte des évaluations. La patience train compte des
    mises à jour de l'optimiseur depuis la dernière amélioration significative
    d'une moyenne de fenetre_train mesures. Les deltas sont absolus.
    """

    def __init__(
        self,
        patience_validation=3,
        delta_validation=0.001,
        patience_train=150,
        fenetre_train=50,
        delta_train=0.001,
        min_steps=100,
    ):
        for name, value in {
            "patience_validation": patience_validation,
            "patience_train": patience_train,
            "fenetre_train": fenetre_train,
        }.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} doit être un entier positif.")

        if type(min_steps) is not int or min_steps < 0:
            raise ValueError("min_steps doit être un entier positif ou nul.")

        if any(
            not math.isfinite(value) or value < 0
            for value in (delta_validation, delta_train)
        ):
            raise ValueError("Les deltas doivent être finis et positifs ou nuls.")

        self.parametres = dict(
            patience_validation=patience_validation,
            delta_validation=delta_validation,
            patience_train=patience_train,
            fenetre_train=fenetre_train,
            delta_train=delta_train,
            min_steps=min_steps,
        )
        self._reinitialiser()

    def _reinitialiser(self):
        # Réinitialiser les mesures et les compteurs avant une nouvelle expérience.
        self.pertes_train = deque(maxlen=self.parametres["fenetre_train"])
        self.meilleure_validation = None
        self.meilleure_moyenne_train = None
        self.evaluations_sans_progres = 0
        self.etape_progres_train = None
        self.derniere_verification = 0
        self.dernier_log_train = -1
        self.motif = None
        self.etape_arret = None

    def on_train_begin(self, args, state, control, **kwargs):
        """Réinitialiser les compteurs pour une nouvelle exécution du Trainer."""

        self._reinitialiser()

    def _arreter(self, state, control, motif, *, evaluer=False):
        if self.motif is None:
            self.motif, self.etape_arret = motif, state.global_step

            if state.is_world_process_zero:
                print(
                    f"Arrêt anticipé à l'étape {state.global_step} : {motif}",
                    flush=True,
                )

        # Demander l’arrêt et la sauvegarde de l’état du modèle.
        control.should_training_stop = True
        control.should_save = True

        # Un plateau peut survenir entre deux évaluations programmées : évaluer
        # avant de sauvegarder pour permettre la sélection du meilleur checkpoint.
        if evaluer:
            control.should_evaluate = True

        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Compter les validations sans amélioration significative après la période minimale."""

        if self.motif is not None:
            return control

        metrics = metrics or {}

        # Lire la perte de validation : elle mesure les erreurs sur des données non utilisées pour apprendre.
        loss = metrics.get("eval_loss", metrics.get("eval_validation_loss"))

        if loss is None:
            return control

        if not math.isfinite(loss):
            return self._arreter(state, control, "perte de validation non finie")

        if (
            self.meilleure_validation is None
            or loss < self.meilleure_validation - self.parametres["delta_validation"]
        ):
            self.meilleure_validation = loss
            self.evaluations_sans_progres = 0
        elif state.global_step >= self.parametres["min_steps"]:
            self.evaluations_sans_progres += 1

        # Arrêter si trop d’évaluations se sont succédé sans progrès suffisant.
        if self.evaluations_sans_progres >= self.parametres["patience_validation"]:
            return self._arreter(
                state, control, "validation sans amélioration significative"
            )

        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Surveiller le plateau des pertes train par fenêtre de mesures."""

        loss = (logs or {}).get("loss")

        if (
            loss is None
            or self.motif is not None
            or state.global_step <= self.dernier_log_train
        ):
            return control

        self.dernier_log_train = state.global_step

        if not math.isfinite(loss):
            return self._arreter(
                state, control, "perte d'entraînement non finie", evaluer=True
            )

        self.pertes_train.append(loss)

        if (
            state.global_step < self.parametres["min_steps"]
            or len(self.pertes_train) < self.parametres["fenetre_train"]
            or state.global_step - self.derniere_verification
            < self.parametres["fenetre_train"]
        ):
            return control

        self.derniere_verification = state.global_step

        # Lisser les dernières pertes pour ne pas arrêter sur une fluctuation isolée.
        moyenne = math.fsum(self.pertes_train) / len(self.pertes_train)

        if (
            self.meilleure_moyenne_train is None
            or moyenne < self.meilleure_moyenne_train - self.parametres["delta_train"]
        ):
            self.meilleure_moyenne_train = moyenne
            self.etape_progres_train = state.global_step
        elif (
            state.global_step - self.etape_progres_train
            >= self.parametres["patience_train"]
        ):
            return self._arreter(
                state, control, "plateau de la perte d'entraînement", evaluer=True
            )

        return control

    def bilan(self):
        """Retourner les critères et le motif d’arrêt pour le rapport reproductible."""

        return {
            "parametres": dict(self.parametres),
            "arret_anticipe": self.motif is not None,
            "motif": self.motif,
            "etape": self.etape_arret,
            "meilleure_validation": self.meilleure_validation,
            "meilleure_moyenne_train": self.meilleure_moyenne_train,
        }
