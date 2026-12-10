"""Tirage aléatoire équilibré des lignes encore absentes du référentiel."""

import random

from .annotation_identity import AnnotationIdentity


class AnnotationSampler:
    """Séparer la sélection des candidats des contrôles et écritures du workflow."""

    def __init__(self, audit, repository):
        self.audit = audit
        self.repository = repository

    def sample(self, limit, seed):
        """Retourner les lignes sélectionnées et les compteurs de tout le parcours.

        Un réservoir par corpus donne une chance uniforme à chaque ligne éligible
        sans charger tous les textes. Le tirage final équilibre les corpus.
        """

        # Préparer un tirage aléatoire reproductible à partir de la graine choisie.
        rng = random.Random(seed)
        reservoirs, candidates, stale, counts = self._collect(limit, rng)
        jobs = self._draw(reservoirs, limit, rng)

        return {"nombre": len(jobs), "deja_examinees": counts,
                "annotations_obsoletes": stale,
                "portee_compteurs": "Tous les enregistrements des sources auditées.",
                "echantillonnage": {
                    "strategie": "aleatoire_equilibre_par_dataset", "seed": seed,
                    "candidats_par_dataset": candidates,
                    "selection_par_dataset": {
                        name: sum(job["identite"]["dataset"] == name for job in jobs)
                        for name in self.audit.datasets}},
                "enregistrements": jobs}

    def _collect(self, limit, rng):
        """Parcourir tous les fichiers ; exclure les annotations présentes ou obsolètes."""

        reservoirs, candidates, stale = {}, {}, []
        counts = {"ia": 0, "ok": 0, "obsolete": 0}

        for name, dataset, path, _ in self.audit.files():
            if name == "UltraMedical-Preference":
                continue

            for _, row, identity in AnnotationIdentity.iterate_records(name, dataset, path):
                state = self.repository.state(identity)

                if state == "absente":
                    candidates[name] = candidates.get(name, 0) + 1
                    self._offer(reservoirs.setdefault(name, []),
                                {"identite": identity, "enregistrement": row},
                                candidates[name], limit, rng)
                else:
                    counts[state] += 1

                    if state == "obsolete" and len(stale) < 100:
                        stale.append(identity)

        return reservoirs, candidates, stale, counts

    @staticmethod
    def _offer(reservoir, job, seen, limit, rng):
        """Garder au plus limit lignes ; une nouvelle ligne a une chance limit/seen."""

        if len(reservoir) < limit:
            reservoir.append(job)
        else:
            position = rng.randrange(seen)

            if position < limit:
                reservoir[position] = job

    @staticmethod
    def _draw(reservoirs, limit, rng):
        """Prendre une ligne par corpus disponible, puis mélanger le lot final."""

        jobs = []

        for reservoir in reservoirs.values():
            rng.shuffle(reservoir)

        while len(jobs) < limit:
            available = [name for name, rows in reservoirs.items() if rows]

            if not available:
                break

            rng.shuffle(available)

            for name in available:
                jobs.append(reservoirs[name].pop())

                if len(jobs) == limit:
                    break

        rng.shuffle(jobs)

        return jobs
