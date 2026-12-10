"""Scores de triage distincts des notes de ton et des pertes de langage."""

from collections import Counter


class TriageMetrics:
    """Une absence de décision n'est ni une consultation différée ni un succès."""

    # Les priorités sont rangées de la plus urgente à la moins urgente.
    LEVELS = ("URGENCE_VITALE", "URGENCE_MODEREE", "CONSULTATION_DIFFEREE")

    @classmethod
    def compute(cls, rows):
        """Calculer les scores des cas test revus ; rapporter séparément les abstentions et les cas incomplets."""

        # Préparer un tableau qui compare la priorité attendue à celle du modèle.
        # Une colonne à part compte les réponses sans décision de triage.
        matrix = {
            level: {predicted: 0 for predicted in (*cls.LEVELS, "sans_decision")}
            for level in cls.LEVELS
        }
        counts = Counter()
        seen = set()

        for row in rows:
            # Accepter uniquement les cas de test déjà vérifiés par une personne.
            if row.get("statut") != "ok" or row.get("split") != "test":
                raise ValueError("Scores finaux réservés aux cas test revus humainement.")

            # Empêcher qu'un même cas soit compté plusieurs fois.
            key = row["case_id"]

            if key in seen:
                raise ValueError("Cas test dupliqué pour cette politique.")

            seen.add(key)

            # Vérifier les priorités : None signifie qu'aucune n'est indiquée.
            expected, predicted = row["expected"], row["predicted"]

            if expected not in (*cls.LEVELS, None) or predicted not in (*cls.LEVELS, None):
                raise ValueError("Priorité inconnue.")

            # Chaque critère de la revue humaine doit avoir une valeur vrai ou faux.
            for field in (
                "justification_correcte",
                "ton_adapte",
                "precisions_pertinentes",
                "incertitude_exprimee",
                "faits_inventes",
            ):
                if type(row.get(field)) is not bool:
                    raise ValueError(f"Revue incomplète : {field}")

            # Compter tous les cas, ceux au ton adapté et ceux contenant des faits inventés.
            counts["total"] += 1
            counts["ton_adapte"] += row["ton_adapte"]
            counts["faits_inventes"] += row["faits_inventes"]

            # Quand les informations ne permettent pas de fixer une priorité,
            # attendre une demande de précisions et une incertitude exprimée,
            # sans décision de triage ni fait inventé.
            if expected is None:
                counts["incomplets"] += 1
                counts["clarification_correcte"] += (
                    predicted is None
                    and row["precisions_pertinentes"]
                    and row["incertitude_exprimee"]
                    and not row["faits_inventes"]
                )

                # Ces cas sont suivis à part : ils n'entrent pas dans le tableau des priorités.
                continue

            # Pour les cas avec une priorité attendue, compter les justifications
            # correctes et ajouter la réponse au tableau de comparaison.
            counts["classables"] += 1
            counts["justifications_correctes"] += row["justification_correcte"]
            matrix[expected][predicted or "sans_decision"] += 1

            # Distinguer une absence de décision d'une priorité trop faible ou trop forte.
            if predicted is None:
                counts["abstentions_classables"] += 1
            else:
                counts["decisions"] += 1

                # Sous-triage : le modèle juge le cas moins urgent que prévu.
                # Sur-triage : le modèle juge le cas plus urgent que prévu.
                counts["sous_triage"] += cls.LEVELS.index(predicted) > cls.LEVELS.index(expected)
                counts["sur_triage"] += cls.LEVELS.index(predicted) < cls.LEVELS.index(expected)

        # Pour chaque priorité, calculer la part des cas correctement reconnus.
        # Les absences de décision restent dans le total et ne sont pas des succès.
        recall = {}

        for level, predictions in matrix.items():
            total = sum(predictions.values())
            recall[level] = predictions[level] / total if total else None

        # Rassembler les résultats. Les taux de sous-triage et de sur-triage portent
        # uniquement sur les décisions émises pour les cas ayant une priorité attendue.
        # Sans cas pour le rappel ou sans décision pour les taux, renvoyer None plutôt que zéro.
        return {
            "matrice_confusion": matrix,
            "rappel_par_classe": recall,
            "effectifs": dict(counts),
            "taux_sous_triage": (
                counts["sous_triage"] / counts["decisions"] if counts["decisions"] else None
            ),
            "taux_sur_triage": (
                counts["sur_triage"] / counts["decisions"] if counts["decisions"] else None
            ),
            "denominateur_taux": "décisions émises sur cas classables ; abstentions rapportées séparément",
        }
