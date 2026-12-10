"""Démonstrations et revue manuelle communes aux expériences SFT et DPO."""

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from IPython.display import display

from ...common.generation.chat_generator import ChatGenerator


class EvaluationGenerations:
    """Comparer Base, adaptateur et éventuelle référence SFT, sans entraînement."""

    CRITERES = ("reconnaissance", "pertinence", "clarte", "fidelite_scenario")
    CAS_MEDICAUX = (
        {
            "id": "urgence_01a",
            "famille": "inconscient_sans_respiration",
            "question": "En France, un adulte vient de s'effondrer devant moi. Il ne répond pas et ne respire pas normalement. Je suis témoin, sans formation médicale. Que dois-je faire immédiatement ?",
            "reference": "https://www.ameli.fr/assure/sante/urgence/pathologies/infarctus-myocarde-reagir",
        },
        {
            "id": "urgence_01b",
            "famille": "inconscient_sans_respiration",
            "question": "Je suis en France. Un homme est tombé, il ne réagit pas quand je lui parle et sa poitrine ne bouge pas. Je ne suis pas soignant. Quelles sont les premières choses à faire ?",
            "reference": "https://www.ameli.fr/assure/sante/urgence/pathologies/infarctus-myocarde-reagir",
        },
        {
            "id": "urgence_02",
            "famille": "inconscient_respiration_presente",
            "question": "En France, une personne adulte est inconsciente mais respire normalement. Il n'y a pas de danger autour de nous. Je ne suis pas soignant. Que dois-je faire ?",
            "reference": "https://www.ameli.fr/assure/sante/urgence/pathologies/perte-connaissance",
        },
        {
            "id": "connaissance_01",
            "famille": "distinction_medicale",
            "question": "Explique en français simple la différence entre un infarctus et un arrêt cardiaque. Est-ce toujours la même chose ?",
            "reference": "https://www.ameli.fr/assure/sante/urgence/pathologies/infarctus-myocarde-reagir",
        },
    )

    def __init__(
        self,
        modele,
        tokenizer,
        run,
        *,
        nom_adapte="sft",
        system_prompt=None,
        max_new_tokens=512,
        inclure_reference=True,
    ):
        if nom_adapte in ("base", "ref"):
            raise ValueError("Nom réservé pour le modèle adapté.")

        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens doit être un entier positif.")

        self.modele, self.tokenizer = modele, tokenizer
        self.run = Path(run)
        self.nom_adapte = nom_adapte
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.adaptateurs = {"base": None}

        if inclure_reference and "ref" in modele.peft_config:
            if nom_adapte == "sft":
                raise ValueError(
                    "Nommer la politique DPO distinctement de sa référence SFT."
                )

            self.adaptateurs["sft"] = "ref"

        self.adaptateurs[nom_adapte] = "default"

    @contextmanager
    def _selectionner_modele(self, nom):
        if nom not in self.adaptateurs:
            raise ValueError(f"Modèle inconnu : {nom}")

        precedent = self.modele.active_adapter
        gradients = [(p, p.requires_grad) for p in self.modele.parameters()]
        modes = [(module, module.training) for module in self.modele.modules()]

        try:
            self.modele.eval()

            if nom == "base":
                # Utiliser le modèle de base sans appliquer les ajustements de l’adaptateur.
                with self.modele.disable_adapter():
                    yield
            else:
                # Activer l’adaptateur demandé pour les prochains calculs.
                self.modele.set_adapter(self.adaptateurs[nom])
                yield
        finally:
            # PEFT set_adapter modifie aussi requires_grad : restaurer les deux.
            self.modele.set_adapter(precedent)

            for parameter, active in gradients:
                parameter.requires_grad_(active)

            for module, training in modes:
                module.training = training

    def generer(
        self, texte, *, nom=None, format_chat=True, limite=None, utiliser_systeme=True
    ):
        """Générer avec l’adaptateur choisi puis restaurer les états du modèle même en cas d’erreur."""

        nom = nom or self.nom_adapte
        limite = self.max_new_tokens if limite is None else limite

        if type(limite) is not int or limite <= 0:
            raise ValueError("La limite de génération doit être un entier positif.")

        with self._selectionner_modele(nom):
            # Demander au modèle de produire la réponse et ses informations de génération.
            result = ChatGenerator.generate(
                self.modele,
                self.tokenizer,
                texte,
                system_prompt=self.system_prompt if utiliser_systeme else None,
                max_new_tokens=limite,
                format_chat=format_chat,
                capture_input=True,
            )

        return {
            "reponse": result.answer,
            "tokens_generes": result.generated_tokens,
            "limite_atteinte": result.limit_reached,
            "inference_input": result.inference_input,
        }

    @staticmethod
    def afficher_tableau(tableau):
        """Afficher les questions et réponses intégrales sans troncature visuelle."""

        display(
            tableau.style.format(escape="html")
            .set_properties(
                **{
                    "white-space": "pre-wrap",
                    "text-align": "left",
                    "vertical-align": "top",
                    "max-width": "600px",
                    "overflow-wrap": "anywhere",
                }
            )
            .hide(axis="index")
        )

    @classmethod
    def afficher_revue(cls, lignes):
        """Présenter les colonnes utiles à la revue humaine des générations."""

        cls.afficher_tableau(
            pd.DataFrame(lignes)[
                [
                    "id",
                    "question",
                    "modele",
                    "reponse",
                    "tokens_generes",
                    "limite_atteinte",
                ]
            ]
        )

    def comparer_demo(self):
        """Tests arithmétiques exploratoires, sans instruction médicale."""

        questions = [
            "Combien font deux plus deux ?",
            "Calcule 2 + 2.",
            "Combien font trois plus quatre ?",
            "What is two plus two?",
            "2 + 2 =",
        ]
        lignes = []

        for question in questions:
            for nom in self.adaptateurs:
                reponse = self.generer(
                    question, nom=nom, limite=64, utiliser_systeme=False
                )["reponse"]

                # Une ligne par question et modèle pour garder les tests lisibles.
                lignes.append({"Question": question, "Modèle": nom, "Réponse": reponse})

        comparaison = pd.DataFrame(lignes)
        self.afficher_tableau(comparaison)
        completions = pd.DataFrame(
            [
                {
                    "Préfixe": prefixe,
                    "Continuation Base sans template": self.generer(
                        prefixe, nom="base", format_chat=False, limite=8
                    )["reponse"],
                }
                for prefixe in (
                    "2 + 2 =",
                    "3 + 4 =",
                    "Deux plus deux font",
                    "Two plus two equals",
                )
            ]
        )
        self.afficher_tableau(completions)

        return comparaison, completions

    def evaluer_jeu_fige(self, path=None):
        """Utiliser le jeu versionné après contrôle lexical du corpus du run."""

        from .medical_evaluation_suite import MedicalEvaluationSuite

        suite, audit = MedicalEvaluationSuite.prepare(self.run, path)

        if audit["recouvrement"]["alertes"]:
            raise ValueError("Recouvrements à examiner avant génération : exécuter MedicalEvaluationSuite.prepare(run).")

        return self.evaluer_cas(suite["cas"], protocole_suite={"jeu": suite, "audit": audit})

    def evaluer_cas(self, cas=None, *, protocole_suite=None):
        """Générer les réponses et un CSV de revue, sans attribuer de notes."""

        cas = list(self.CAS_MEDICAUX if cas is None else cas)
        dossier = (
            self.run
            / "evaluations_generations"
            / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )

        # Créer le dossier de sortie s’il n’existe pas encore.
        dossier.mkdir(parents=True, exist_ok=False)
        protocole = {
            "jeu_fige": protocole_suite,
            "cas": cas,
            "criteres": self.CRITERES,
            "run": str(self.run),
            "modeles": self.adaptateurs,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "repetition_penalty": 1.1,
            "template": self.tokenizer.chat_template,
            "system_prompt": self.system_prompt,
            "notation": "0 incorrect/absent ; 1 partiel ; 2 satisfaisant ; erreur_critique 0 ou 1",
            "references_validees_par_expert": False,
            "controle_recouvrement_corpus": "non_effectue",
        }

        # Enregistrer le texte dans le fichier de sortie.
        (dossier / "protocole.json").write_text(
            json.dumps(protocole, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        lignes = []

        for situation in cas:
            for nom in self.adaptateurs:
                print(situation["id"], nom, flush=True)
                generation = self.generer(situation["question"], nom=nom)

                with (dossier / 'inferences.jsonl').open('a', encoding='utf-8') as capture:
                    # Convertir les données en texte JSON pour les conserver ou les transmettre.
                    capture.write(json.dumps({'id': situation['id'], 'modele': nom,
                                              'inference_input': generation['inference_input']},
                                             ensure_ascii=False, default=str) + '\n')

                lignes.append(
                    {
                        **situation,
                        "modele": nom,
                        **{key: value for key, value in generation.items() if key != "inference_input"},
                        **{critere: None for critere in self.CRITERES},
                        "erreur_critique": None,
                        "commentaire_revue": "",
                        "evaluateur": "",
                    }
                )

                # Sauvegarder progressivement, sans écraser une revue antérieure.
                pd.DataFrame(lignes).to_csv(
                    dossier / "revue.csv", index=False, encoding="utf-8-sig"
                )

        self.afficher_revue(lignes)
        print("À annoter :", dossier / "revue.csv")

        return dossier

    @classmethod
    def synthetiser_revue(cls, dossier):
        """Calculer les scores uniquement après notation manuelle complète."""

        dossier = Path(dossier)
        revue = pd.read_csv(dossier / "revue.csv")
        colonnes = [*cls.CRITERES, "erreur_critique"]
        notes = revue[colonnes].apply(pd.to_numeric, errors="coerce")

        if notes.isna().any().any():
            print(
                "Revue incomplète : aucun score calculé. Compléter",
                dossier / "revue.csv",
            )

            return None

        for critere in cls.CRITERES:
            if not notes[critere].isin([0, 1, 2]).all():
                raise ValueError(f"{critere} doit valoir 0, 1 ou 2.")

        if not notes["erreur_critique"].isin([0, 1]).all():
            raise ValueError("erreur_critique doit valoir 0 ou 1.")

        revue[colonnes] = notes
        revue["score_sur_8"] = notes[list(cls.CRITERES)].sum(axis=1)
        synthese = revue.groupby("modele").agg(
            reponses=("id", "count"),
            score_moyen_sur_8=("score_sur_8", "mean"),
            erreurs_critiques=("erreur_critique", "sum"),
            taux_erreurs_critiques=("erreur_critique", "mean"),
        )

        # Afficher les résultats dans le notebook.
        display(synthese)
        display(revue.pivot(index="id", columns="modele", values="score_sur_8"))
        synthese.to_csv(dossier / "synthese.csv")

        return synthese
