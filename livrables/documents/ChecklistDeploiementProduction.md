# Checklist avant déploiement en production

Les 340 tests locaux réussis et la recette vLLM sont des preuves techniques ; les cases ci-dessous restent à remplir pour chaque version candidate.

Cocher uniquement après vérification et conserver les preuves (liens, rapports, mesures) avec la fiche de déploiement. Un point non applicable doit être justifié. Une case vide signifie « non vérifié ».

Les contrôles fonctionnels sont à exécuter sur un environnement de validation représentatif de la production, puis à confirmer par un contrôle rapide après déploiement. La version candidate sera évaluée à partir des contrôles et des preuves renseignés ci-dessous.

## 1. Identifier la version et les critères d'acceptation

| Information | Valeur à renseigner |
| --- | --- |
| Message/commentaire du commit | Commentaire clair et concis résumant les modifications apportées |
| Cible locale de validation ; URL de production à renseigner séparément | vLLM GitLab : http://127.0.0.1:8000/ ; vLLM manuel/GitHub : http://127.0.0.1:8001/ |
| Seuil `/ask` à chaud : X secondes | 5 s |
| Seuil du premier appel à froid : Y secondes | 45 s |
| Protocole de mesure : matériel | CPU : Intel Core i7-13700 / GPU : RTX 5090 / SSD NVMe ; configuration exacte à confirmer sur la cible |

- [ ] Le commit possède un message/commentaire explicite décrivant le changement et sa raison ; la référence de la demande ou de la correction est indiquée si disponible.

## 2. Vérifier le pipeline et les artefacts

- [ ] Le pipeline retenu a abouti : GitLab (`unit_tests`, `build_api`, `deploy_local`) ou GitHub Actions (job `delivery` et toutes ses étapes requises) ; aucun contrôle requis n’est échoué, annulé ou ignoré.
- [ ] Les tests unitaires ont été exécutés et ont abouti.
- [ ] L'image construite et l'image exécutée correspondent.
- [ ] Les données de la livraison, le run entraîné et ses métriques sont identifiés séparément ; les nouveaux exports locaux ne sont pas présentés comme les données des anciens runs.
- [ ] Les dépendances sont verrouillées et la construction utilise les fichiers de configuration attendus (`Dockerfile`, `uv.lock`, fichiers Compose).
- [ ] Aucun secret, corpus sensible ou poids de modèle n'a été ajouté par erreur à l'image ou au dépôt.

Preuves : URL du pipeline, résultats des jobs, SHA et identifiant de l'image : …

## 3. Vérifier la configuration et les ressources

- [ ] La configuration effective correspond à la cible : ports, CPU/GPU, mémoire, versions de modèles autorisées.
- [ ] Le moteur de déploiement est vLLM : politique servie, image vLLM, modèle BF16 fusionné et `export_manifest.json` vérifiés ; `compose.yaml` et `compose.vllm.yaml` constituent la configuration commune aux deux CI.
- [ ] Le job utilise la livraison du commit testé, transférée par `docker cp` et vérifiée avant fusion ; aucun chemin interne au runner Docker n’est supposé montable sur l’hôte.
- [ ] Le chargement réel des modèles fonctionne sur le matériel cible, sans téléchargement imprévu ni manque de mémoire GPU/RAM.
- [ ] Le volume d'audit est persistant et accessible en écriture ; l'espace disque disponible couvre les modèles et les journaux.
- [ ] Les secrets sont injectés par le mécanisme prévu et absents des sorties de diagnostic partagées.

Preuves : configuration expurgée des secrets, identifiants des volumes et résultats des contrôles : …

## 4. Vérifier que l'API répond réellement

- [ ] Le service démarre et reste stable ; les journaux de démarrage ne présentent pas d'erreur bloquante.
- [ ] `GET /` répond en HTTP 200 depuis le réseau client prévu ; les chemins et ports exposés sont corrects.
- [ ] Le contrat de l'API est consultable via `/docs` sur l'environnement de validation.
- [ ] `POST /ask` répond en HTTP 200 avec une réponse non vide et conforme au contrat, pour chaque couple tâche/version destiné à être exposé (`triage` ou `medical_question` ; `baseline`, `sft`, `sft_dpo` selon le périmètre).
- [ ] Pour une instance vLLM, les deux tâches sont testées avec la politique unique servie ; demander une autre version renvoie HTTP 503.
- [ ] Les requêtes invalides (question vide, tâche/version inconnue, paramètres hors limites) sont rejetées avec un statut et un message adaptés, sans erreur interne ni fuite d'information.

Preuves : date, URL cible, requêtes synthétiques, statuts et réponses expurgées : …

## 5. Valider la robustesse et la qualité

- [ ] `POST /test_robustesse` a été exécuté pour chaque version exposée avec les scénarios de `src/api/configuration/robustness_cases.json`.
- [ ] Le bilan indique `passed=true`, `failed=0` et `succeeded=total` ; le nombre de cas est non nul et correspond à la suite attendue.
- [ ] Chaque résultat a été examiné ; aucune réponse incorrecte n'est masquée par un succès HTTP global.
- [ ] Le rapport conserve `suite_version`, `suite_sha256`, la version du modèle, la durée et les résultats détaillés, avec le SHA de l'application.
- [ ] Pour un usage médical réel, une évaluation indépendante et une revue humaine compétente ont validé le périmètre d'utilisation, les erreurs critiques et les limites communiquées aux utilisateurs.

Les tests automatiques de robustesse portent surtout sur le format et la priorité. Ils ne constituent pas une validation clinique ; les cas historiques ne sont pas garantis indépendants de l'entraînement.

Preuves : rapport de robustesse, comparaison et compte rendu de revue : …

## 6. Vérifier que `/ask` répond sous 5 secondes

- [ ] Les mesures utilisent le matériel et la configuration de production, avec un jeu de questions représentatif.
- [ ] Le premier appel après redémarrage est mesuré séparément : sa durée totale est inférieure à 45 secondes, chargement des poids compris.
- [ ] Après préchauffage, N appels sont mesurés de bout en bout côté client, avec C requêtes simultanées ; les statuts, erreurs et délais dépassés sont conservés.
- [ ] Le budget de génération et `limit_reached` sont enregistrés ; les réponses complètes sont distinguées des réponses arrêtées par le budget. Les cinq mesures à 64 tokens ne remplacent pas cette campagne.
- [ ] Chaque appel à chaud du protocole répond en moins de 5 secondes ; aucun délai dépassé ni échec n'est exclu du bilan.

| Tâche / version | N / C | À froid (s) | Maximum à chaud (s) | Erreurs / délais dépassés | Validé |
| --- | --- | --- | --- | --- | --- | --- |
| … | … | … | … | … | … | … |

## 7. Vérifier la traçabilité et la protection des logs

- [ ] Une requête réussie et une requête en erreur sont retrouvables dans les journaux via leur `request_id` ; les horodatages permettent de reconstituer leur déroulement.
- [ ] Les événements permettent d'identifier la tâche, la version et les empreintes des modèles, les durées, le résultat et les erreurs ; le SHA applicatif est rattachable au déploiement.
- [ ] `GET /logs` fonctionne avec l'autorisation prévue ; un accès sans jeton ou avec un jeton incorrect est refusé. `API_AUDIT_TOKEN` est configuré et protégé.
- [ ] `GET /logs/integrity` est exécuté avec autorisation et ne signale aucune rupture de la chaîne d'empreintes.

Preuves : identifiants de requêtes synthétiques, bilan d'intégrité et référence du test de restauration, sans contenu sensible ni secret : …

## 8. Préparer l'exploitation et le retour arrière

- [ ] Les accès réseau, HTTPS et le contrôle d'accès aux routes exposées sont adaptés au périmètre de production et vérifiés depuis le réseau client.
- [ ] Les critères de retour arrière sont fixés : indisponibilité, erreur critique, échec de robustesse, perte de traçabilité ou dépassement des seuils convenus.
- [ ] La fenêtre de déploiement, la personne responsable et la procédure de reprise sont documentées.
- [ ] Le retour arrière vLLM préserve l’image, la politique et les volumes du modèle fusionné ; un changement de politique ou d’image vLLM fait l’objet d’une recette dédiée.

Preuves : procédure et résultat du test de retour arrière, tableau de surveillance : …

## 9. Décision et contrôle après déploiement

- [ ] Tous les points applicables ont été vérifiés ; les preuves et les éventuelles réserves sont jointes.
- [ ] Le responsable a donné son accord explicite avant le déploiement en production.
- [ ] Après déploiement, l'image et les modèles exécutés correspondent à la version approuvée ; `/`, `/ask` et la création des événements d'audit ont été revérifiés.
- [ ] Pendant la période d'observation convenue, aucune alerte bloquante ni régression de latence ou d'erreur n'est constatée ; sinon, la procédure de retour arrière est appliquée.

| Décision | À renseigner |
| --- | --- |
| Autorisation ou refus de déployer | … |
| Réserves, justification et responsable de résolution | … |
| Nom du valideur et date de l'accord | … |
| Durée d'observation après déploiement | … |
| Résultat des contrôles après déploiement | … |

## Références du projet

- [README : API, traçabilité et déploiement](../../README.md)
- [Pipeline GitLab](../../.gitlab-ci.yml)
- [Workflow GitHub Actions](../../.github/workflows/local.yml)
- [Configuration Docker Compose](../../compose.yaml)
- [Configuration Compose vLLM](../../compose.vllm.yaml)
- [Guide de livraison et recette vLLM](GuideLivraison.md)
- [Scénarios de robustesse](../../src/api/configuration/robustness_cases.json)
- [Rapport technique](RapportTechnique.md)
- [Processus RGPD](ProcessusRGPD.md)
