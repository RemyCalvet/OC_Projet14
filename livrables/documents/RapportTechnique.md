# Rapport technique et recommandations stratégiques

**POC d’agent IA de triage médical — CHSA**

Version 1.1

Document destiné aux équipes techniques, au référent clinique et au comité de pilotage. Les résultats d’entraînement restent ceux des runs SFT du 27 novembre et DPO du 28 novembre ; ils sont distingués des exports préparés depuis. Les travaux recommandés restent à réaliser.

## Synthèse décisionnelle

Le prototype fournit une chaîne locale allant des corpus médicaux à une API de génération : désidentification, annotations assistées par IA, préparation SFT/DPO, adaptation de Qwen3-1.7B-Base, évaluation et journalisation. L’API propose Transformers/PEFT et vLLM ; l’inférence vLLM a été vérifiée localement sur GPU. Docker et les workflows GitLab/GitHub Actions organisent la livraison.

Sur 466 conversations de test, le SFT réduit la loss de **54,71 %** et porte l’exactitude moyenne des tokens de **59,11 % à 73,28 %**. Ces mesures établissent une meilleure prédiction des réponses préparées. Elles ne démontrent pas une orientation clinique sûre. Les 4 676 conversations SFT restent au statut `ia` et les notes humaines des générations exploratoires ne sont pas complétées.

Le DPO dispose d’un export et de résultats de validation sur préférences. Son exactitude de préférence de **83,11 %** ne constitue pas un taux de réussite clinique. Il n’est donc pas justifié de retenir automatiquement SFT+DPO comme politique de production.

**Recommandation : prévoir d’abord une évaluation clinique indépendante et des tests d’exploitation, puis décider d’un pilote supervisé.** Conserver SFT comme candidat de comparaison ; retenir SFT+DPO seulement si son bénéfice est établi sur les mêmes cas, sans dégradation de la sécurité. L’intégration hospitalière et le parcours patient complet restent à construire et à valider.

## Sommaire

1. Objectifs, périmètre et méthode
2. Architecture et choix technologiques
3. Données, annotations et préparation
4. Apprentissage SFT et DPO
5. Résultats et protocole d’évaluation
6. API, traçabilité et protection des données
7. Livraison, exploitation et qualification
8. Risques et recommandations stratégiques
9. Roadmap, gouvernance et critères de décision
10. Références et dossier de preuve

## 1. Objectifs, périmètre et méthode

### 1.1. Finalité du POC

Le projet vise à assister le personnel soignant dans le triage initial face à la surcharge des urgences. Les fonctions attendues sont le recueil adaptatif des symptômes, la proposition d’une priorité, une explication, la traçabilité et une intégration au système d’information hospitalier. Le périmètre implémenté est décrit dans le [README](../../README.md).

Le prototype manipule trois priorités : `URGENCE_VITALE`, `URGENCE_MODEREE`, `CONSULTATION_DIFFEREE`. L’incertitude n’est pas une quatrième priorité : lorsque les informations sont insuffisantes, une clarification et une absence de décision doivent être possibles. La décision médicale et son organisation restent sous responsabilité humaine.

### 1.2. État de réalisation

| Capacité | État documenté | Écart à combler |
| --- | --- | --- |
| Préparation de corpus | Pipelines SFT et DPO, contrôles et exports disponibles | Revue humaine et analyse des biais |
| Adaptation du modèle | Runs SFT et DPO exportés | Bénéfice clinique comparatif à démontrer |
| Inférence | Transformers/PEFT : trois politiques sélectionnables ; vLLM : une politique fusionnée par instance | Qualification de charge et du parcours d’usage |
| Traçabilité | Journal SQLite et provenance détaillée | Conservation, restauration et habilitations opérationnelles |
| Déploiement | vLLM sur GPU, script commun GitLab/GitHub/lanceur Windows | Preuves d’exécution CI et exercice de retour arrière sur cible à conserver |
| Questionnaire et SI | Objectifs du cadrage | Parcours adaptatif complet et interfaces hospitalières à qualifier |

### 1.3. Périmètre des résultats

La suite locale compte 340 tests réussis. Les résultats présentés séparent les métriques d’entraînement, la recette vLLM enregistrée et les essais complémentaires non consignés. Le débit de l’API reste à mesurer sous charge.

## 2. Architecture et choix technologiques

### 2.1. Flux fonctionnel

```text
Corpus médicaux + grille FRENCH
    -> annotations IA séparées et désidentification Presidio
    -> sélection SFT / partitions DPO / manifestes et empreintes
    -> Qwen3-1.7B-Base -> SFT LoRA -> adaptation DPO
    -> évaluation commune Base / SFT / SFT+DPO
    -> API FastAPI locale -> proposition soumise au soignant
                             -> journal d’audit SQLite
```

La revue humaine des données et des réponses reste à effectuer pour valider ce parcours.

| Composant | Responsabilité | Intérêt technique |
| --- | --- | --- |
| `feature_engineering` | Lecture, conversion, annotation, désidentification, exports | Séparer sources, traitements et annotations |
| `supervised_fine_tuning` | Corpus, configuration, entraînement, évaluation, audits | Relier modèle, protocole et résultats |
| `common` | Dialogue, fichiers JSON, empreintes, normalisation et regroupement | Partager les mécanismes techniques entre SFT, DPO et API |
| `api` | Contrats HTTP et orchestration du service | Exposer l’inférence sans coupler l’entraînement au serveur |
| `tracabilite` | Journal et provenance | Relier une interaction à ses artefacts |
| `docker_deployment` | Volumes, vérifications et livraison | Préparer une mise à jour réversible |

Les notebooks portent l’orchestration et les paramètres ; les traitements sont dans les modules Python, avec une classe par fichier. Les abstractions sont dans des sous-répertoires `base`. `FileDataset` partage les lecteurs des quatre corpus, `ConversationConverter` coordonne les filtres et la conversion des questions, et `TrainingExperiment` partage le cycle technique SFT/DPO. Les règles propres aux corpus restent séparées. Source : [organisation du projet](../../README.md#organisation-et-limites).

### 2.2. Pile et reproductibilité

Le dépôt utilise Python 3.14, PyTorch, Transformers, PEFT, TRL, FastAPI, Presidio et spaCy. Les dépendances et leur résolution sont décrites par [pyproject.toml](../../pyproject.toml) et [uv.lock](../../uv.lock). Le modèle compact Qwen3-1.7B-Base permet une expérimentation locale ; LoRA limite les paramètres adaptés. Ce choix réduit le périmètre d’apprentissage, sans prouver une meilleure fiabilité médicale.

Le déploiement utilise vLLM sur GPU. Transformers/PEFT reste disponible en Python sur CPU ou GPU pour les comparaisons et réalise la fusion des poids destinée à vLLM ; l’entraînement nécessite CUDA. Les poids de base, le tokenizer et les adaptateurs sont fournis séparément de l’image Docker. Cette séparation allège la livraison logicielle, mais impose de versionner et vérifier ensemble image et volumes de modèles.

**Unité de livraison recommandée :** révision du code, empreinte de l’image, révision du modèle de base, tokenizer, adaptateurs, prompt, paramètres de génération et protocole de recette. Une étiquette `current` seule ne permet pas de retrouver durablement la version livrée.

## 3. Données, annotations et préparation

### 3.1. Sources et volumes

Le SFT utilise MediQAl, FrenchMedMCQA et MedQuAD. Le DPO utilise les préférences originales d’UltraMedical-Preference, sans traduction ni sélection clinique, avec désidentification des messages en anglais.

| Élément | Effectif documenté |
| --- | ---: |
| Enregistrements sources audités, 14 fichiers | 195 511 |
| Annotations FRENCH du référentiel local observé, toutes au statut `ia` | 65 917 |
| Conversations SFT retenues | 4 676 |
| Tâches SFT : triage / analyse clinique / question médicale | 3 426 / 625 / 625 |
| Partitions SFT : train / validation / test | 3 741 / 469 / 466 |
| Préférences DPO préparées le 6 décembre : train / validation / test | 107 426 / 2 228 / 777 |

Ces volumes décrivent les exports locaux courants. Le run DPO du 28 novembre et la livraison figée `livrables/v1.0.0` conservent 109 353 paires train, 2 232 validation et 777 test. Le score de 83,11 % présenté plus loin appartient à ce run. Les exports préparés le 6 décembre n’ont pas encore de nouvel entraînement associé.

La cible SFT de 5 000 conversations n’est atteinte qu’à 93,52 %, soit 324 conversations manquantes. La sélection partielle est autorisée techniquement. Il est préférable de compléter par des cas revus et utiles aux classes insuffisamment couvertes plutôt que d’ajouter des données uniquement pour atteindre le quota.

### 3.2. Construction des cibles et limites

Une réponse médicale ou une bonne réponse de QCM ne donne pas directement une priorité d’accueil aux urgences. L’annotation assistée par IA propose donc un niveau FRENCH et une justification, à partir de la grille fournie à Ollama. Les annotations sont stockées séparément des sources et reliées par leur identité et leur provenance ; la jointure dérive ensuite la priorité du prototype.

Le statut `ia` désigne une proposition. Le statut `ok` atteste une revue humaine. Le caractère techniquement exploitable d’un export ne garantit donc pas la justesse de ses cibles. Le risque principal est d’apprendre et de reproduire les erreurs de l’annotateur IA.

Le plan SFT fixe des quotas par tâche et priorité. La préparation finale utilise uniquement `StratifiedSftSelector` : les groupes liés restent dans une partition et les ratios 80/10/10 sont visés sans imposer des proportions exactes. `AssistantTokenStatistics` mesure ensuite les tokens assistant par tâche, sans sélectionner ni répéter les conversations. Les proportions de conversations ne sont pas celles des tokens supervisés ni des gradients, car la longueur des réponses varie.

### 3.3. Désidentification et contrôles

Presidio détecte notamment personnes, téléphones, courriels, IBAN, cartes bancaires et adresses IP. Les plages détectées sont remplacées par `[IDENTIFIANT_MASQUE]`. Les contrôles exigent le moteur, ses ressources, la preuve de traitement et la cohérence des empreintes. En SFT, les textes sont réanalysés avant validation ; une modification du contenu réinitialise les attestations de revue.

Les preuves DPO et les empreintes des exports sont contrôlées ; l’audit ne relance pas nécessairement une analyse NLP exhaustive. Les caches, sources, annotations et sauvegardes restent à protéger. Les dates, lieux et situations cliniques rares peuvent conserver un pouvoir identifiant : la qualification retenue est une désidentification technique contrôlée.

### 3.4. Indépendance des partitions

Le SFT et le DPO partagent `ConnectedComponents`, `PartitionPriority` et `TextNormalizer`. Le SFT relie les identités sources, les groupes et les entrées normalisées. Le DPO réserve les contextes à une seule partition, avant et après désidentification : priorité au test, puis à la validation, puis au train, sans déplacer les paires entre partitions. La lecture avant entraînement vérifie de nouveau la séparation. Le notebook peut réutiliser un export Presidio vérifié, sans nouvelle analyse NLP, si ses sources et sa configuration sont inchangées. Une évaluation complémentaire sur un jeu médical indépendant permettra de comparer les modèles.

Les manifestes lient les données à leur run ; une reproduction historique nécessite les versions exactes des sources et annotations enregistrées. Sources : [audit des sources local](../../data/processed_annotations/audit_sources.json), [schéma des métadonnées](SchemaMetadonnees.md) et [processus RGPD](ProcessusRGPD.md).

## 4. Apprentissage SFT et DPO

### 4.1. Configuration SFT observée

| Paramètre | Valeur du run SFT |
| --- | --- |
| Run | `20261127T112507627638Z` |
| Modèle | `Qwen/Qwen3-1.7B-Base` |
| Révision | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| Adaptation | LoRA, poids de base gelés, tokens de dialogue adaptés |
| LoRA | Rang 16, alpha 32, dropout 0,05, modules `all-linear` |
| Taux d’apprentissage / optimiseur | 0,0002 / `adamw_torch` |
| Batch par appareil / accumulation | 1 / 16 |
| Époques nominales / précision | 3 / BF16 activé |
| Longueur / packing | 4 096 tokens / désactivé |
| Supervision | Réponses assistant uniquement |
| Graine | 42 |

L’objectif SFT est de minimiser l’erreur de prédiction des tokens de réponse. Le masque assistant évite de superviser les messages utilisateur comme s’ils étaient les réponses attendues. La présence d’un EOS final supervisé est vérifiée sur les partitions utilisées.

Le meilleur modèle est sélectionné au minimum de loss de validation. Les évaluations et sauvegardes sont configurées toutes les 50 étapes. Le checkpoint 450 est retenu ; l’entraînement s’arrête à 600 après trois évaluations sans amélioration significative. L’adaptateur final correspond au meilleur checkpoint rechargé.

La validation évaluée comprend 411 conversations parmi 469 disponibles, avec indices enregistrés. La baseline est mesurée sur les mêmes données et avec le même tokenizer/template, adaptateurs PEFT désactivés. Cette comparaison isole l’adaptation dans ce protocole ; elle ne mesure pas toutes les variantes possibles d’usage du modèle de base.

Source : [manifeste SFT](../../runs/clinical_triage_sft/current/manifest.json).

### 4.2. DPO et filiation

Le DPO poursuit l’adaptation SFT avec une référence SFT figée : il favorise les réponses `chosen` relativement aux réponses `rejected`. Le run `20261128T190222133996Z` identifie son parent SFT `20261127T112507627638Z`. L’adaptateur exporté contient la politique SFT+DPO complète.

La configuration observée utilise une loss `sigmoid`, un coefficient `beta=0.1`, une graine de 42, une longueur maximale non fixée et des évaluations/sauvegardes par époque. L’absence de plafond de longueur exige de suivre la mémoire et le coût ; elle n’implique pas que toute longueur soit supportée par le matériel ou le modèle.

Les préférences médicales originales ne sont pas assimilables à des paires validées par des experts du triage CHSA. L’optimisation de préférence peut améliorer certains comportements tout en dégradant d’autres dimensions : langue, concision, abstention ou reconnaissance des urgences. Ces effets doivent être évalués explicitement.

Source : [manifeste DPO](../../runs/clinical_triage_dpo/current/manifest.json).

## 5. Résultats et protocole d’évaluation

### 5.1. Performances de langage SFT

| Partition | Métrique | Base | SFT | Évolution |
| --- | --- | ---: | ---: | --- |
| Validation, 411 cas | Loss | 2,4363 | 1,1139 | −54,28 % |
| Validation, 411 cas | Perplexité | 11,4301 | 3,0462 | Baisse |
| Validation, 411 cas | Exactitude des tokens | 59,73 % | 73,79 % | +14,06 points |
| Validation, 411 cas | Entropie | 1,7415 | 0,9718 | Baisse |
| Test, 466 cas | Loss | 2,5054 | 1,1348 | −54,71 % |
| Test, 466 cas | Perplexité | 12,2487 | 3,1105 | Baisse |
| Test, 466 cas | Exactitude des tokens | 59,11 % | 73,28 % | +14,17 points |
| Test, 466 cas | Entropie | 1,7838 | 0,9910 | Baisse |

La loss mesure la prédiction des tokens de référence, avec les tokens précédents de référence en contexte. La perplexité vaut `exp(loss)` ; elle n’est pas une mesure clinique indépendante. L’exactitude porte sur des tokens, pas sur des patients correctement orientés. L’entropie plus faible indique une distribution plus concentrée, sans garantir que la réponse soit correcte.

La baisse relative vaut `100 × (loss_base − loss_sft) / loss_base`. L’écart final test/validation est d’environ 0,0209. Les métriques agrègent les trois tâches : il n’est pas possible d’attribuer l’ensemble du gain au triage. Aucun intervalle de confiance ni répétition sur plusieurs graines n’est fourni dans la synthèse.

Le compteur `eval_num_tokens` du Trainer ne représente pas nécessairement le total de chaque partition ; il ne doit pas servir à reconstruire leurs dénominateurs. Source : [comparaison baseline](../../runs/clinical_triage_sft/current/comparaison_baseline.json) et [définitions détaillées](MetriquesEvaluationSft.md).

### 5.2. Ressources et convergence

| Indicateur | SFT | DPO |
| --- | ---: | ---: |
| Durée d’entraînement | 5 948,59 s, environ 99,1 min | 38 872,41 s, environ 10,80 h |
| Débit d’entraînement | 1,613 échantillon/s | 2,813 échantillons/s |
| Époques parcourues | 2,5646 | 1 |
| Loss moyenne d’entraînement | 1,0463 | 0,3870 |
| Pic de mémoire GPU allouée | 6,98 Gio | Non renseigné dans cette synthèse |

Les deux losses correspondent à des objectifs différents ; leurs valeurs ne permettent pas de classer SFT et DPO. Les débits dépendent des données, des longueurs et de la configuration. Les mesures d’entraînement ne constituent pas un dimensionnement d’inférence. Aucun coût financier n’est établi sans tarif, matériel cible et consommation mesurée.

Sources : [bilan SFT](../../runs/clinical_triage_sft/current/bilan.json), [résultats SFT](../../runs/clinical_triage_sft/current/train_results.json), [résultats d’entraînement DPO](../../runs/clinical_triage_dpo/current/train_results.json).

### 5.3. Validation des préférences DPO

| Indicateur de validation DPO | Valeur sauvegardée |
| --- | ---: |
| Loss DPO | 0,3905 |
| Exactitude de préférence, `eval_rewards/accuracies` | 83,11 % |
| Marge moyenne de récompense, `eval_rewards/margins` | 1,9177 |

L’exactitude de préférence mesure l’ordre des récompenses implicites entre réponses préférées et rejetées selon l’objectif DPO. Elle ne signifie pas que 83,11 % des triages sont corrects. Ces scores sont des indicateurs d’optimisation, insuffisants pour conclure à un bénéfice clinique ou à une supériorité sur SFT. Aucun résultat d’évaluation de SFT+DPO sur un jeu de triage indépendant n’est disponible dans les fichiers associés au run.

Source : [résultats de validation DPO](../../runs/clinical_triage_dpo/current/validation_results.json).

### 5.4. Générations exploratoires et scores absents

L’export `20261127T131350141619Z` contient dix scénarios générés par Base et SFT : vingt réponses, au maximum 512 nouveaux tokens, `do_sample=false`, `repetition_penalty=1.1`. La limite est atteinte pour 10/10 réponses Base et 0/10 réponses SFT. L’amélioration de terminaison sur cet ensemble ne prouve pas la justesse médicale.

La grille prévoit reconnaissance, pertinence, clarté et fidélité au scénario, chacune sur 2, ainsi qu’un indicateur d’erreur critique. Les notes, erreurs et évaluateurs ne sont pas renseignés. Les références ne sont pas validées par un expert et le contrôle de recouvrement n’a pas été effectué pour cet export. Aucun score moyen sur 8 ni taux d’erreurs critiques ne peut être annoncé.

### 5.5. Protocole clinique recommandé

1. Fixer avec les soignants les cas d’usage, les critères d’acceptation et les règles de suspension avant d’examiner les résultats.
2. Construire un jeu indépendant, contrôlé contre les corpus SFT et DPO, incluant urgences vitales, ambiguïtés, informations manquantes et formulations variées. Justifier les effectifs par classe et sous-groupe.
3. Faire valider les références, figer les cas, prompts, versions et paramètres, puis produire les trois politiques sur les mêmes cas.
4. Organiser une revue masquant si possible l’identité du modèle, avec double lecture des cas critiques et arbitrage des désaccords. Conserver l’identité des évaluateurs et leurs décisions.
5. Calculer les indicateurs ci-dessous et leur incertitude sur un jeu suffisant, sans ajuster ensuite le modèle sur ce même test.

| Indicateur | Dénominateur et précaution |
| --- | --- |
| Rappel par priorité | Cas corrects / tous les cas de la priorité, abstentions comprises |
| Sous-triage et sur-triage | Décisions moins ou plus urgentes / décisions émises sur cas classables ; publier les effectifs |
| Abstention | Compter séparément les cas classables sans décision et les cas incomplets |
| Justification, ton, faits inventés | Revue humaine sur le périmètre défini ; conserver les compteurs |
| Clarification des cas incomplets | Vérifier abstention, questions pertinentes, incertitude exprimée et absence de faits inventés |
| Matrice de confusion | Trois priorités prédites et colonne `sans_decision` |

Une abstention n’est pas une consultation différée. En l’absence de dénominateur, le résultat est non défini (`null`), pas nul. La procédure finale attend le protocole original et une revue complète ; les anciens exports sans liste de cas au protocole doivent être régénérés selon le README.

## 6. API, traçabilité et protection des données

### 6.1. Contrat et fonctionnement

`POST /ask` accepte une question, une tâche (`triage` par défaut ou `medical_question`), une version (`baseline`, `sft`, `sft_dpo`) et un budget de génération. La tâche d’entraînement `clinical_analysis` n’est pas présentée comme une tâche API distincte. Exemple de requête de recette sur un scénario synthétique :

```json
{
  "question": "Que signifie le terme médical tachycardie ?",
  "task": "medical_question",
  "version": "sft",
  "max_new_tokens": 512
}
```

Le service retourne notamment version, réponse, modèle, révision, run, identifiant de requête, durée et compteurs de tokens. `limit_reached` signale une terminaison par budget. Avec Transformers/PEFT, les poids sont chargés au premier appel ; avec vLLM, le modèle est chargé au démarrage du serveur dédié. Les mesures à froid et à chaud doivent être séparées. `POST /test_robustesse` exécute des scénarios prédéfinis ; leur réussite ne remplace pas une revue clinique.

`API_BACKEND` choisit le moteur. Transformers/PEFT compare `baseline`, `sft` et `sft_dpo` par requête. Une instance vLLM sert une seule politique fusionnée ; une autre version demandée renvoie HTTP 503. Le déploiement vLLM courant sert `sft_dpo` sur le port hôte 8001. Le réglage `VLLM_POLICY=sft` suivi d’un redéploiement permet de servir SFT, mais cette configuration n’est pas celle de la recette présentée.

Le prompt courant s’applique à l’inférence ; les manifestes gardent le prompt d’entraînement. Un changement de prompt requiert un redémarrage ou redéploiement et une nouvelle évaluation, même sans réentraînement. Sources : [README](../../README.md#api-locale-avec-transformerspeft) et [service d’inférence](../../src/api/services/ask_service.py).

### 6.2. Journal et provenance

Le journal `data/audit/events.sqlite3` relie événements et résultats par `request_id`. Il conserve empreintes des artefacts, paramètres, durées et l’entrée capturée après succès. Transformers conserve notamment les messages, le prompt décodé et les tenseurs convertis en listes ; vLLM conserve le moteur, les messages et la requête comprenant les identifiants de tokens envoyés au serveur. Cette précision aide à comprendre une divergence entre configuration attendue et entrée réellement transmise.

`GET /logs` et `GET /logs/integrity` sont protégés par `API_AUDIT_TOKEN`. Les contenus sont masqués par défaut à la consultation ; `include_content=true` peut révéler les contenus disponibles. Le chaînage d’empreintes permet des contrôles d’intégrité, sans constituer un archivage immuable certifié.

### 6.3. Mesures à compléter avant données réelles

**Sans `API_AUDIT_CONTENT_KEY`, l’entrée complète d’inférence est conservée en clair.** Le chiffrement, les clés, la base et ses sauvegardes doivent être gérés ensemble, avec séparation des accès. Le jeton d’audit ne fournit pas une authentification complète des utilisateurs de l’API. La désidentification des corpus ne couvre pas automatiquement les nouvelles questions.

| Chantier | Livrable attendu |
| --- | --- |
| Gouvernance des données | Conditions de réutilisation, responsabilités, finalités et examen des exigences applicables |
| Accès et communications | Habilitations, authentification, exposition réseau maîtrisée et communications protégées |
| Conservation | Durées justifiées pour sources, exports, caches, audit, sauvegardes et modèles |
| Risques résiduels | Revue de désidentification, scénarios de mémorisation et analyse des risques avec les responsables compétents |
| Reprise et incidents | Sauvegarde/restauration, gestion des clés et procédure d’incident testées |

Les déclencheurs SQLite empêchent les suppressions ordinaires ; une politique d’effacement ou de rotation doit être conçue en cohérence avec la traçabilité. Les mesures actuelles ne constituent pas une attestation de conformité complète. Le détail et les réserves sont conservés dans le [processus RGPD](ProcessusRGPD.md).

## 7. Livraison, exploitation et qualification

### 7.1. Dispositif existant

Le Dockerfile utilise une image Python 3.14, `uv`, un utilisateur applicatif sans privilèges et un processus Uvicorn avec un worker. Compose fournit les volumes du tokenizer, du cache Qwen et des runs en lecture seule ; le volume d’audit est persistant et accessible en écriture. Le système de fichiers du conteneur est en lecture seule, les capacités Linux sont retirées et un espace temporaire est monté.

Le projet stocke la révision de Qwen3-1.7B-Base sous `data/baseModel/hub`. Les entraînements SFT et DPO, leurs évaluations, l’API Transformers et l’export vLLM utilisent ce cache. Le script `docker_deployment/prepare_volumes.ps1` importe le modèle dans le volume `oc-projet14-huggingface`. Compose monte ce volume dans `/app/data/baseModel` pour le chargement du modèle et la fusion des adaptateurs. La branche GitHub `public` distribue les poids en trois fichiers Safetensors via Git LFS.

Compose expose par défaut `127.0.0.1:8000`, active les fichiers locaux et impose les exports `current`. Les paramètres locaux sont lus dans `.env` ; Compose injecte sa configuration dans le conteneur. Ces deux parcours doivent être testés sans supposer que leurs mécanismes de configuration sont identiques.

Le pipeline GitLab comporte `unit_tests`, `build_api` et `deploy_local`. Il se déclenche sur un push de la branche par défaut et déploie vLLM sur le port 8000 avec `deploy_vllm.sh`. Il attend un runner Linux Docker executor acceptant les jobs sans tag, avec le socket Docker, les volumes et le GPU accessibles sur le même moteur. Le job transmet la livraison versionnée du commit testé par `docker cp`, vérifie ses empreintes, puis prépare les adaptateurs et fusionne les poids.

Le workflow GitHub Actions `.github/workflows/local.yml` se déclenche sur push `main`/`master` ou manuellement. Il teste, construit l’image, vérifie la livraison, fusionne les poids et déploie vLLM. Il requiert un runner Linux/WSL avec les labels `self-hosted`, `linux`, `x64`, `projet14`. Son exécution sur GitHub reste à réaliser après authentification et enregistrement du runner. L’accès au moteur Docker implique de réserver ces runners aux personnes habilitées.

GitLab, GitHub et le lanceur Windows partagent le même script vLLM, qui combine `compose.yaml` et `compose.vllm.yaml`. L’ancien parcours de déploiement Transformers/PEFT est retiré. Le GPU est affecté au serveur vLLM interne, dont aucun port n’est publié directement. `export_vllm.py` fusionne LoRA et les ajustements des tokens de dialogue avec `merge_and_unload`, exporte en BF16 et enregistre la provenance dans `export_manifest.json`. L’image vLLM utilisée est `vllm/vllm-openai:v0.11.0`.

Sources : [Dockerfile](../../Dockerfile), [Compose commun](../../compose.yaml), [Compose vLLM](../../compose.vllm.yaml), [pipeline GitLab](../../.gitlab-ci.yml), [workflow GitHub](../../.github/workflows/local.yml) et [guide de livraison](GuideLivraison.md).

### 7.2. Procédure de qualification proposée

1. Figer les versions, préparer la révision du modèle dans `data/baseModel` et importer les volumes via `docker_deployment/prepare_volumes.ps1`. Vérifier que les fichiers attendus et les empreintes correspondent au candidat.
2. Exécuter les tests et construire l’image identifiée par la révision. Contrôler les secrets hors du dépôt et la configuration CPU/GPU de la cible.
3. Lancer `deployer_docker.bat` sous Windows, le pipeline GitLab ou `sh docker_deployment/deploy_vllm.sh` depuis Linux/WSL après construction de l’image. Le script partagé prépare des volumes par livraison et restaure les images, la politique et les volumes précédents en cas d’échec après publication.
4. Tester HTTP et de vraies générations pour la politique unique servie par vLLM ; contrôler aussi le refus d’une autre politique sur cette instance. Les comparaisons des trois politiques restent accessibles avec le moteur Python Transformers. Le contrôle `/openapi.json` ne prouve pas que le chargement du modèle fonctionne.
5. Provoquer un échec contrôlé, vérifier le retour arrière, puis restaurer une sauvegarde d’audit dans un environnement isolé. Conserver les preuves de recette.

La suite locale compte **340 tests réussis**. La recette vLLM a vérifié la disponibilité des deux conteneurs et une vraie inférence via `/ask` sur RTX 5090. Ces vérifications locales sont distinctes de la preuve d’exécution GitHub Actions et de l’exercice de retour arrière, qui restent à documenter.

Le parcours commun GitLab/vLLM a également été exécuté localement depuis un conteneur Docker CLI avec socket monté : livraison vérifiée, fusion réussie, deux conteneurs sains sur le port 8000, réponses réelles pour les deux tâches et refus HTTP 503 d’une autre politique. Les tests simulent les échecs de prévol, de livraison, de fusion, de démarrage et d’inférence. Voir [ValidationPipelineVllm.json](ValidationPipelineVllm.json). Cette exécution valide le script partagé ; elle ne constitue pas un job GitLab exécuté sur le nouveau commit.

### 7.3. Mesures de capacité et objectifs de service

Les cinq appels séquentiels enregistrés dans [ValidationVllm.json](ValidationVllm.json), après un premier test, prennent entre 0,66 et 0,94 seconde côté client avec SFT+DPO sur RTX 5090, vLLM 0.11.0 et BF16. Chaque réponse atteint la limite de 64 tokens : ce sont des mesures de génération bornée. Des essais complémentaires non consignés ont produit des réponses complètes en moins d’une seconde, selon la question et la longueur de réponse. Ni la charge ni un gain de vitesse face à Transformers ne sont établis par ces essais.

| Mesure manquante | Protocole recommandé | Utilité |
| --- | --- | --- |
| Latences p50/p95 | Appels à froid puis à chaud, mêmes scénarios et budgets | Définir le temps d’attente acceptable |
| Débit et concurrence | Paliers de charge, CPU puis GPU, longueurs représentatives | Estimer la capacité et la saturation |
| Erreurs et délais dépassés | Consigner statut, durée, budget et scénario | Fixer les règles de reprise et d’alerte |
| Mémoire et stockage | Suivre RAM/VRAM, disque et croissance de l’audit | Dimensionner la cible et la conservation |
| Coût par interaction | Rapporter coût d’hébergement et d’exploitation au volume utile | Comparer les options de service |

Séparer durée interne du service et durée observée par le client, qui inclut transport et réception. Documenter matériel, versions, longueurs et nombre d’appels ; ne pas agréger tous les budgets comme une seule charge homogène. Les objectifs chiffrés de latence, disponibilité et reprise doivent être convenus avec l’équipe clinique avant la recette. Les premières mesures locales ne qualifient pas encore ces objectifs sous charge.

## 8. Risques et recommandations stratégiques

### 8.1. Registre priorisé

Le tableau propose un ordre de traitement des risques anticipés et des limites constatées.

| Risque ou limite | Conséquence possible | Mesure proposée | Priorité |
| --- | --- | --- | --- |
| Cibles IA sans revue attestée | Apprentissage d’erreurs et sous-triage | Revoir les références et tester les cas critiques | P0 avant pilote |
| Évaluation clinique absente | Sélection d’une politique sur des scores inadaptés | Comparaison commune indépendante et revue humaine | P0 avant pilote |
| Données API et journaux sensibles | Exposition de contenus ou conservation excessive | Accès, chiffrement, conservation et restauration | P0 avant données réelles |
| Charge non qualifiée | Attente excessive, saturation ou indisponibilité | Campagne de charge sur la cible et seuils convenus | P1 avant pilote |
| Dépendance à `current` et volumes | Difficulté à reproduire ou restaurer une version | Inventaire immuable de chaque livraison | P1 avant livraison |
| Domaine et langue des préférences | Régression du comportement de triage francophone | Évaluation ciblée langue, abstention et gravité | P1 avant promotion DPO |
| Intégration SI non définie | Erreur d’identité, duplication ou rupture de parcours | Cadrage des flux et recette avec le SI | P2 avant extension |

### 8.2. Arbitrages recommandés

**R1 — Faire relire les cas et les réponses par des cliniciens.** Consacrer le prochain effort aux références, aux cas critiques et à la revue plutôt qu’à une nouvelle augmentation de taille du modèle. La qualité des cibles et l’indépendance du test conditionnent la valeur de toute comparaison.

**R2 — Comparer SFT et SFT+DPO sur les mêmes cas.** Maintenir Base comme témoin, SFT comme candidat principal de comparaison et SFT+DPO comme candidat à qualifier. En l’absence de bénéfice clinique DPO mesuré, conserver la politique qualifiée la plus simple à exploiter. Ne pas comparer directement leurs losses de nature différente.

**R3 — Évaluer hors parcours patient avant le pilote supervisé.** Commencer par une évaluation hors parcours patient, puis un pilote limité soumis à validation. Définir qui reçoit la proposition, qui peut la modifier, comment une incertitude est traitée et comment le service est suspendu. Mesurer aussi l’acceptabilité et le temps d’usage.

**R4 — Archiver chaque version du modèle et de ses données.** Archiver un ensemble complet de code, poids, prompts, données et résultats. Réévaluer toute modification de prompt ou de politique. La traçabilité d’une interaction doit permettre de retrouver cet ensemble après remplacement de `current`.

**R5 — Mesurer la charge avant de choisir le matériel.** Conserver CPU pour les essais de compatibilité et mesurer le GPU sur la charge cible avant achat ou réservation de capacité. Comparer coût total, latence, débit et exploitation ; le pic de 6,98 Gio pendant le SFT ne suffit pas à choisir une carte pour le service.

**R6 — Préparer les accès, les clés et la restauration.** Planifier la gestion des clés, les habilitations, l’audit, la rétention et les exercices de restauration avant les données réelles. Toute évolution d’hébergement doit être examinée avec les responsables compétents selon les flux effectivement prévus.

### 8.3. Allocation des moyens et indicateurs de valeur

Le budget sera chiffré après définition du volume cible et des tarifs. Il devra couvrir le temps du référent clinique et des relecteurs, l’ingénierie ML, les activités DevOps/QA, la sécurité et la protection des données, le matériel ou l’hébergement et le support du pilote. Le calendrier dépend de la disponibilité des cliniciens, à prévoir dès le lancement.

La valeur attendue doit être mesurée par la sécurité des orientations, le taux de corrections par les soignants, la pertinence des clarifications, le temps consacré à l’outil et son acceptabilité. La baisse de loss ne démontre ni une réduction de la surcharge des urgences ni un gain de temps. Définir une comparaison avec le fonctionnement habituel dans le protocole du pilote.

## 9. Roadmap, gouvernance et critères de décision

### 9.1. Calendrier indicatif

Les semaines sont comptées après lancement et disponibilité des responsables. Les rôles restent à nommer ; les dates sont des hypothèses de planification.

| Phase | Horizon | Livrable et pilote proposé | Critère de sortie |
| --- | --- | --- | --- |
| Figer le candidat | S1 | Dossier de version et empreintes — ML/DevOps | Artefacts complets et filiation contrôlée |
| Évaluation indépendante | S1–S3 | Références, revues et comparaison — référent clinique/ML | Critères fixés avant résultats, revue complète et décision modèle motivée |
| Recette technique | S2–S4 | Tests, charge, restauration, retour arrière — QA/DevOps | Objectifs techniques convenus puis atteints sur la cible |
| Préparation exploitation | S3–S5 | Accès, clés, conservation, incidents — sécurité/DPO/exploitation | Réserves bloquantes levées et procédures testées |
| Pilote supervisé | S6–S8 au plus tôt | Protocole, formation et bilan — clinique/produit | Bilan de sécurité et d’usage accepté ou décision d’arrêt |
| Extension SI | Après bilan | Interfaces et surveillance — SI/produit/exploitation | Recette de chaque extension et réversibilité démontrée |

La recette sur cas synthétiques peut avancer pendant la revue clinique. Le pilote sur données réelles dépend de la validation clinique, de la recette technique et de la préparation de l’exploitation ; le calendrier seul ne suffit pas à autoriser son démarrage.

### 9.2. Répartition proposée des responsabilités et décisions

La répartition suivante est proposée pour le pilote et reste à confirmer avec les équipes concernées. Le référent clinique définirait les critères médicaux et arbitrerait les désaccords. Le responsable ML assurerait le suivi des versions, des données et du protocole. L’équipe QA/DevOps vérifierait le déploiement et la restauration. Les responsables de la sécurité et de la protection des données examineraient les conditions d’exploitation. Le comité de pilotage déciderait du lancement, de la poursuite et de l’extension du pilote à partir de ces avis.

| Jalon | Preuves attendues | Décision proposée en cas d’échec |
| --- | --- | --- |
| Autorisation du pilote | Revue clinique complète, critères atteints, recette et conditions d’exploitation validées | Corriger et réévaluer ; maintenir l’environnement de test |
| Poursuite du pilote | Incidents analysés, mesures d’usage et de performance suivies | Suspendre le périmètre concerné et analyser les causes |
| Extension | Bénéfice d’usage démontré, interfaces SI qualifiées, surveillance opérationnelle | Conserver le périmètre validé |
| Mise à jour modèle/prompt | Comparaison au candidat précédent, non-régression et provenance complète | Revenir à la version qualifiée |

Les seuils de rappel des urgences vitales, de sous-triage et d’erreurs critiques, ainsi que les règles d’abstention, seront définis avec les évaluateurs avant l’analyse des résultats. L’absence d’erreur dans un petit échantillon ne prouve pas un risque nul.

### 9.3. Surveillance et entretien

Pendant le pilote, suivre les erreurs critiques, désaccords, abstentions, latences p50/p95, erreurs techniques, saturation et croissance de l’audit. Prévoir une revue des incidents et une revue périodique dont la fréquence est fixée avant lancement. Examiner les résultats par classe et sous-groupe avec leurs effectifs pour détecter les angles morts.

En cas d’erreur clinique critique, préserver la trace, suspendre si nécessaire l’usage concerné et faire analyser le cas par le référent clinique. Un retour arrière logiciel ne suffit pas à corriger un défaut partagé par les modèles ; la reprise du processus habituel des soignants doit rester possible. Toute correction suit un nouveau cycle de validation.

## 10. Références et dossier de preuve

| Référence du dépôt | Usage dans ce rapport |
| --- | --- |
| [MetriquesEvaluationSft.md](MetriquesEvaluationSft.md) | Définitions, résultats et limites SFT |
| [ProcessusRGPD.md](ProcessusRGPD.md) | Désidentification, journal et réserves d’exploitation |
| [SchemaMetadonnees.md](SchemaMetadonnees.md) | Provenance, identités et empreintes |
| [Fiche SFT](../v1.0.0/models/clinical_triage_sft/LORA/README.md) et [fiche SFT+DPO](../v1.0.0/models/clinical_triage_dpo/LORA/README.md) | Données, paramètres, résultats et chargement des adaptateurs livrés |
| [README](../../README.md) | Organisation, commandes, état des tests et limites |
| [Audit local des sources](../../data/processed_annotations/audit_sources.json) et [préparation DPO](../../data/processed_training/dpo/preparation_dpo.json) | Provenance et volumes préparés |
| [Manifeste SFT](../../runs/clinical_triage_sft/current/manifest.json) et [comparaison](../../runs/clinical_triage_sft/current/comparaison_baseline.json) | Paramètres et métriques du run SFT |
| [Manifeste DPO](../../runs/clinical_triage_dpo/current/manifest.json) et [validation DPO](../../runs/clinical_triage_dpo/current/validation_results.json) | Filiation, configuration et scores de préférence |
| [Dockerfile](../../Dockerfile), [Compose](../../compose.yaml) et [GitLab CI](../../.gitlab-ci.yml) | Livraison et configuration d’exploitation |
| [Workflow GitHub Actions](../../.github/workflows/local.yml), [Compose vLLM](../../compose.vllm.yaml) et [ValidationVllm.json](ValidationVllm.json) | Déploiement GPU et mesures locales |

Les chemins relatifs sont à consulter avec le dépôt ; le PDF constitue une version de lecture autonome du texte. Les liens vers `current` doivent être accompagnés des identifiants de runs indiqués dans le rapport pour éviter toute confusion après une mise à jour. La livraison `livrables/v1.0.0` reste figée ; ses données et métriques ne sont pas remplacées par les exports locaux préparés depuis.

Le dossier de décision à constituer regroupera : version candidate figée, inventaire de données, contrôle de recouvrement, références cliniques validées, revues signées, métriques avec effectifs, recette de charge, exercice de restauration, procédure d’incident et décision du comité de pilotage. Le comité de pilotage s’appuiera sur ce dossier pour autoriser ou reporter le pilote.
