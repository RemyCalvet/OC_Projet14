# Corpus médicaux et fine-tuning Qwen3

Les données et adaptateurs destinés au correcteur sont dans
[livrables](livrables/README.md). Le [guide de livraison](livrables/documents/GuideLivraison.md)
décrit le serveur vLLM et le workflow GitHub Actions pour déploiement local.

Le projet prépare des corpus médicaux pour entraîner Qwen3 au triage et aux
questions médicales, puis expose les modèles dans une API FastAPI.
Le travail suit cinq étapes : analyse exploratoire, feature engineering, SFT,
DPO et déploiement Docker.
L'entraînement utilise Transformers, TRL et PEFT sur CUDA. L'inférence dispose
de deux moteurs : Transformers/PEFT sur CPU ou GPU pour comparer les trois
versions, et vLLM sur GPU pour servir une politique fusionnée. L'instance vLLM
validée localement sert actuellement **SFT+DPO**.

## Installation

Installer Python 3.14 et `uv`, puis depuis la racine :

```powershell
uv sync --locked
uv run python -m unittest discover -s tests -v
```

Sélectionner le noyau `.venv` pour les notebooks. Les corpus dans `data/datasets`,
le tokenizer dans `data/tokenizer` et les poids Qwen dans `data/baseModel` sont nécessaires.
Sur la branche GitHub `public`, récupérer les gros fichiers avec `git lfs pull`.
Les tests utilisent le tokenizer local et ne téléchargent pas les poids Qwen.
Pour préparer le modèle depuis un autre checkout :

```powershell
uv run hf download Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 --cache-dir data/baseModel/hub
```
Utiliser `.env.example` comme modèle de configuration, sans versionner les secrets.
Copier ce fichier vers `.env`, puis adapter ses paramètres. L'annotation, les
limites SFT et le lanceur API local lisent ce fichier ; les variables du terminal
ne remplacent pas ces valeurs. Les arguments explicites des commandes restent
disponibles. Docker Compose injecte sa configuration dans le conteneur.

## Notebooks du pipeline

Exécuter les cellules dans l'ordre. Les paramètres se règlent dans les notebooks,
qui appellent les traitements des modules Python.

| Étape | Notebook | Résultat |
| --- | --- | --- |
| Exploration | [Analyse](src/analyse_exploratoire/analyse.ipynb) | Effectifs, couverture des annotations et longueurs des textes |
| Préparation SFT | [Transformation SFT](src/feature_engineering/transformation_datasets_SFT.ipynb) | Conversations désidentifiées, sélectionnées et partitionnées |
| Préparation DPO | [Transformation DPO](src/feature_engineering/transformation_datasets_DPO.ipynb) | Préférences UltraMedical désidentifiées au format conversationnel TRL |
| SFT | [Entraînement SFT](src/supervised_fine_tuning/entrainement_sft.ipynb) | Adaptateur LoRA et évaluations |
| DPO | [Entraînement DPO](src/supervised_fine_tuning/entrainement_dpo.ipynb) | Politique SFT+DPO avec référence SFT figée |

## Feature engineering et annotations

Le SFT utilise **MediQAl, FrenchMedMCQA et MedQuAD**. Le plan
[sft_dataset.toml](src/supervised_fine_tuning/configuration/sft_dataset.toml)
fixe les quotas des tâches `triage`, `clinical_analysis` et `medical_question`.
Les exports sont dans `data/processed_training/sft_stratifie`.
Presidio est obligatoire avant export, avec contrôle des preuves et des textes.

### Annotation FRENCH

Les corpus sources contiennent des réponses médicales et des réponses de QCM,
mais pas de priorité d'accueil aux urgences. L'annotation s'appuie donc sur la
grille **FRENCH** : Ollama propose un niveau de triage et une justification à
partir des signes cliniques décrits. Si les informations manquent, le niveau
peut rester non attribuable (`null`). Les niveaux sont regroupés selon
les trois priorités du prototype : `URGENCE_VITALE`, `URGENCE_MODEREE` et
`CONSULTATION_DIFFEREE`.

Les annotations restent séparées des sources dans
`data/processed_annotations/annotations.jsonl`. Pour l'annotation locale,
installer et démarrer Ollama avec le modèle configuré, puis lancer :

```powershell
.\controle_integrite_annotations.bat
.\annoter_lot_local.bat
```

Le lanceur transmet la grille FRENCH à Ollama et reprend les lots interrompus.
`ANNOTATION_BATCH_SIZE`, `ANNOTATION_WORKERS` et `ANNOTATION_CONTEXT_LENGTH`
règlent le traitement. Le statut `ia` désigne une proposition ; seul `ok` atteste
une revue humaine. L'export de brouillons ne vaut pas validation.

### Catégories SFT

Le champ `task` est attribué pendant la préparation des conversations, selon les
informations disponibles dans la source. Il ne résulte pas d'une classification
automatique du texte par un modèle.

| Catégorie | Datasets sources dans la sélection SFT | Conditions de création | Réponse attendue |
| --- | --- | --- | --- |
| `medical_question` | MediQAl, FrenchMedMCQA et MedQuAD | Une question et une réponse non vides sont disponibles après conversion de la source. | La réponse médicale du corpus, notamment le contenu des bonnes réponses pour un QCM. |
| `clinical_analysis` | MediQAl, pour les entrées avec un cas clinique | Un champ `clinical_case` non vide accompagne une question et une réponse exploitables. | La réponse source, complétée par la justification FRENCH si elle est disponible. |
| `triage` | MediQAl, pour les cas cliniques annotés avec la grille FRENCH | Un récit `clinical_case` et une annotation FRENCH fournissent une priorité exploitable et une justification non vide. | Un niveau parmi `URGENCE_VITALE`, `URGENCE_MODEREE` et `CONSULTATION_DIFFEREE`, suivi de sa justification. |

Ces sources correspondent aux conversations de
`data/processed_training/sft_stratifie/sft.jsonl`. L'annotation FRENCH est ajoutée
au cas source ; elle n'est pas fournie comme cible de triage par le dataset
d'origine. UltraMedical-Preference sert au DPO et n'entre pas dans ces catégories SFT.

Un même enregistrement source peut produire jusqu'à trois conversations, une
pour chaque tâche. Le plan `sft_dataset.toml` fixe ensuite les quotas à retenir.
Le champ `task` détermine aussi le prompt système utilisé pour l'entraînement.

La catégorie `clinical_analysis` repose sur la présence d'un cas clinique ; elle
ne garantit pas que la source contient un raisonnement détaillé. La préparation
reprend la réponse et la justification disponibles, sans inventer d'explication.
Les règles sont dans
[ReviewPacket](src/supervised_fine_tuning/data/review_packet.py) et
[TriageDraft](src/supervised_fine_tuning/data/triage_draft.py).

### Sélection et partitions SFT

Le plan vise 75 % de triage, 12,5 % d'analyse clinique et 12,5 % de questions
médicales. Les poids positifs de `[priorities]` dans `sft_dataset.toml`
répartissent le quota de triage, avec arrondi par les plus grands restes.
Ces proportions portent sur les conversations, pas sur les tokens ou les gradients.
Aucun exemple n'est dupliqué pour combler un quota.

La sélection favorise environ 80 % de réponses jusqu'à 128 tokens, puis celles
de 129 à 256 tokens. Les tranches disponibles complètent les manques ; les
réponses plus longues sont retenues en dernier recours, sans les couper.
Chaque source disponible reste représentée dans le quota des questions.

`StratifiedSftSelector` reconstruit les partitions selon une cible approchée
80/10/10 en gardant les groupes liés ensemble. `source_split` conserve la
partition d'origine. Les arrondis et les groupes indivisibles peuvent créer
des écarts ; les anciens manifestes à proportions exactes doivent être régénérés.

### Préparation et revue SFT

Le notebook de transformation SFT appelle `TargetDatasetPipeline` pour contrôler
les sources et l'audit existant, préparer les brouillons, sélectionner et exporter.
Il ne lance ni Ollama ni entraînement. Ses paramètres booléens se règlent ainsi :

| Action | `PREPARER_BROUILLONS_POUR_REVUE` | `EXPORTER_DATASET_SFT_PRET_A_ENTRAINER` |
| --- | --- | --- |
| Consulter | `False` | `False` |
| Préparer les brouillons | `True` | `False` |
| Sélectionner et exporter | `False` | `True` |

Le pipeline lit les annotations sans les modifier. L'acceptation des propositions
IA conserve leur statut `ia` et inscrit `annotations_ia_acceptees: true` dans le
manifeste. Une annotation `null` ne remplit pas le quota de triage classable.
Chaque nouvelle sélection nécessite une nouvelle destination.

Sans `data/reviewed_training/candidats_sft.jsonl`, `.\creer_dataset_sft.bat`
produit `sft_brouillons.jsonl` et `preparation_sft.json`. Si ce vivier relu existe,
le lanceur effectue la sélection finale. Sa destination automatique est
`data/processed_training/preparation_<horodatage>_<identifiant>/`.
Pour sélectionner explicitement le vivier relu :

```powershell
uv run python -m src.supervised_fine_tuning.cli.preparer_projet select-sft --input data/reviewed_training/candidats_sft.jsonl --output data/processed_training/selection_revue
```

Chaque conversation conserve son identité, sa partition, son groupe, sa tâche,
les textes, le statut et les preuves Presidio. La revue d'un triage ou d'une
analyse clinique couvre aussi les observations et la justification : la revue
de l'annotation FRENCH seule ne valide pas toute la conversation.
Une réponse classable contient `Niveau de priorité: ...`, puis `Justification: ...` ;
`Recommandation: ...` est facultative et les marqueurs « À compléter » sont refusés.
Pour un cas incomplet, la réponse doit exprimer l’incertitude et demander les
précisions nécessaires. Son inclusion dans le corpus relu exige une validation humaine.

## Données préparées

Les effectifs ci-dessous proviennent des rapports locaux
`data/processed_training/sft_stratifie/selection_sft.json`,
`bilan_dataset_cible.json` du même dossier et
`data/processed_training/dpo/preparation_dpo.json`.

| Élément | Effectif et état |
| --- | --- |
| SFT sélectionné | 4 676 conversations sur un objectif de 5 000 |
| Tâches SFT | 3 426 triages, 625 analyses cliniques, 625 questions médicales |
| Partitions SFT | 3 741 train, 469 validation, 466 test |
| Préférences DPO préparées le 6 décembre 2026 | 107 426 train, 2 228 validation, 777 test |

La sélection SFT a passé les contrôles techniques et accepte les annotations IA,
qui restent à relire. Il manque 324 triages `CONSULTATION_DIFFEREE` pour atteindre
le quota prévu. Le DPO conserve l’affectation des sources et réserve chaque
contexte normalisé à une seule partition.

Le run DPO du 28 novembre et la livraison figée `livrables/v1.0.0` utilisent
109 353 paires train, 2 232 validation et 777 test. Les métriques sauvegardées
décrivent ce run ; les nouveaux exports locaux nécessitent un nouvel entraînement
pour disposer de résultats associés.

Pour consulter les effectifs actuels des sources et l'avancement des annotations :

```powershell
.\etat_annotations.bat
```
## Entraînement SFT

Le SFT adapte **Qwen3-1.7B-Base avec LoRA** sur les conversations préparées dans
`data/processed_training/sft_stratifie`, pour les tâches de question médicale,
d'analyse clinique et de triage. `SFT_MAX_TOKENS` limite la conversation complète,
avec système, entrée, réponse et marqueurs ChatML. `TOKEN_ANALYSIS_LIMITS`
règle uniquement les seuils de l'analyse exploratoire.
Le notebook d'entraînement SFT prépare les données, entraîne puis exporte
l'adaptateur dans `runs/clinical_triage_sft/current`.

Le lanceur `.\creer_dataset_sft.bat` prépare les brouillons ou sélectionne les
conversations relues si elles sont disponibles. La sélection par commande exige
le statut `ok` et des quotas complets. Dans le notebook, il est possible
d'accepter les brouillons IA et les quotas partiels.

Pour valider le dataset sans charger les poids, puis entraîner sur CUDA :

```powershell
uv run python -m src.supervised_fine_tuning.cli.entrainer --data data/processed_training/sft_stratifie --output runs/controle_sft --prepare-only
uv run python -m src.supervised_fine_tuning.cli.entrainer --data data/processed_training/sft_stratifie --output runs/clinical_triage_sft/current
```

Les masques assistant supervisent les réponses et leur fin de tour ; le padding
est masqué. Le mode essai réserve le test final. L'export terminé comprend
l'adaptateur LoRA, le tokenizer, le manifeste et le bilan.

Le manifeste conserve la date, les sources et les paramètres. L'ancien export
est archivé ; un échec ne remplace pas `current`. Les générations d'évaluation
sont exportées pour revue humaine avant calcul des scores.

## Entraînement DPO

Le DPO poursuit l'adaptation du SFT terminé en apprenant à favoriser les réponses
préférées par rapport aux réponses rejetées, avec une référence SFT figée.

Le DPO utilise les préférences UltraMedical-Preference originales, sans
traduction, réannotation ni sélection clinique : train pour apprendre, dev pour
valider et test réservé. Presidio masque les identifiants détectés dans tous les messages en anglais.
La préparation réserve chaque contexte normalisé à une seule partition, avant
et après masquage, avec priorité au test puis à la validation. Les paires des
autres partitions sont exclues sans déplacer ni modifier les réponses.
`PRESIDIO_BATCH_SIZE` et le cache `.presidio_cache` accélèrent le traitement
et permettent de reprendre les lots terminés.

Les exports `dpo_train.jsonl`, `dpo_validation.jsonl`, `dpo_test.jsonl` et
`preparation_dpo.json` sont dans `data/processed_training/dpo`. Leurs preuves,
effectifs, empreintes et séparation des contextes sont contrôlés avant entraînement.
Le notebook peut séparer des exports Presidio existants après contrôle de leurs
sources et preuves, sans relancer l’analyse NLP (`REUTILISER_EXPORTS_PRESIDIO`).
Les exports préparés comptent désormais 107 426 paires train, 2 228 validation
et 777 test. Les métriques des anciens runs décrivent leurs données d’origine ;
un nouvel entraînement est nécessaire pour mesurer les résultats avec ces exports.
`StableDpoTrainer`
tokenise séparément le prompt et les réponses pour stabiliser leur frontière.
Aucun plafond de longueur DPO n’est configuré par défaut (`MAX_LENGTH=None`).
Les limites du modèle et du matériel restent applicables ; le DPO ne lit pas
`SFT_MAX_TOKENS`. Toutes les partitions sont préparées avant publication.
Le lecteur et le writer partagent un verrou ; un échec de publication restaure
les anciens fichiers.

La politique finale est publiée dans `runs/clinical_triage_dpo/current`, avec
les mêmes règles d'archivage et d'évaluation que le SFT. Son manifeste identifie
le SFT parent. L'adaptateur exporté contient la politique complète SFT+DPO.
Le notebook choisit le SFT terminé avec `SFT_RUN`. Le test officiel est réservé
à l'évaluation.

## Évaluation comparative

`GenerationEvaluationFactory` évalue le modèle en mémoire ou recharge un run.
Les captures techniques sont dans `inferences.jsonl` et la revue humaine dans
`revue.csv`.

Le jeu médical figé contrôle les empreintes et le recouvrement lexical des prompts
avec les corpus SFT et, pour un run DPO, les trois exports de préférences déclarés.
Une alerte bloque la génération par défaut. Un export absent ou modifié bloque
le contrôle ; la comparaison lexicale ne détecte pas toutes les paraphrases.

Le test final commun vérifie la filiation Base/SFT/DPO et conserve les cas et
les cibles dans `protocole.json`. Générer les réponses, compléter humainement
`revue.jsonl`, puis calculer les scores :

```powershell
uv run python -m src.supervised_fine_tuning.cli.preparer_projet generate --input data/processed_training/sft_stratifie --output runs/evaluation_finale
uv run python -m src.supervised_fine_tuning.cli.preparer_projet score --input runs/evaluation_finale/revue.jsonl --output runs/evaluation_finale/scores.json
```

Choisir un nouveau dossier pour chaque évaluation. Les trois politiques doivent
avoir exactement les cas et les cibles du protocole original, avec son empreinte.
Garder `protocole.json` à côté de la revue. Les anciens protocoles sans liste de
cas nécessitent une nouvelle génération. Une revue partielle ou un protocole
modifié est refusé. Les pertes d'entraînement
et les scores techniques ne valent pas validation clinique.

## API locale avec Transformers/PEFT

```powershell
.\lancer_api.bat
```

Avec `API_PORT=8000` : accueil <http://127.0.0.1:8000/> et Swagger
<http://127.0.0.1:8000/docs>. Le lanceur affiche les adresses du port configuré.
Les poids sont chargés au premier appel. `POST /ask` accepte notamment :

```json
{
  "question": "Que signifie le terme médical tachycardie ?",
  "task": "medical_question",
  "version": "sft_dpo",
  "max_new_tokens": 512
}
```

Les versions sont `baseline`, `sft` et `sft_dpo` ; les tâches API sont `triage`
(par défaut) et `medical_question`. `API_DEVICE` choisit `auto`, `cpu` ou `cuda`.
L'API locale lit uniquement le fichier `.env` à la racine, avec les valeurs par
défaut du code pour les paramètres absents. Les valeurs sont littérales : utiliser des apostrophes pour les
mots de passe contenant des espaces, `#` ou `$`.
Hors Compose, `API_SFT_RUN` et `API_DPO_RUN` permettent de choisir les exports ;
Compose impose les exports `current`. `API_HOST_PORT` règle le port Compose ;
le lanceur local lit `API_PORT` dans `.env` (8000 par défaut).
`POST /test_robustesse` lance les scénarios de
[robustness_cases.json](src/api/configuration/robustness_cases.json).

Le [prompt système](src/feature_engineering/base/formatting/prompt_selector.py)
intègre les règles de triage et de concision. L'inférence utilise le prompt courant ;
les manifestes gardent celui d'entraînement. Une modification du prompt exige
un redémarrage ou redéploiement, sans réentraînement obligatoire.

## Traçabilité

Le journal SQLite `data/audit/events.sqlite3` regroupe les événements par `request_id`
et conserve les empreintes des modèles, les durées et les événements d'exécution.
Après une génération réussie, il enregistre aussi les messages, le prompt décodé,
les tokens et les paramètres réellement transmis au modèle.

`API_AUDIT_TOKEN` protège `GET /logs` et `GET /logs/integrity`.
`include_content=true` révèle le contenu disponible. `API_AUDIT_CONTENT_KEY`
chiffre les contenus ; **sans clé, l'entrée complète d'inférence est conservée
en clair**. Protéger et sauvegarder la base ; sa chaîne d'empreintes ne constitue
pas un archivage immuable certifié.

## Déploiement Docker avec vLLM

Avec Docker Desktop en mode conteneurs Linux et le GPU NVIDIA accessible :

```powershell
.\docker_deployment\prepare_volumes.ps1
.\deployer_docker.bat
# Pour servir SFT seul : .\deployer_docker.bat sft
```

Le lanceur Windows construit l’image et transmet `livrables/v1.0.0` au script
vLLM partagé avec GitLab et GitHub. Les fichiers sont copiés via l’API Docker,
puis vérifiés avant fusion des poids. Ce transfert fonctionne aussi dans le
Docker executor de GitLab, sans monter un chemin du job comme chemin de l’hôte.
Les volumes du tokenizer et du cache Qwen sont préparés au premier lancement.
Le script `docker_deployment/prepare_volumes.ps1` importe le modèle depuis
`data/baseModel` dans le volume `oc-projet14-huggingface`, monté sous `/app/data/baseModel`.
Chaque déploiement utilise des volumes de modèles isolés. Un échec avant
publication conserve le service actif ; un échec après remplacement restaure
les images, la politique et les volumes vLLM précédents. Les anciens volumes
et le journal d’audit sont conservés.

Le pipeline GitLab utilise un runner Linux Docker executor acceptant les jobs
sans tag, avec `/var/run/docker.sock` monté. Seuls les push sur la branche par
défaut déclenchent les tests, puis la construction et le déploiement vLLM.
Le job `deploy_local` sert `sft_dpo` sur le port 8000, à partir de la livraison
du commit testé (`DELIVERY_PATH=$CI_PROJECT_DIR/livrables/v1.0.0`). Le GPU est
attribué au serveur vLLM. Les paramètres sont dans `.gitlab-ci.yml`,
`compose.yaml` et `compose.vllm.yaml`.

Les anciens scripts de déploiement Transformers/PEFT ont été retirés. Ce moteur
reste utilisable en Python pour les comparaisons et nécessaire à la fusion des poids.

## Inférence avec vLLM

Le déploiement associe FastAPI au serveur GPU vLLM dans un second conteneur.
FastAPI conserve `/ask`, les prompts ChatML, les limites de contexte et l'audit ;
vLLM exécute la génération via son API interne `/v1/completions`.

| Mode | Versions disponibles | Adresse par défaut |
| --- | --- | --- |
| Transformers/PEFT en Python | Trois politiques par requête | Port `API_PORT` ; choisir un port libre si GitLab sert déjà 8000 |
| vLLM via GitLab | Une politique par instance ; `sft_dpo` par défaut | <http://127.0.0.1:8000/docs> |
| vLLM manuel ou GitHub | Une politique par instance ; `sft_dpo` par défaut | <http://127.0.0.1:8001/docs> |

Les adaptateurs entraînent aussi deux tokens de dialogue. Le script fusionne
donc l'adaptateur avec Qwen3 Base à l'aide de PEFT avant d'enregistrer un modèle
BF16 pour vLLM. Cette étape conserve les deltas de tokens et les matrices LoRA ;
elle ne relance aucun entraînement. Le modèle fusionné reste dans un volume
Docker ; les adaptateurs livrables sont dans [livrables](livrables/README.md).

Préparer les volumes avec `docker_deployment/prepare_volumes.ps1`, puis exécuter
dans Linux/WSL avec accès au même Docker et au GPU NVIDIA :

```sh
export API_IMAGE=oc-projet14-api:delivery-v1
docker build --target production -t "$API_IMAGE" .
sh docker_deployment/deploy_vllm.sh
```

Pour servir **SFT seul**, sélectionner la politique avant de redéployer :

```sh
export VLLM_POLICY=sft
sh docker_deployment/deploy_vllm.sh
```

Utiliser alors `"version": "sft"` dans `/ask`. Pour revenir à SFT+DPO, définir
`VLLM_POLICY=sft_dpo` et redéployer. Une requête visant une autre version que
celle servie reçoit HTTP 503 : cette instance ne compare pas simultanément
Base, SFT et SFT+DPO. Utiliser le moteur Transformers/PEFT pour cette comparaison.

Le script utilise `compose.yaml` et `compose.vllm.yaml`, crée des volumes par
livraison, contrôle la disponibilité et teste une vraie inférence. Il prévoit
le retour aux images, à la politique et aux volumes précédents en cas d’échec.
La configuration GPU est portée directement par le service vLLM.

La recette du 6 décembre 2026 a validé SFT+DPO avec vLLM 0.11.0 sur RTX 5090.
Cinq appels séquentiels après un premier test prennent environ 0,66 à 0,94 s
côté client pour 64 tokens générés. Les cinq réponses atteignent ce plafond :
il ne s'agit ni de réponses complètes ni d'un test de charge ou d'un gain mesuré
par rapport à Transformers. Les mesures sont dans
[ValidationVllm.json](livrables/documents/ValidationVllm.json).

Des essais locaux complémentaires non consignés ont produit des
réponses complètes en moins d’une seconde. Leur durée varie selon la question
et la longueur de réponse.

## CI/CD GitHub Actions

Le [workflow local](.github/workflows/local.yml) effectue les tests dans Docker,
construit l'image, vérifie les empreintes des fichiers livrés, fusionne les
adaptateurs du commit testé puis déploie et contrôle l'inférence vLLM.
Il se déclenche sur push `main`/`master` ou manuellement.

Il nécessite un runner Linux/WSL enregistré sur GitHub avec les labels
`self-hosted`, `linux`, `x64`, `projet14`, accédant au même Docker et aux volumes
préparés. La configuration est détaillée dans le
[guide de livraison](livrables/documents/GuideLivraison.md).
Le workflow est ajouté ; son exécution sur GitHub reste à réaliser après
authentification et enregistrement du runner. GitLab utilise le même script vLLM, avec son projet Compose et son port 8000.
GitHub utilise le port 8001. Les ressources GPU sont partagées : dimensionner
explicitement tout lancement simultané de plusieurs instances.

## Vérifications et entretien

La suite locale compte **340 tests réussis**. Ce résultat porte sur le code local ;
l’exécution du workflow GitHub Actions reste à vérifier.

Conserver les données référencées par les manifestes des runs archivés, ainsi que
les caches Presidio et les fichiers de verrouillage persistants.

Pour relancer les tests sans recréer les caches Python :

```powershell
uv run python -B -m unittest discover -s tests -v
```

## Organisation et limites

| Dossier | Responsabilité |
| --- | --- |
| `src/analyse_exploratoire` | Exploration et suivi des annotations |
| `src/feature_engineering` | Lecteurs, conversion, annotations, Ollama et Presidio |
| `src/supervised_fine_tuning` | Corpus, entraînements, évaluations et audits |
| `src/common` | Dialogue, fichiers JSON, empreintes, normalisation et regroupement partagés |
| `src/api` | Routes FastAPI, moteurs Transformers/PEFT et client vLLM |
| `src/tracabilite` | Journal d'audit |
| `docker_deployment` | Volumes, fusion PEFT, déploiements et contrôles d'inférence |

Les contrats abstraits sont dans des sous-dossiers `base/`, avec une classe par
fichier. `FileDataset` partage les lecteurs des quatre corpus et
`ConversationConverter` coordonne les filtres propres aux questions médicales.
`TrainingExperiment` partage le cycle technique SFT/DPO, les paramètres communs,
les bilans et la publication, tout en laissant chaque objectif configurer son
entraîneur. Les deux préparations utilisent `ConnectedComponents`,
`PartitionPriority` et `TextNormalizer` pour leurs mécanismes communs de séparation.
Les règles propres aux corpus restent dans leurs implémentations.

La préparation SFT finale utilise uniquement `StratifiedSftSelector` pour répartir
les groupes liés entre train, validation et test. `AssistantTokenStatistics`
mesure ensuite les tokens assistant par tâche, sans sélectionner ni répéter les
conversations. La clé `echantillonnage` des bilans reste conservée pour la
compatibilité des manifestes déjà enregistrés.

Les contrôles de
robustesse vérifient surtout le format et la priorité ; ils ne garantissent pas
l'exactitude médicale. Les annotations IA et les scénarios potentiellement vus
à l'entraînement ne remplacent pas une évaluation clinique indépendante.
