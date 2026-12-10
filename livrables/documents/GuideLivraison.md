# vLLM, GitHub Actions et accès du correcteur

Les 340 tests locaux et la recette vLLM ont réussi. L’exécution du workflow sur GitHub reste en attente de l’authentification et de l’enregistrement du runner.

## Architecture

L'API FastAPI conserve `/ask`, le contrôle du budget, les prompts et l'audit.
Avec `API_BACKEND=vllm`, elle transmet les identifiants de tokens au serveur
vLLM interne via `/v1/completions`. Aucun port vLLM n'est publié sur l'hôte.
Le port FastAPI est 8000 pour GitLab et 8001 pour le lancement manuel ou GitHub.
Les deux CI déploient vLLM avec le même script ; les ressources GPU sont partagées.

Chaque instance vLLM sert une politique fusionnée (`sft_dpo` par défaut).
Demander une autre version renvoie HTTP 503. Le moteur Transformers reste
disponible pour comparer Base/SFT/DPO avec le déploiement existant.

Les adaptateurs entraînent les embeddings de deux tokens de dialogue. Le
script `export_vllm.py` effectue `PeftModel.merge_and_unload()` pour inclure ces
deltas et les matrices LoRA. Le modèle fusionné est enregistré en BF16 ; il
n'est pas ajouté à Git. La provenance est dans `export_manifest.json`.

Références : [image Docker officielle](https://docs.vllm.ai/en/v0.11.0/deployment/docker.html),
[service LoRA](https://docs.vllm.ai/en/stable/features/lora/).
L'image est fixée à `vllm/vllm-openai:v0.11.0`, configurable par `VLLM_IMAGE`.

## Lancement local Linux / WSL 2

Sur la branche GitHub `public`, récupérer les poids Qwen3-1.7B-Base avec
`git lfs pull`. Ils se trouvent sous `data/baseModel/hub` à la révision
indiquée dans le [README du projet](../../README.md). Sous Windows, exécuter
`docker_deployment/prepare_volumes.ps1` depuis PowerShell pour importer
le modèle dans `oc-projet14-huggingface` et préparer les volumes du
tokenizer et des runs. Compose monte le volume du modèle en lecture seule
dans `/app/data/baseModel`. Exécuter ensuite les commandes suivantes dans
un terminal Linux/WSL avec accès au même moteur Docker, à Docker Compose
et au GPU NVIDIA.
Prévoir environ 16 Go de RAM pour la fusion CPU et plusieurs Go de disque par
export. vLLM est configuré pour utiliser 85 % de la mémoire GPU.

```sh
export API_IMAGE=oc-projet14-api:delivery-v1
docker build --target production -t "$API_IMAGE" .
sh docker_deployment/deploy_vllm.sh
```

Le script copie les adaptateurs dans un volume propre à la livraison, fusionne
le modèle dans un second volume, démarre vLLM et teste `/ask`. En cas d'échec
après démarrage, il restaure l'image et les volumes précédents. Les anciens
volumes sont conservés. Une première livraison échouée est arrêtée.
Conserver la politique et l'image vLLM identiques lors d'un retour arrière ;
leur changement exige une recette dédiée.

```sh
curl http://127.0.0.1:8001/ask -H 'Content-Type: application/json' \
  -d '{"question":"Que signifie tachycardie ?","task":"medical_question","version":"sft_dpo","max_new_tokens":64}'
```

Swagger : http://127.0.0.1:8001/docs. Pour utiliser l'API hors Docker avec un
serveur vLLM déjà disponible, définir dans `.env` `API_BACKEND=vllm`,
`API_VLLM_URL`, `API_VLLM_POLICY` et `API_VLLM_MAX_MODEL_LEN`.

## GitLab local

Le pipeline `.gitlab-ci.yml` exécute `unit_tests`, construit l’image dans
`build_api`, puis appelle `deploy_vllm.sh` dans `deploy_local`. Un push sur la
branche par défaut déclenche ce parcours. Le runner Linux Docker executor
doit accéder au socket Docker, aux volumes du tokenizer et du modèle préparé
depuis `data/baseModel`, ainsi qu’au GPU
NVIDIA du moteur Docker. Le job ne demande pas de tag de runner.

GitLab sert `sft_dpo` sur `http://127.0.0.1:8000`, dans le projet Compose
`oc-projet14`, et conserve son volume d’audit. `DELIVERY_PATH` désigne
`$CI_PROJECT_DIR/livrables/v1.0.0` : `docker cp` transfère les fichiers du job
vers un conteneur temporaire, qui vérifie leurs empreintes avant la copie des
adaptateurs et la fusion. Aucun bind mount ne suppose que le répertoire du job
existe sur l’hôte Docker. GitHub utilise le même transfert.

L’ancien pipeline de déploiement Transformers/PEFT et sa surcharge GPU sont
supprimés. Sous Windows, `deployer_docker.bat [sft_dpo|sft|baseline]` appelle
`deploy_vllm.ps1`, puis le même script shell, sur le port 8001 par défaut.
Transformers/PEFT reste nécessaire à la fusion et aux comparaisons en Python.

En cas d’échec avant démarrage, le service existant est conservé. Après démarrage,
le retour arrière rétablit les images API/vLLM, la politique et les volumes
précédents ; une première livraison échouée est arrêtée. Un succès local du
script n’est pas à lui seul une preuve d’exécution d’un job GitLab ou GitHub.

## GitHub Actions

Le workflow `.github/workflows/local.yml` se déclenche sur push `main`/`master`
ou manuellement. Il exécute les tests dans Docker, construit l'image,
vérifie l'intégrité de la livraison puis déploie et teste l'inférence vLLM.
Les jobs n'exécutent pas les contributions de pull requests sur la machine locale.

Dans le dépôt GitHub : Settings → Actions → Runners → New self-hosted runner.
Installer le runner dans Linux/WSL avec les labels `self-hosted`, `linux`,
`x64`, `projet14`. Il doit accéder au même démon Docker et aux volumes
`oc-projet14-tokenizer`, `oc-projet14-runs`, `oc-projet14-huggingface`.
Le runner ne doit pas être un runner Windows. Sur un dépôt public, restreindre
les droits d'écriture aux personnes autorisées à exécuter du code sur la machine.

Ajouter si nécessaire les secrets Actions `API_AUDIT_TOKEN` et
`API_AUDIT_CONTENT_KEY`. L'API ne sera joignable que depuis la machine hôte.
Le projet Compose GitHub est `oc-projet14-vllm`, sur le port 8001 ; GitLab
utilise `oc-projet14`, sur le port 8000. La mémoire GPU reste partagée : ne pas
supposer que deux serveurs réservant chacun 85 % de la VRAM peuvent coexister.

Le premier passage réussi dans l'onglet Actions constitue la preuve CI/CD.
L'ajout du YAML seul ne prouve pas l'enregistrement du runner ni son exécution.

## Remise

Le dossier versionné `livrables/v1.0.0` fournit les partitions SFT/DPO, les
adaptateurs, les tokenizers et les manifestes. Voir `livrables/README.md` pour
le chargement et le contrôle SHA-256. Aucun checkpoint intermédiaire ni modèle
de base n'est inclus. Donner au correcteur l'URL du dépôt et le commit de
livraison ; sur un dépôt privé, lui attribuer un accès en lecture.

Cette livraison reste figée et correspond aux modèles déjà entraînés : 3 741 / 469 / 466 conversations SFT et 109 353 / 2 232 / 777 paires DPO (train / validation / test). Les exports DPO locaux préparés le 6 décembre contiennent 107 426 / 2 228 / 777 paires. Ils ne remplacent ni les données de `v1.0.0` ni les métriques du run DPO du 28 novembre. Leur utilisation pour de nouveaux résultats exige un nouvel entraînement et une nouvelle livraison versionnée, sans écraser `v1.0.0`.

La préparation SFT finale utilise uniquement le parcours stratifié. Les statistiques des tokens sont calculées par `AssistantTokenStatistics`, sans sélection supplémentaire. Pour le DPO, `REUTILISER_EXPORTS_PRESIDIO=True` permet de séparer un export existant après contrôle des sources et des preuves ; choisir `False` pour refaire la préparation complète si les sources ou la configuration ont changé.

Le [rapport technique](RapportTechnique.md) et son [PDF](RapportTechnique.pdf)
décrivent les deux moteurs, les workflows GitLab/GitHub Actions et les mesures
locales disponibles. La preuve d’exécution du workflow reste à joindre.

## Recette locale du 6 décembre 2026

Le modèle SFT+DPO fusionné a été chargé par vLLM 0.11.0 sur la RTX 5090.
Le contrôle de disponibilité des deux conteneurs et une vraie inférence via
`POST /ask` ont réussi. `ValidationVllm.json` conserve cinq mesures client
après ce premier appel : environ 0,66 à 0,94 seconde pour un budget de 64
tokens. Les cinq réponses atteignent ce plafond : ces chiffres mesurent une
génération bornée, pas la durée d'une réponse complète. Ils ne constituent
ni un test de charge ni une comparaison de performance avec Transformers.
Des essais complémentaires non consignés ont produit des réponses complètes
en moins d’une seconde. Leur durée dépend de la question et de la longueur de réponse.
L'exécution du workflow sur GitHub reste à réaliser après authentification
et enregistrement du runner.

## Validation du parcours partagé GitLab/vLLM

Le script commun a été exécuté localement depuis un conteneur Docker CLI avec
socket monté, comme dans Docker executor. La livraison versionnée a été vérifiée,
les poids ont été fusionnés et les deux conteneurs sont sains sur le port 8000.
Des appels réels aux tâches `triage` et `medical_question` ont réussi avec
`sft_dpo` ; une autre politique a été refusée en HTTP 503. La suite locale compte
340 tests réussis, dont les tests d’échecs et de retour arrière du script.

La preuve technique est dans [ValidationPipelineVllm.json](ValidationPipelineVllm.json).
Il s’agit d’une exécution locale du script partagé, pas d’un job GitLab exécuté
sur le nouveau commit. Le prochain push sur la branche par défaut déclenchera
le pipeline modifié ; son résultat devra être conservé séparément.
