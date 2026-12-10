# Schéma des métadonnées

Le schéma métier couvre les cinq éléments demandés par le sujet : **symptômes, antécédents, constantes, source et niveau de confiance**. La section 2 en définit les champs et les règles, en distinguant leur représentation actuelle du format structuré proposé. Les sections suivantes décrivent les métadonnées effectivement utilisées pour identifier les sources, suivre les annotations, contrôler la désidentification et relier les entraînements aux interactions de l’API. Ce document complète la [justification du processus RGPD](ProcessusRGPD.md).

## 1. Organisation et relations

Les métadonnées sont réparties entre des fichiers JSON/JSONL et une base SQLite. Il n’existe pas d’objet `metadata` universel commun à toutes les étapes.

```mermaid
flowchart TD
    S[Corpus sources] --> I[Identité et empreinte du contenu brut]
    I --> A[Référentiel des annotations FRENCH]
    I --> C[sft.jsonl : provenance, tâche, revue et preuve Presidio]
    A --> C
    C --> E[Partitions SFT : messages uniquement]
    U[UltraMedical-Preference] --> D[Partitions DPO : messages et preuve Presidio]
    D --> R[Rapport DPO : sources et empreintes des exports]
    C --> B[Bilan SFT : fichiers, effectifs et contrôles]
    E --> M[Manifestes des entraînements]
    B --> M
    R --> M
    M --> P[Provenance du modèle utilisé par l’API]
    P --> J[Événements du journal d’audit]
```

| Support | Unité décrite | Métadonnées principales |
| --- | --- | --- |
| `data/processed_annotations/annotations.jsonl` | Une annotation d’un enregistrement source | Identité, empreinte brute, statut, niveau FRENCH, justification |
| `data/processed_training/sft_stratifie/sft.jsonl` | Une conversation candidate sélectionnée | Identité, groupe, partition, tâche, état de revue, preuve Presidio |
| `sft_train.jsonl`, `sft_validation.jsonl`, `sft_test.jsonl` | Une conversation au format d’entraînement | Tableau `messages` uniquement ; provenance conservée dans les fichiers associés |
| `selection_sft.json`, `bilan_dataset_cible.json` | Une sélection et sa préparation SFT | Quotas, effectifs, empreintes, contrôles et paramètres |
| `data/processed_training/dpo/dpo_*.jsonl` | Une paire de préférences | `prompt`, `chosen`, `rejected` et preuve Presidio |
| `data/processed_training/dpo/preparation_dpo.json` | Une préparation DPO | Sources, partitions, empreintes des exports, statistiques Presidio |
| `runs/clinical_triage_{sft,dpo}/current/manifest.json` | Un entraînement | Date, modèle, révision, préparation, configuration et filiation |
| `data/audit/events.sqlite3`, table `events` | Un événement d’exécution ou d’audit | Requête, horodatage, provenance, contenus protégés et chaînage |

Les liens entre fichiers sont contrôlés par le code et les empreintes ; ils ne sont pas matérialisés par des clés étrangères SQL. Un même enregistrement source peut produire plusieurs conversations SFT pour des tâches différentes.

## 2. Conventions de lecture

- `SHA-256` désigne une chaîne hexadécimale de 64 caractères. Le périmètre et la sérialisation de chaque calcul doivent être respectés.
- `split` désigne une partition parmi `train`, `validation`, `test`. Le nom source `dev` est normalisé en `validation`.
- « Conditionnel » signifie que le champ dépend de la tâche ou du parcours de préparation. Une absence n’équivaut pas à `false` ni à `null`.
- Les types ci-dessous sont les types JSON ; dans SQLite, les objets sont sérialisés dans des colonnes `TEXT`.
- Les chaînes de justification et les messages sont des contenus métier potentiellement sensibles, même lorsqu’ils accompagnent des métadonnées techniques.

### 2.1. Correspondance avec les exigences du sujet

| Métadonnée | Représentation actuelle dans le projet | Champ proposé |
| --- | --- | --- |
| Symptômes | Observations éventuelles du récit source `clinical_case`, repris dans `user` pour le triage ; pas d’extraction structurée commune | `symptomes` |
| Antécédents | Informations éventuelles du récit clinique, conservées sous forme textuelle | `antecedents` |
| Constantes | Mesures éventuelles dans le texte ; pas de normalisation commune des valeurs et unités | `constantes` |
| Source | Identité, empreinte du contenu brut et provenance des fichiers | `source`, reprenant l’identité existante |
| Niveau de confiance | Statuts `ia` / `ok` et attestations de revue ; aucun score clinique de confiance calculé | `niveau_confiance`, appréciation motivée de la qualification de triage |

Le format ci-dessous est un **contrat proposé pour les métadonnées cliniques**. Il n’est pas encore produit ou validé par le code. Sa mise en œuvre nécessiterait un validateur et une étape explicite de structuration. Les [annotations FRENCH](../../src/feature_engineering/annotations/annotation_record.py) conservent leur schéma existant ; ces nouveaux champs ne peuvent pas leur être ajoutés directement. Les exports destinés au modèle restent au format `messages` décrit en section 4.

### 2.2. Définition des champs cliniques

Le contrat porte sur un objet compagnon d’un cas clinique. Les six champs de premier niveau sont obligatoires : `schema_version`, `symptomes`, `antecedents`, `constantes`, `source`, `niveau_confiance`. `schema_version` vaut `clinical_metadata_v1`.

| Champ | Type | Structure et contraintes |
| --- | --- | --- |
| `symptomes` | Tableau d’objets ou `null` | Chaque objet contient `libelle` (chaîne non vide), `presence` (`presente`, `niee`, `incertaine`), `temporalite` (chaîne non vide ou `null`) et `extrait_source` (chaîne non vide) |
| `antecedents` | Tableau d’objets ou `null` | Même structure ; décrit uniquement les antécédents rapportés, sans les confondre avec les symptômes actuels |
| `constantes` | Tableau d’objets ou `null` | Chaque mesure contient `type` (chaîne non vide), `valeur` (nombre fini), `unite` (chaîne non vide ou `null`), `temporalite` (chaîne non vide ou `null`) et `extrait_source` (chaîne non vide) |
| `source` | Objet | Contient `identity` (les cinq champs définis en section 3.1), `champ_origine` (chaîne non vide, par exemple `clinical_case`) et `texte_desidentifie_sha256` (SHA-256 du texte désidentifié exact, encodé en UTF-8) |
| `niveau_confiance` | Objet | Contient une appréciation, son motif et son état de revue selon la section 2.3 |

Les règles de représentation sont les suivantes :

- `null` signifie que la catégorie n’est pas renseignée ou n’a pas été extraite. Un tableau vide signifie qu’un examen du texte n’y a relevé aucun élément documenté ; il ne prouve pas une absence médicale.
- Une négation doit être explicite dans le récit pour utiliser `presence=niee`. Une information omise n’est jamais convertie en négation ou en valeur normale.
- Les extraits doivent appartenir au texte désidentifié référencé par `source`. Ils conservent les négations, les incertitudes et le contexte temporel nécessaires à leur compréhension.
- Les constantes sont transcrites avec leur unité documentée, sans conversion implicite. Une pression artérielle est représentée par deux mesures nommées séparément, systolique et diastolique. Les contrôles de plausibilité et les conversions devront être définis lors de l’implémentation.
- Les options de QCM, les bonnes réponses et les réponses `chosen` / `rejected` ne sont pas des observations du patient. Aucun symptôme, antécédent ou signe vital ne doit en être inventé.
- L’empreinte du texte désidentifié ne remplace ni celle du contenu brut ni la preuve Presidio. Les informations cliniques structurées restent des données sensibles soumises aux mêmes règles de protection que le récit.

### 2.3. Niveau de confiance et revue

La confiance porte sur la qualification de triage proposée à partir des informations disponibles. Elle ne représente ni la gravité du cas ni la certitude d’un diagnostic. Tous les champs ci-dessous sont obligatoires dans l’objet `niveau_confiance`.

| Champ | Type / valeurs | Signification |
| --- | --- | --- |
| `valeur` | `non_evalue`, `faible`, `modere`, `eleve` | Appréciation qualitative, sans correspondance automatique avec une probabilité |
| `motif` | Chaîne non vide | Éléments disponibles, informations manquantes et ambiguïtés justifiant l’appréciation |
| `origine` | `non_evaluee`, `ia`, `humaine` | Origine de l’appréciation de confiance |
| `statut_revue` | `non_revu`, `revu` | Revue humaine de cette appréciation, distincte du statut de l’annotation FRENCH |
| `evaluateur` | Chaîne non vide ou `null` | Identifiant du relecteur, obligatoire si l’appréciation est revue |
| `date_revue` | Chaîne ISO 8601 UTC ou `null` | Date de la revue, obligatoire si l’appréciation est revue |

La valeur par défaut est `non_evalue`, avec `origine=non_evaluee`, `statut_revue=non_revu`, `evaluateur=null` et `date_revue=null`. Une appréciation évaluée exige une origine `ia` ou `humaine`. Une revue impose `origine=humaine` et renseigne son auteur et sa date ; sans revue, ces deux champs restent `null`.

Par convention proposée, `faible` indique des éléments limités ou ambigus ; `modere` indique des éléments exploitables avec des incertitudes explicites ; `eleve` exige une revue humaine jugeant les observations suffisamment étayées pour la qualification proposée. Ces critères restent à valider avec le référent clinique avant utilisation.

Le statut existant `ok` n’est pas automatiquement une confiance élevée, et le statut `ia` ne fournit aucun score de confiance. La loss, la probabilité des tokens, l’exactitude des préférences DPO et le niveau FRENCH ne sont pas des mesures de confiance clinique calibrées. Le prototype ne calcule actuellement aucune probabilité clinique de ce type.

### 2.4. Exemple de représentation clinique

Pour un récit fictif « Toux depuis deux jours. Température de 38,2 °C à l’arrivée », le fragment suivant illustre les champs cliniques. L’objet complet comprendrait aussi `schema_version` et `source` avec l’identité et les empreintes réelles. Aucun antécédent n’est déduit du silence du récit, et aucune confiance de triage n’est attribuée automatiquement.

```json
{
  "symptomes": [
    {
      "libelle": "toux",
      "presence": "presente",
      "temporalite": "depuis deux jours",
      "extrait_source": "Toux depuis deux jours."
    }
  ],
  "antecedents": null,
  "constantes": [
    {
      "type": "temperature",
      "valeur": 38.2,
      "unite": "°C",
      "temporalite": "à l’arrivée",
      "extrait_source": "Température de 38,2 °C à l’arrivée"
    }
  ],
  "niveau_confiance": {
    "valeur": "non_evalue",
    "motif": "Aucune appréciation de confiance du triage réalisée.",
    "origine": "non_evaluee",
    "statut_revue": "non_revu",
    "evaluateur": null,
    "date_revue": null
  }
}
```

## 3. Identité des sources et annotations

### 3.1. Identité d’un enregistrement

La clé de jointure est le quadruplet `(dataset, arborescence, source_id, occurrence)`. L’empreinte est un contrôle de version du contenu, distinct de cette clé. Dans les annotations, ces champs sont à la racine ; dans `sft.jsonl`, ils sont regroupés sous `identity`.

| Champ | Type | Règle et signification |
| --- | --- | --- |
| `dataset` | chaîne | `MediQAl`, `FrenchMedMCQA`, `MedQuAD` ou `UltraMedical-Preference` ; les trois premiers alimentent le SFT |
| `arborescence` | chaîne | Chemin relatif au dossier du corpus, normalisé avec `/` ; chemin absolu, disque et remontée `..` refusés |
| `source_id` | chaîne | Identifiant source non vide, sans espaces périphériques ; les identifiants entiers sont convertis en texte |
| `occurrence` | entier ≥ 1 | Rang de l’identifiant parmi ses répétitions dans le fichier, compté à partir de 1 |
| `empreinte_contenu` | SHA-256 | Empreinte de l’enregistrement brut complet, pour détecter une source modifiée |

Le champ d’origine est `id` pour MediQAl et FrenchMedMCQA, `question_id` pour MedQuAD et `prompt_id` pour UltraMedical-Preference. `source_id` identifie une ligne du corpus ; ce n’est pas un identifiant patient conçu par le projet.

### 3.2. Annotation FRENCH

Le référentiel exige exactement les cinq champs d’identité ci-dessus et les cinq champs suivants.

| Champ | Type / valeurs | Règle |
| --- | --- | --- |
| `statut` | `ia` ou `ok` | Proposition IA ou annotation déclarée revue humainement |
| `niveau_french` | `1`, `2`, `3A`, `3B`, `4`, `5` ou `null` | Niveau de la grille ; `null` signifie qu’aucun niveau n’est attribué |
| `justification` | chaîne non vide | Obligatoire même pour un niveau `null` |
| `reference_grille` | chaîne | Non vide dès qu’un niveau est attribué |
| `commentaire_revue` | chaîne | Peut être vide |

Le niveau d’urgence regroupé du prototype n’est pas stocké dans ce référentiel : il est dérivé lors de la préparation. Le validateur vérifie le schéma et la cohérence technique ; il ne valide pas l’exactitude clinique. Le statut `ok` ne comporte pas, dans ce schéma, d’identité du relecteur ni de date de revue.

Sources : [AnnotationIdentity](../../src/feature_engineering/annotations/annotation_identity.py) et [AnnotationRecord](../../src/feature_engineering/annotations/annotation_record.py).

## 4. Métadonnées des conversations SFT

Les champs communs de `sft.jsonl` sont les suivants. Les textes `user` et `answer` constituent le contenu de la conversation, conservé avec ses métadonnées avant conversion en messages.

Le parcours final actuel est stratifié ; `source_split` conserve la partition source distincte de `split`. Les anciens fichiers peuvent présenter un schéma antérieur, sans être réécrits automatiquement.

| Champ | Type | Présence / fonction |
| --- | --- | --- |
| `identity` | objet | Obligatoire : identité complète définie en section 3 |
| `group_id` | chaîne d’empreinte | Obligatoire : groupe construit depuis le cas ou la question normalisée ; utilisé pour contrôler la séparation des partitions |
| `split` | chaîne | Obligatoire : partition effective |
| `source_split` | chaîne ou `null` | Conditionnel au repartitionnement ; conserve la partition d’origine lorsqu’elle est identifiable |
| `task` | chaîne | Obligatoire : `triage`, `clinical_analysis` ou `medical_question` |
| `statut` | `ia` ou `ok` | État de revue de la conversation, distinct de celui de l’annotation source |
| `user`, `answer` | chaînes | Question/cas et réponse préparés ; non vides pour un candidat final valide |
| `desidentification` | objet | Preuve obligatoire détaillée en section 5 |
| `question_type` | chaîne | Pour les questions médicales : `qcm` ou `question_ouverte` |
| `niveau_urgence` | chaîne ou `null` | Pour le triage : `URGENCE_VITALE`, `URGENCE_MODEREE`, `CONSULTATION_DIFFEREE` ou niveau non attribué |
| `observations_verifiees` | booléen | Attestation conditionnelle de revue des observations |
| `justification_verifiee` | booléen | Attestation conditionnelle de revue du raisonnement |
| `pertinence_triage_verifiee` | booléen | Attestation conditionnelle prise en compte par les contrôles de revue |
| `informations_insuffisantes` | booléen | Pour les cas de triage nécessitant une réponse explicite d’incertitude |
| `annotation_statut_source` | `ia` ou `ok` | Conditionnel : état de l’annotation utilisée lors de la préparation |
| `annotation_sha256` | SHA-256 | Conditionnel : empreinte de l’annotation réutilisée, calculée sur l’objet complet |

Les brouillons sont produits au statut `ia`. Le masquage remet ce statut à `ia` et réinitialise à `false` les attestations de revue présentes. L’acceptation explicite de brouillons pour l’export ne les transforme pas en conversations revues. L’état documenté dans [ProcessusRGPD.md](ProcessusRGPD.md) indique qu’aucune revue humaine n’est attestée sur les conversations SFT sélectionnées.

Après validation, les exports SFT destinés au modèle ont cette structure :

```json
{
  "messages": [
    {"role": "system", "content": "Consignes de la tâche"},
    {"role": "user", "content": "Question désidentifiée"},
    {"role": "assistant", "content": "Réponse préparée"}
  ]
}
```

Cet exemple illustre uniquement la forme. L’identité et la preuve Presidio ne sont pas recopiées dans chaque ligne de ces exports. Il faut conserver `sft.jsonl`, les bilans et les manifestes associés pour retrouver la provenance ; la ligne d’entraînement seule ne suffit pas.

Sources : [ReviewPacket](../../src/supervised_fine_tuning/data/review_packet.py), [TriageDraft](../../src/supervised_fine_tuning/data/triage_draft.py), [ProjectCorpus](../../src/supervised_fine_tuning/data/project_corpus.py) et [SourceProvenance](../../src/supervised_fine_tuning/data/source_provenance.py).

## 5. Preuve de désidentification commune au SFT et au DPO

| Champ sous `desidentification` | Type / valeur | Fonction |
| --- | --- | --- |
| `moteur` | `presidio` | Moteur déclaré pour le traitement |
| `configuration_sha256` | SHA-256 | Empreinte de la configuration NLP utilisée |
| `contenu_sha256` | SHA-256 | Empreinte des champs textuels traités, après masquage |
| `langue` | `fr` ou `en` | Langue du traitement ; le parcours DPO exige `en` |

Pour le SFT, l’empreinte porte sur les champs présents parmi `user`, `answer`, `chosen`, `rejected`. Pour le DPO, elle porte sur `prompt`, `chosen`, `rejected`, tableaux de messages inclus. Elle ne couvre pas toutes les métadonnées de la ligne : modifier un `split`, par exemple, relève d’autres contrôles.

Les calculs ne sont pas interchangeables :

| Empreinte | Entrée et sérialisation |
| --- | --- |
| `empreinte_contenu`, `annotation_sha256` | Objet JSON complet, clés triées, Unicode conservé, séparateurs compacts, valeurs NaN refusées, encodage UTF-8 |
| `desidentification.contenu_sha256` | Objet des seuls champs définis par le préparateur, clés triées, Unicode conservé, séparateurs JSON par défaut, UTF-8 |
| `desidentification.configuration_sha256` | Configuration JSON, clés triées, autres options de sérialisation par défaut, UTF-8 |
| Empreinte d’un fichier | Octets du fichier ; une modification de mise en forme peut changer l’empreinte |

Une preuve absente ou incompatible bloque la validation. Le contrôle SFT réanalyse les textes ; les reprises DPO et certains audits vérifient les preuves sans relancer toute l’analyse NLP. Ces empreintes ne sont ni des signatures indépendantes ni une attestation d’anonymat.

Sources : [PrivacyPreparation](../../src/feature_engineering/privacy/privacy_preparation.py) et [DpoPrivacyPreparation](../../src/feature_engineering/privacy/dpo_privacy_preparation.py).

## 6. Préférences et préparation DPO

### 6.1. Enregistrement de préférence

| Champ | Type | Règle |
| --- | --- | --- |
| `prompt` | tableau de messages | Contexte commun aux deux réponses |
| `chosen` | tableau de messages | Réponse préférée, un message assistant final dans le parcours actuel |
| `rejected` | tableau de messages | Réponse rejetée, un message assistant final dans le parcours actuel |
| `desidentification` | objet | Preuve définie en section 5 |

Un message contient `role` (parmi `system`, `user`, `assistant`) et `content` (chaîne). Les exports DPO ne portent pas le bloc `identity` du SFT ni un statut de revue humaine. Les préférences sont conservées depuis la source ; leur nom `chosen` ne prouve pas une validation médicale par le projet. La partition est indiquée par le fichier d’export, sans champ `split` dans chaque ligne.

### 6.2. Rapport `preparation_dpo.json`

| Champ | Type | Description |
| --- | --- | --- |
| `mode` | chaîne | Mode de préparation, actuellement `ultramedical_presidio_disjoint_v2` |
| `dataset` | chaîne | `TsinghuaC3I/UltraMedical-Preference` |
| `partitions` | objet d’entiers | Effectifs `train`, `validation`, `test` |
| `sources` | objet | Clés source `train`, `dev`, `test`, contenant chacune `path` et `sha256` |
| `fichiers` | objet | Clés `dpo_train`, `dpo_validation`, `dpo_test`, contenant chacune `sha256` |
| `exclusions` | objet d’entiers | Paires écartées par partition pour réserver chaque contexte à une seule partition |
| `partitionnement` | objet | Méthode de normalisation et priorité `test`, `validation`, `train` |
| `export_parent_sha256` | chaîne optionnelle | Empreinte du rapport Presidio v1 lors de la séparation d’un export existant |
| `traduction_effectuee` | booléen | `false` dans ce parcours |
| `paires_exportees` | entier | Somme des effectifs des partitions |
| `presidio` | objet | Moteur, langue, empreinte de configuration et compteurs de traitement |

`presidio` contient `moteur`, `langue`, `configuration_sha256`, `politique_cache_sha256`, puis les compteurs entiers `paires_traitees`, `paires_modifiees`, `lots_repris`, `textes_cache`, `textes_calcules`.

Le cache SQLite utilise `key`, `value`, `digest` : empreinte du texte avec politique et langue, texte masqué, empreinte de ce texte masqué. Les points de reprise contiennent `input_sha256`, `rows` et `modified`. Ils conservent donc aussi du contenu et doivent suivre les précautions du [processus RGPD](ProcessusRGPD.md).

Source : [DpoDatasetPipeline](../../src/feature_engineering/base/processing/dpo_dataset_pipeline.py).

Le mode courant réserve les contextes normalisés à une seule partition, avant et après masquage, avec priorité au test puis à la validation. La normalisation NFC neutralise casse et espaces, sans retirer accents ou ponctuation ; la consigne système est exclue de la clé DPO. Les sources restent intactes et les réponses ne sont pas réécrites. Une partition vide bloque la publication, et la lecture avant entraînement contrôle de nouveau la séparation.

Les compteurs Presidio décrivent les paires traitées avant sélection : `presidio.paires_traitees = paires_exportees + somme(exclusions)`. Les exports locaux du 6 décembre contiennent 107 426 paires train, 2 228 validation et 777 test. Le notebook peut séparer un export Presidio v1 après contrôle des sources, de la configuration et des preuves, sans nouvelle analyse NLP. Les fichiers publiés ne conservent pas les clés temporaires de travail. Les manifestes des runs antérieurs restent associés à leurs propres données.

## 7. Bilans SFT et manifestes d’entraînement

### 7.1. Préparation et sélection SFT

Les rapports utilisent notamment les champs suivants, selon l’étape :

| Champs | Type | Usage |
| --- | --- | --- |
| `annotations_ia_acceptees`, `selection_partielle_autorisee`, `validation_technique` | booléens | Conditions de sélection et résultat technique dans `selection_sft.json` |
| `conversations_selectionnees`, `conversations_disponibles`, `conversations_cibles` | entiers | Volumes sélectionnés, disponibles et objectif |
| `complet`, `quotas_atteints`, `manquants` | booléens / objet de compteurs | Atteinte des quotas et déficits |
| `sft_sha256` | SHA-256 | Empreinte de `sft.jsonl` dans le rapport de sélection |
| `corpus`, `root`, `system_prompt` | chaînes | Nom du corpus, racine de préparation et consignes |
| `seed`, `max_length` | entiers | Reproductibilité et limite de tokens |
| `sft`, `repartition`, `taches_par_partition` | objets | Effectifs par partition, tâche et priorité |
| `partitionnement` | objet | Méthode et graine du contrôle des groupes, sources et textes |
| `echantillonnage` | objet | Nom conservé pour compatibilité ; statistiques des tokens assistant du train |
| `repartition_stratifiee`, `stratification_approximative`, `proportions_par_partition` | booléens | Description de la répartition finale, sans exiger des proportions exactes |
| `ratios_partitions` | objet d’entiers | Cibles relatives : train 80, validation 10, test 10 |
| `origines_sft` | objet de tableaux | Tâches associées aux conversations de chaque partition |
| `fichiers` | objet | Fichiers d’entrée avec `path` et `sha256` |
| `exports_conversations` | objet | Description des exports finaux par partition |
| `annotations_sha256`, `presidio_configuration_sha256` | SHA-256 | Version du référentiel d’annotations et de la configuration de masquage |
| `tokenizer` | objet | `repo_id`, `revision`, `sha256` |
| `presidio` | objet | Compteurs de textes/conversations modifiés, marqueurs présents et résultat du contrôle d’export |
| `pret_entrainement`, `etape` | booléen / chaîne | État technique du bilan ; ne signifie pas validation clinique |

### 7.2. Manifestes SFT/DPO

La préparation SFT finale utilise uniquement `StratifiedSftSelector`. `AssistantTokenStatistics.measure()` mesure ensuite la supervision par tâche sans sélectionner, recopier ou modifier les conversations. Sous `echantillonnage`, les champs `methode`, `copies_triage`, `tokens_assistant_avant`, `tokens_assistant_apres` et `precision` restent compatibles avec les manifestes enregistrés : les compteurs avant/après sont identiques et `copies_triage=1`. Les expériences partagent `TrainingExperiment`, situé dans `training/base`, pour les paramètres techniques, les bilans et la publication.

| Champ | Type | Portée |
| --- | --- | --- |
| `training_date` | chaîne UTC compacte | Identifie l’exécution, par exemple `20261127T112507627638Z` |
| `corpus` | chaîne | Corpus déclaré pour le run |
| `model`, `revision` | chaînes | Modèle de base et révision utilisés |
| `preparation` | objet | Rapport de préparation embarqué ; le DPO ajoute notamment `dpo_dataset` |
| `mode_essai` | booléen | Distingue une exécution d’essai |
| `seed`, `versions`, `fichiers`, `template_sha256`, `effectifs`, `indices_validation` | entier / objets / tableaux / empreinte | Champs présents dans le manifeste SFT courant pour reproduire et contrôler l’exécution |
| `sft_config`, `lora_config`, `arret_anticipe` | objets | Paramètres SFT, adaptation LoRA et arrêt anticipé du manifeste SFT |
| `sft_run`, `sft_run_id` | chaînes | Chemin et identifiant du parent SFT dans le manifeste DPO |
| `dpo_config` | objet | Paramètres du post-entraînement DPO |

Les configurations sérialisées dépendent des versions des bibliothèques. Le chemin `current` peut changer de contenu : la date du run, les révisions et les empreintes sont nécessaires pour lever cette ambiguïté. Les manifestes historiques peuvent différer du schéma courant ; leur présence ne garantit pas que leurs sources soient encore disponibles.

Sources : [pipeline SFT](../../src/feature_engineering/base/processing/target_dataset_pipeline.py), [manifeste SFT courant](../../runs/clinical_triage_sft/current/manifest.json) et [manifeste DPO courant](../../runs/clinical_triage_dpo/current/manifest.json).

### 7.3. Export fusionné pour vLLM

`docker_deployment/export_vllm.py` écrit un `export_manifest.json` dans le dossier du modèle fusionné. Il contient `policy`, `model`, `revision`, `run_id`, `source_files` (empreintes des artefacts sources) et `merge` (méthode de fusion). La fusion inclut les matrices LoRA et les ajustements des tokens de dialogue ; les poids sont exportés en BF16. Ce manifeste est distinct du manifeste d’entraînement et de celui de la livraison versionnée.

## 8. Journal d’audit et provenance des réponses

### 8.1. Table SQLite `events`

| Colonne | Type SQLite | Contrainte / rôle |
| --- | --- | --- |
| `sequence` | `INTEGER` | Clé primaire auto-incrémentée |
| `request_id` | `TEXT` | Obligatoire ; corrèle les événements d’une même requête |
| `kind` | `TEXT` | Obligatoire ; nature de l’événement |
| `payload` | `TEXT` | Objet JSON obligatoire contenant les données de l’événement |
| `previous_hash` | `TEXT` | Empreinte du précédent événement ; 64 zéros au début de la chaîne |
| `event_hash` | `TEXT` | SHA-256 de la concaténation `previous_hash + payload` |

Le `payload` contient toujours `schema_version` (entier, actuellement `1`), `request_id`, `kind` et `timestamp` (chaîne ISO 8601 en UTC). La lecture par l’API expose ce JSON sous le nom `event`, avec `sequence`, `previous_hash` et `event_hash` autour.

### 8.2. Champs variables selon l’événement

| `kind` | Métadonnées principales |
| --- | --- |
| `started` | `actor`, `version`, `task`, `max_new_tokens`, `max_input_tokens`, `application_revision`, `application_source_sha256`, `question` protégée |
| `completed` | `duration_seconds`, `inference_input`, `answer`, `result`, `provenance` |
| `failed` | `error_type`, `duration_seconds` |
| `logs_read` | `actor`, `filter_request_id`, `after`, `limit`, `include_content` |
| `integrity_read` | `actor` |

Pour une génération, `result` conserve notamment `version` (`baseline`, `sft`, `sft_dpo`), `model_id`, `revision`, `run_id`, `trial_mode`, `task`, les nombres de tokens, `limit_reached` et les empreintes de l’entrée et du prompt. `provenance` conserve `adapter_files`, `system_prompt_sha256`, `base_system_prompt_sha256`, `training_system_prompt_sha256`, `chat_template_sha256`, `do_sample` et `repetition_penalty`.

Un contenu protégé est un objet contenant `sha256`, auquel s’ajoute `encrypted` lorsqu’une clé est configurée. Sans clé, `question` et `answer` sont normalement représentées par leur empreinte seule, mais `inference_input`, conservée avec `retain=True`, contient `text` en clair lorsqu’elle est disponible. L’absence de clé ne rend donc pas le journal dépourvu de contenu sensible. `inference_input` peut aussi être `null` si le générateur n’a pas capturé l’entrée.

La capture dépend du moteur : Transformers fournit `messages`, `format_chat`, `rendered_prompt`, `model_inputs`, `generation_kwargs` et `generation_config`. vLLM fournit `engine`, `messages` et `request`, avec notamment les identifiants de tokens envoyés dans `prompt`, le budget et les paramètres de génération. Le journal protège la sérialisation de cette capture ; il ne rend pas les deux structures identiques.

Sources : [AuditJournal](../../src/tracabilite/journal.py), [AskService](../../src/api/services/ask_service.py) et [routes d’audit](../../src/tracabilite/routes.py).

## 9. Règles d’intégrité et portée RGPD

Les contrôles relient les identités aux sources auditées, refusent les annotations obsolètes et comparent les preuves Presidio au contenu exporté. Les groupes SFT servent à contrôler la séparation des partitions. Le DPO conserve l’affectation des sources et réserve les contextes à une seule partition, avant et après désidentification, avec priorité au test puis à la validation.

Les identifiants sources, chemins, empreintes et groupes permettent des rapprochements avec les corpus d’origine. Ils doivent être traités comme des informations de traçabilité à accès maîtrisé. Les textes de justification, caches et entrées d’inférence peuvent contenir des informations sensibles. Le masquage et le chiffrement ont des fonctions distinctes ; aucun des deux ne constitue à lui seul une preuve de conformité complète.

Les compléments suivants restent à définir dans la gouvernance du projet, sans être présentés comme des champs existants :

| Complément proposé | Emplacement à définir | Objectif |
| --- | --- | --- |
| Licence, provenance juridique, base de réutilisation | Catalogue des corpus | Documenter les conditions d’usage |
| Responsable du traitement et finalité | Registre de traitement | Relier la documentation technique à la gouvernance |
| Durée de conservation et règle de suppression | Politique par catégorie d’artefacts | Couvrir sources, caches, exports, journaux et sauvegardes |
| Identité du relecteur et date de revue | Historique de revue | Compléter les statuts et attestations actuels |
| Version explicite des schémas de corpus | Contrats de données | Permettre l’évolution et la migration des formats |
