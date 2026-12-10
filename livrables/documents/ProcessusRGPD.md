# Justification du processus RGPD suivi

## 1. Objet et périmètre

Le processus vise à limiter l’exposition de données personnelles lors de la préparation des corpus, de l’entraînement SFT/DPO et de l’utilisation de l’API, dans le périmètre décrit par le [README](../../README.md). Le POC utilise MediQAl, FrenchMedMCQA et MedQuAD pour le SFT, et UltraMedical-Preference pour le DPO. Le périmètre couvre les corpus et le prototype. Aucune intégration à un dossier patient hospitalier n’est documentée dans le dépôt.

La démarche consiste à préserver les informations médicales utiles tout en retirant les identifiants détectés, puis à vérifier les données avant leur utilisation. Les sources restent distinctes des exports transformés pour permettre leur traçabilité. Cette séparation implique que les sources demeurent elles-mêmes à protéger.

Ce document décrit les mesures techniques du projet. La base légale, les conditions de réutilisation des corpus et les procédures organisationnelles restent à documenter pour compléter l’analyse de conformité.

## 2. Qualification des données et justification des choix

Les textes médicaux peuvent contenir des identifiants directs et des éléments indirectement identifiants : situation clinique rare, âge, date ou localisation. Par prudence, les données désidentifiées restent considérées comme potentiellement personnelles tant que leur anonymat n’a pas été démontré. La CNIL distingue l’anonymisation de la pseudonymisation et demande d’évaluer les risques d’individualisation, de corrélation et d’inférence. Le masquage automatique ne suffit pas à démontrer leur disparition. [Source : CNIL, anonymisation de données personnelles](https://www.cnil.fr/fr/technologies/lanonymisation-de-donnees-personnelles).

| Choix du projet | Justification | Limite à prendre en compte |
| --- | --- | --- |
| Corpus existants et traitements locaux | Réutiliser les ressources du POC et limiter les transmissions à des services externes pendant les traitements | La disponibilité d’un corpus ne prouve ni sa licéité de réutilisation ni son anonymat |
| Masquage avant export d’entraînement | Réduire la présence d’identifiants dans les données apprises et le risque de restitution par le modèle | Des faux négatifs et des identifiants indirects restent possibles |
| Conservation des informations cliniques | Garder les symptômes, le contexte et les réponses nécessaires aux tâches médicales | L’utilité clinique doit être mise en balance avec le risque de réidentification |
| Empreintes et manifestes | Relier les traitements à une version des données et détecter des modifications | Une empreinte prouve une correspondance technique, pas l’absence de données personnelles |

## 3. Processus effectivement implémenté

### 3.1. Désidentification des textes

Le moteur [PresidioRedactor](../../src/feature_engineering/privacy/presidio_redactor.py) utilise Presidio avec les modèles spaCy locaux français et anglais déclarés dans [presidio.json](../../src/feature_engineering/configuration/presidio.json). L’absence d’une dépendance ou d’un modèle requis provoque une erreur : le traitement ne poursuit pas silencieusement sans moteur de détection.

Les catégories recherchées sont les personnes (`PERSON`), téléphones, courriels, IBAN, cartes bancaires et adresses IP. Les plages détectées sont remplacées par le marqueur générique `[IDENTIFIANT_MASQUE]`, sans table de correspondance créée par ce moteur. Les chevauchements sont fusionnés et les marqueurs existants préservés. L’analyse est répétée jusqu’à stabilisation, avec un maximum de huit passages ; une non-stabilisation bloque le traitement. Le moteur ne journalise pas les textes qu’il analyse.

Ce choix réduit l’exposition des identifiants directs tout en conservant la structure des conversations. Les dates, lieux, identifiants de dossier et combinaisons cliniques rares ne sont pas couverts de manière exhaustive par cette liste. La stabilisation signifie que le détecteur ne modifie plus le texte ; elle ne mesure pas son taux de faux négatifs.

### 3.2. Préparation et contrôle SFT

[PrivacyPreparation](../../src/feature_engineering/privacy/privacy_preparation.py) applique le masquage aux champs textuels présents parmi `user`, `answer`, `chosen` et `rejected`. Le traitement travaille sur une copie de l’enregistrement. Après désidentification, il remet le statut à `ia` et réinitialise les attestations de revue présentes : une validation antérieure ne doit pas être conservée pour un contenu qui vient de changer.

Chaque enregistrement reçoit une preuve contenant le moteur, la langue, l’empreinte SHA-256 de la configuration et celle des textes transformés. Le contrôle refuse une preuve absente, une configuration différente ou un texte modifié. Il réanalyse également les textes et refuse ceux dans lesquels le moteur détecte encore un identifiant. Le résumé du traitement conserve des compteurs de modifications et de marqueurs, sans recopier les identifiants sources.

Cette preuve lie le contrôle au contenu exact destiné à l’export. Elle est un contrôle de cohérence interne, sans signature indépendante attestant l’exécution du moteur.

### 3.3. Préparation et contrôle DPO

[DpoPrivacyPreparation](../../src/feature_engineering/privacy/dpo_privacy_preparation.py) masque en anglais le contenu de tous les messages de `prompt`, `chosen` et `rejected`, en conservant les rôles et les préférences originales. La [préparation DPO](../../src/feature_engineering/base/processing/dpo_dataset_pipeline.py) traite les partitions officielles, sans traduction ni sélection clinique.

La déduplication des textes, le cache SQLite et les points de reprise évitent de recalculer les lots terminés. Les clés du cache sont des empreintes intégrant le texte, la langue et la politique ; les valeurs contiennent les textes masqués. La politique de cache dépend de la configuration et du code de désidentification. Les points de reprise sont liés aux sources et les preuves des enregistrements sont vérifiées avant export.

Il faut distinguer cette vérification de preuves d’une nouvelle analyse NLP complète : la reprise des lots et l’audit d’intégrité ne relancent pas systématiquement Presidio sur tous les textes. Le cache et les points de reprise restent à protéger et à inclure dans la politique de conservation, car ils contiennent des textes dont l’anonymat n’est pas garanti.

La préparation courante réserve les contextes normalisés à une seule partition avant et après masquage, sans réécrire les réponses. La séparation d’un export Presidio existant réutilise ses textes après vérification des empreintes des sources, de la configuration et des preuves ; elle ne constitue pas un nouveau passage du détecteur. Les sources et les artefacts des anciens entraînements restent distincts des nouveaux exports.

### 3.4. Traçabilité de l’API

L’inférence et l’annotation sont prévues localement avec Qwen et Ollama. Cette architecture réduit les transmissions applicatives à des fournisseurs externes ; elle ne démontre pas à elle seule l’absence de synchronisation, de sauvegardes distantes ou de transferts liés à l’environnement d’exécution.

Pour l’inférence, l’API utilise soit Transformers/PEFT, soit un serveur vLLM local. Dans le déploiement Compose vLLM, les messages tokenisés transitent sur le réseau interne vers `/v1/completions` ; seul le port FastAPI est publié sur l’interface locale : 8000 pour GitLab et 8001 pour le lancement manuel ou GitHub, selon la configuration. Le port vLLM reste interne. Les modèles fusionnés, leurs manifestes et leurs volumes doivent être inclus dans les règles d’accès et de conservation.

Le [journal d’audit](../../src/tracabilite/journal.py) conserve les événements, les identifiants de requête et la provenance des générations. Les événements sont chaînés par empreintes. Les [routes d’audit](../../src/tracabilite/routes.py) exigent `API_AUDIT_TOKEN`, masquent le contenu par défaut et tracent les consultations. Ce jeton protège la consultation des journaux ; il ne constitue pas un dispositif complet d’habilitation des utilisateurs de l’API.

`API_AUDIT_CONTENT_KEY` permet de chiffrer les contenus conservés. **Sans clé, l’entrée complète d’inférence est stockée en clair**, car le [service d’inférence](../../src/api/services/ask_service.py) demande sa conservation avec `retain=True`. La désidentification des corpus d’entraînement ne s’applique pas automatiquement aux nouvelles questions de l’API. La base, ses sauvegardes et la clé doivent donc être protégées séparément. Le chaînage détecte certaines altérations, mais ne constitue pas un archivage immuable certifié.

## 4. Éléments de preuve et état observé

Le [README](../../README.md), l’[audit local des sources](../../data/processed_annotations/audit_sources.json) et le [bilan de préparation DPO](../../data/processed_training/dpo/preparation_dpo.json) décrivent les effectifs suivants :

- 4 676 conversations SFT, réparties en 3 741 exemples d’entraînement, 469 de validation et 466 de test ;
- 107 426 préférences DPO d’entraînement, 2 228 de validation et 777 de test dans les exports locaux courants ;
- validation technique SFT avec Presidio et tokenizer local ;
- audit DPO des preuves et empreintes, sans nouvelle analyse NLP exhaustive ;
- aucune revue humaine attestée sur les 4 676 conversations SFT, toutes encore au statut `ia`.

Le run DPO du 28 novembre et la livraison figée `livrables/v1.0.0` conservent leurs données d’origine : 109 353 paires train, 2 232 validation et 777 test. La préparation actuelle ne modifie pas ces résultats ni les poids déjà entraînés. La suite locale compte 340 tests réussis. Ces constats documentent un traitement technique et sa traçabilité ; ils ne démontrent ni une anonymisation irréversible, ni une validation clinique, ni une revue humaine exhaustive.

## 5. Conditions restant à formaliser

Les obligations applicables doivent être déterminées selon les traitements réels. Le RGPD prévoit notamment les principes de minimisation et de conservation limitée, une base juridique pour le traitement et des conditions particulières pour les données de santé. [Référence : RGPD, articles 5, 6 et 9](https://eur-lex.europa.eu/eli/reg/2016/679/oj/fra).

Les éléments suivants ne sont pas démontrés par les mesures techniques décrites et restent à documenter avant une utilisation de données réelles :

| Point à formaliser | Résultat attendu |
| --- | --- |
| Gouvernance et licéité | Identifier le responsable de traitement, les intervenants et le DPO ; vérifier les licences, la provenance et les conditions de réutilisation de chaque corpus ; documenter la base légale et, si nécessaire, la condition applicable aux données de santé |
| Information et droits | Définir l’information des personnes et la procédure de réception et de traitement des demandes de droits applicables |
| Conservation et effacement | Fixer des durées justifiées pour les sources, annotations, exports, caches, journaux, sauvegardes et modèles ; prévoir le traitement d’un retrait de données ayant servi à l’entraînement |
| Sécurité d’exploitation | Définir les habilitations, protéger les communications et le stockage, gérer les secrets et vérifier l’environnement de sauvegarde et de synchronisation |
| Analyse des risques | Évaluer les identifiants résiduels et la mémorisation par le modèle ; déterminer avec le DPO si une AIPD est requise et la réaliser lorsqu’elle l’est |
| Incidents | Définir la détection, la qualification, le traitement et les notifications applicables en cas de violation |

Les déclencheurs SQLite du journal empêchent les suppressions ordinaires : une politique d’effacement ou de rotation doit être conçue en cohérence avec la traçabilité. Aucun mécanisme de purge automatique des journaux n’est documenté dans le dépôt. Les exigences de sécurité et d’analyse d’impact doivent être adaptées au risque du traitement. [Référence : RGPD, articles 25, 32 et 35](https://eur-lex.europa.eu/eli/reg/2016/679/oj/fra).

## 6. Bilan du processus suivi

Le processus apporte une réduction concrète des identifiants détectables dans les corpus, des contrôles bloquants et une traçabilité des versions utilisées. Le maintien des informations cliniques répond à la finalité du POC, avec un risque résiduel à évaluer. La qualification retenue pour ce livrable est donc celle d’une **désidentification technique contrôlée**, dont la portée et les limites sont explicites. Une conclusion de conformité RGPD complète nécessite les validations juridiques, organisationnelles et de sécurité qui restent à obtenir.
