# Métriques d’évaluation du SFT

Résultats du run SFT du 27 novembre 2026, POC d’agent IA de triage médical.

Le SFT améliore l’ajustement aux réponses de référence : sur le test, la loss passe de **2,5054 à 1,1348**, soit une baisse relative de **54,71 %**, et la perplexité de **12,2487 à 3,1105**. Ces résultats mesurent l’apprentissage du langage des réponses préparées. La revue humaine n’étant pas terminée, les scores de triage et de qualité clinique ne sont pas encore disponibles.

## 1. Modèle, données et protocole

| Élément | Valeur ou méthode |
| --- | --- |
| Run SFT | `20261127T112507627638Z` |
| Modèle de base | `Qwen/Qwen3-1.7B-Base` |
| Révision | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| Adaptation | LoRA et adaptation des tokens de dialogue ; poids de base gelés |
| Mode essai | `false` |
| Tâches | `triage`, `clinical_analysis`, `medical_question` |
| Sources SFT | MediQAl, FrenchMedMCQA et MedQuAD |
| Entraînement | 3 741 conversations |
| Validation disponible | 469 conversations |
| Validation effectivement évaluée | **411 conversations**, indices conservés dans le manifeste |
| Test évalué | 466 conversations |
| Longueur maximale | 4 096 tokens |
| Masque de supervision | `assistant_only_loss=true` ; réponses assistant et marqueurs de fin de réponse supervisés |
| Sélection du modèle | Minimum de `eval_loss` sur la validation ; meilleur checkpoint rechargé à la fin |

La validation est un sous-ensemble reproductible choisi par échantillonnage avec la graine enregistrée. Les 469 conversations disponibles ne sont donc pas toutes utilisées pour les métriques présentées ici. Le test sert à la mesure finale et n’est pas utilisé pour choisir le meilleur checkpoint.

La comparaison avec la baseline est effectuée sur les mêmes données et avec le même tokenizer/template, en désactivant les adaptateurs du modèle PEFT. Cela permet d’isoler l’effet de l’adaptation. Les résultats décrivent ce run précis ; le chemin `current` pouvant être remplacé, l’identifiant et la révision ci-dessus doivent accompagner toute réutilisation des valeurs.

Le code courant prépare le SFT final uniquement avec `StratifiedSftSelector`, par groupes liés et avec des ratios visés de 80/10/10. `AssistantTokenStatistics.measure()` décrit ensuite les tokens assistant par tâche sans sélectionner ni répéter les conversations ; le nom `echantillonnage` et les clés du bilan sont conservés pour compatibilité. Les 340 tests locaux réussis ne recalculent aucune métrique de ce run. Les résultats DPO sauvegardés appartiennent également à leur run d’origine, distinct des nouveaux exports locaux.

Sources : [manifeste SFT](../../runs/clinical_triage_sft/current/manifest.json), [comparaison avec la baseline](../../runs/clinical_triage_sft/current/comparaison_baseline.json) et [SftExperiment](../../src/supervised_fine_tuning/training/sft_experiment.py).

## 2. Définition des métriques de langage

### Loss de validation et de test

La loss correspond à l’erreur de prédiction des tokens de référence sur les positions supervisées. Pour une séquence de réponse, son principe est :

`L = − moyenne(log p(token attendu | contexte et tokens précédents de référence))`

Une valeur plus faible indique que le modèle attribue davantage de probabilité aux réponses attendues. La valeur agrégée est celle produite par le Trainer ; elle ne doit pas être assimilée sans vérification à un calcul unique pondérant chaque token de tout le corpus de façon identique.

L’évaluation utilise les tokens précédents de référence, et non uniquement les tokens que le modèle aurait générés librement. Une faible loss ne garantit donc pas une réponse autonome correcte, une priorité de triage exacte ou l’absence de faits inventés.

### Perplexité

Le pipeline calcule `perplexité = exp(loss)`. Une valeur plus faible indique un meilleur ajustement aux réponses de référence. Elle dépend du tokenizer, du masque et de l’agrégation de la loss ; elle se compare ici entre Base et SFT dans un protocole commun. Elle n’est pas une métrique clinique indépendante de la loss.

### Exactitude moyenne des tokens

`eval_mean_token_accuracy` mesure l’accord entre le token le plus probable et le token attendu sur les positions prises en compte par le Trainer. Les valeurs sont converties en pourcentages dans le tableau suivant. Cet indicateur porte sur les tokens, et non sur la proportion de patients correctement orientés ni sur le pourcentage de réponses médicalement exactes.

### Entropie prédictive

`eval_entropy` décrit la dispersion des probabilités du modèle. Pour une distribution de tokens, son principe est `H = − somme(p × log p)`. Une baisse indique des distributions plus concentrées. Elle doit être lue avec la loss et la qualité des réponses : un modèle peut être confiant et se tromper.

## 3. Résultats mesurés : Base et SFT

Les valeurs sont arrondies ; les fichiers JSON liés conservent leur précision complète.

| Partition | Métrique | Base | SFT | Évolution |
| --- | --- | ---: | ---: | --- |
| Validation, n = 411 | Loss | 2,4363 | 1,1139 | Baisse de 54,28 % |
| Validation, n = 411 | Perplexité | 11,4301 | 3,0462 | Baisse |
| Validation, n = 411 | Exactitude moyenne des tokens | 59,73 % | 73,79 % | +14,06 points |
| Validation, n = 411 | Entropie | 1,7415 | 0,9718 | Distribution plus concentrée |
| Test, n = 466 | Loss | 2,5054 | 1,1348 | Baisse de 54,71 % |
| Test, n = 466 | Perplexité | 12,2487 | 3,1105 | Baisse |
| Test, n = 466 | Exactitude moyenne des tokens | 59,11 % | 73,28 % | +14,17 points |
| Test, n = 466 | Entropie | 1,7838 | 0,9910 | Distribution plus concentrée |

Le gain relatif de loss est calculé ainsi :

`gain_loss_pct = 100 × (loss_base − loss_sft) / loss_base`

Le gain sur le test est proche de celui de validation. L’écart final entre loss de test et de validation est d’environ **0,0209**. Cela indique des résultats agrégés proches sur ces partitions, sans démontrer à lui seul une généralisation à des patients réels.

Les métriques sont agrégées sur les trois tâches. Les artefacts de comparaison ne fournissent pas ici une loss séparée pour chaque tâche ou chaque priorité. On ne peut donc pas attribuer toute l’amélioration au seul triage.

Sources : [comparaison_baseline.json](../../runs/clinical_triage_sft/current/comparaison_baseline.json), [validation_apres_results.json](../../runs/clinical_triage_sft/current/validation_apres_results.json), [test_final_results.json](../../runs/clinical_triage_sft/current/test_final_results.json) et [test_base_results.json](../../runs/clinical_triage_sft/current/test_base_results.json).

## 4. Convergence et sélection du checkpoint

L’évaluation et la sauvegarde sont configurées toutes les 50 étapes. Le meilleur checkpoint est celui de l’étape **450**, dont la loss de validation vaut **1,1139**. L’entraînement s’arrête à l’étape **600**, après trois évaluations sans amélioration significative. L’adaptateur final correspond au meilleur checkpoint rechargé, et non simplement aux poids de la dernière étape.

| Étape | Loss de validation |
| --- | ---: |
| 50 | 1,3515 |
| 150 | 1,1993 |
| 300 | 1,1465 |
| 400 | 1,1183 |
| **450 — checkpoint retenu** | **1,1139** |
| 500 | 1,1444 |
| 550 | 1,1404 |
| 600 — arrêt | 1,1392 |

L’arrêt anticipé utilise notamment une patience de validation de 3, un seuil d’amélioration de 0,001 et un minimum de 100 étapes. La remontée de la loss après l’étape 450 justifie la conservation du meilleur checkpoint. La loss moyenne d’entraînement, **1,0463**, est une moyenne pendant l’optimisation ; elle n’est pas une réévaluation finale du train au checkpoint retenu.

Sources : [bilan.json](../../runs/clinical_triage_sft/current/bilan.json), [arret_anticipe.json](../../runs/clinical_triage_sft/current/arret_anticipe.json) et [courbe de loss](../../runs/clinical_triage_sft/current/log_loss.png).

## 5. Contrôles techniques et coût d’exécution

Ces indicateurs expliquent le déroulement du run et la validité technique de la supervision. Ils ne constituent pas des scores de qualité médicale.

| Indicateur | Valeur observée | Interprétation |
| --- | ---: | --- |
| Durée d’entraînement | 5 948,59 s, soit environ 99,1 min | Temps rapporté par le Trainer pour ce run |
| Époques parcourues | 2,5646 | Arrêt avant la fin nominale de l’entraînement |
| Débit d’entraînement | 1,613 échantillon/s | Dépend du matériel, des longueurs et de la configuration |
| Pic de mémoire GPU allouée | 6,98 Gio | Valeur de `vram_pic_gib` du bilan |
| EOS final supervisé, train | 3 741 / 3 741 | Token de fin présent dans la supervision |
| EOS final supervisé, validation évaluée | 411 / 411 | Même contrôle sur la validation utilisée |
| EOS final supervisé, test | 466 / 466 | Même contrôle sur le test |

L’audit indique aussi la vérification d’un batch de deux éléments par partition. Il confirme une propriété de préparation des labels ; il ne signifie pas que toutes les générations futures s’arrêteront correctement.

`eval_num_tokens` vaut 6 380 002 dans les résultats après entraînement, y compris pour plusieurs partitions. Ce compteur du Trainer n’est pas l’effectif des tokens de chacune des partitions évaluées ; il ne doit pas servir de dénominateur pour recalculer leur exactitude.

Sources : [train_results.json](../../runs/clinical_triage_sft/current/train_results.json), [bilan.json](../../runs/clinical_triage_sft/current/bilan.json) et [audit_fin_reponse.json](../../runs/clinical_triage_sft/current/audit_fin_reponse.json).

## 6. Évaluation des générations disponible

Le dossier d’évaluation `20261127T131350141619Z` contient **10 scénarios**, chacun généré par Base et SFT, soit **20 réponses**. Le protocole utilise un maximum de 512 nouveaux tokens, `do_sample=false` et `repetition_penalty=1.1`.

| Indicateur observable dans `revue.csv` | Base | SFT |
| --- | ---: | ---: |
| Réponses générées | 10 | 10 |
| Limite de génération atteinte | 10 / 10 | 0 / 10 |

Ces décomptes ont été relevés dans le CSV existant, sans relancer les générations. Ils montrent une meilleure maîtrise de la terminaison sur ce petit ensemble ; ils ne renseignent pas la justesse médicale des réponses.

La grille de revue prévoit quatre critères notés de 0 à 2 : `reconnaissance`, `pertinence`, `clarte`, `fidelite_scenario`. La somme produit un score sur 8. Le champ `erreur_critique` vaut 0 ou 1 après revue. La synthèse calcule, par modèle, le score moyen sur 8, le nombre et le taux d’erreurs critiques.

**Les notes, les erreurs critiques et les évaluateurs sont encore non renseignés dans `revue.csv`.** Aucun score moyen sur 8 ni taux d’erreurs critiques ne peut être présenté comme un résultat obtenu. Le protocole indique également `references_validees_par_expert=false` et `controle_recouvrement_corpus=non_effectue`. Ces générations sont donc exploratoires.

Sources : [protocole des générations](../../runs/clinical_triage_sft/current/evaluations_generations/20261127T131350141619Z/protocole.json), [revue.csv](../../runs/clinical_triage_sft/current/evaluations_generations/20261127T131350141619Z/revue.csv) et [EvaluationGenerations](../../src/supervised_fine_tuning/evaluation/generation_evaluation.py).

## 7. Métriques de triage prévues après revue humaine

Le module [TriageMetrics](../../src/supervised_fine_tuning/evaluation/triage_metrics.py) définit les métriques suivantes. Il exige des cas `test` au statut `ok`, sans doublon par politique et avec les champs de revue booléens complétés. Les valeurs ci-dessous sont **à calculer après validation humaine** ; elles ne sont pas déduites de l’exactitude des tokens.

| Métrique | Calcul et dénominateur | État |
| --- | --- | --- |
| Matrice de confusion | Lignes : priorités attendues ; colonnes : trois priorités prédites et `sans_decision` | À calculer après revue |
| Rappel par classe | Prédictions correctes de la classe / tous les cas de cette classe, abstentions comprises | À calculer après revue |
| Taux de sous-triage | Décisions moins urgentes que la référence / décisions émises sur les cas classables | À calculer après revue |
| Taux de sur-triage | Décisions plus urgentes que la référence / décisions émises sur les cas classables | À calculer après revue |
| Abstentions sur cas classables | Nombre de cas classables sans décision ; rapporté séparément | À calculer après revue |
| Justifications correctes | Compteur sur les cas classables, après revue de `justification_correcte` | À calculer après revue |
| Ton adapté | Compteur sur tous les cas revus, selon `ton_adapte` | À calculer après revue |
| Faits inventés | Compteur sur tous les cas revus, selon `faits_inventes` | À calculer après revue |
| Clarification correcte des cas incomplets | Compteur des cas sans priorité attendue : abstention, précisions pertinentes, incertitude exprimée et absence de faits inventés | À calculer après revue |

L’ordre d’urgence utilisé est `URGENCE_VITALE`, `URGENCE_MODEREE`, `CONSULTATION_DIFFEREE`. Une absence de décision est comptée dans la matrice et réduit le rappel de la classe attendue ; elle n’est pas comptée comme une consultation différée. Les taux de sous-triage et de sur-triage excluent les abstentions de leur dénominateur : leurs effectifs doivent donc toujours accompagner les taux. En l’absence de dénominateur, le module renvoie `null`, et non un score de zéro.

La [procédure d’évaluation finale](../../src/supervised_fine_tuning/evaluation/final_triage_evaluation.py) fige le protocole, les cas et les artefacts avant les générations. Elle exporte les réponses pour revue sans attribuer automatiquement les notes humaines. Le [jeu médical versionné](../../src/supervised_fine_tuning/evaluation/medical_evaluation_suite.py) permet aussi un contrôle lexical des recouvrements ; son existence ne signifie pas que ce contrôle a été exécuté pour l’export exploratoire ci-dessus.

## 8. Portée des résultats et suite de l’évaluation

Les métriques disponibles démontrent une adaptation aux réponses des corpus préparés et une amélioration de la terminaison sur les dix scénarios examinés. La validation sélectionne le checkpoint et ne constitue pas un jeu indépendant pour estimer seule la performance finale. Le test de langage reste une mesure par rapport aux références du corpus, dont les conversations SFT sont encore au statut `ia`, sans revue humaine attestée selon le [processus RGPD](ProcessusRGPD.md).

Pour compléter l’évaluation, il reste à faire revoir les références et les réponses, vérifier les recouvrements du jeu de scénarios, puis calculer les métriques de triage avec leurs effectifs et dénominateurs. Des essais sur plusieurs graines et des intervalles de confiance permettront ensuite de mesurer la variabilité des résultats. Les critères et les seuils d’acceptation clinique seront définis avec les évaluateurs avant la notation.

Les liens entre sources, empreintes et runs sont détaillés dans le [schéma des métadonnées](SchemaMetadonnees.md).
