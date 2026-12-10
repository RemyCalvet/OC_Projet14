---
dataset_info:
  features:
  - name: document_id
    dtype: string
  - name: document_source
    dtype: string
  - name: document_url
    dtype: string
  - name: category
    dtype: string
  - name: umls_cui
    dtype: string
  - name: umls_semantic_types
    dtype: string
  - name: umls_semantic_group
    dtype: string
  - name: synonyms
    dtype: string
  - name: question_id
    dtype: string
  - name: question_focus
    dtype: string
  - name: question_type
    dtype: string
  - name: question
    dtype: string
  - name: answer
    dtype: string
  splits:
  - name: train
    num_bytes: 34989308
    num_examples: 47441
  download_size: 10718159
  dataset_size: 34989308
task_categories:
- question-answering
language:
- en
tags:
- medical
size_categories:
- 10K<n<100K
---
# Dataset Card for "MedQuAD"

This dataset is the converted version of [MedQuAD](https://github.com/abachaa/MedQuAD/tree/master). Some notes about the data:
* Multiple values in the `umls_cui`, `umls_semantic_types`, `synonyms` columns are separated by `|` character.
* Answers for [`GARD`, `MPlusHerbsSupplements`, `ADAM`, `MPlusDrugs`] sources (31,034 records) are removed from the original dataset to respect the MedlinePlus copyright.
* UMLS (`umls`): Unified Medical Language System
* CUI (`cui`): Concept Unique Identifier

## Question type discrepancies between the paper and dataset
We noticed there are minor discrepancies between the question types mentioned in the paper and the question types in the dataset. Here is a list of these discrepancies and how you can map types in the dataset to those in the paper:

| **Dataset question type** | **Paper question type** |
| --- | --- |
| how can i learn more | learn more |
| brand names of combination products | brand names |
| other information | information |
| outlook | prognosis |
| exams and tests | diagnosis (exams and tests) |
| stages | ? |
| precautions | ? |
| interaction**s** with herbs and supplements | interaction with herbs and supplements |
| when to contact a medical professional | contact a medical professional |
| research | research (or clinical trial) |
| interaction**s** with medications | interaction with medications |
| interaction**s** with foods | interaction with food |


## Reference
If you use MedQuAD, please cite the original paper:
```
@ARTICLE{BenAbacha-BMC-2019,
            author  = {Asma {Ben Abacha} and Dina Demner{-}Fushman},
            title   = {A Question-Entailment Approach to Question Answering},
            journal = {{BMC} Bioinform.},
            volume  = {20},
            number  = {1},
            pages   = {511:1--511:23},
            year    = {2019},
            url = {https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-019-3119-4}
}
```