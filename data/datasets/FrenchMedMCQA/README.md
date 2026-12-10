---
dataset_info:
  features:
  - name: id
    dtype: string
  - name: question
    dtype: string
  - name: answer_a
    dtype: string
  - name: answer_b
    dtype: string
  - name: answer_c
    dtype: string
  - name: answer_d
    dtype: string
  - name: answer_e
    dtype: string
  - name: correct_answers
    sequence:
      class_label:
        names:
          '0': a
          '1': b
          '2': c
          '3': d
          '4': e
  - name: type
    dtype: string
  - name: subject_name
    dtype: string
  - name: number_correct_answers
    dtype:
      class_label:
        names:
          '0': '1'
          '1': '2'
          '2': '3'
          '3': '4'
          '4': '5'
  splits:
  - name: train
    num_bytes: 1029583
    num_examples: 2171
  - name: validation
    num_bytes: 140202
    num_examples: 312
  - name: test
    num_bytes: 291607
    num_examples: 622
  download_size: 882152
  dataset_size: 1461392
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
---
