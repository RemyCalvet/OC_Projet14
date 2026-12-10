---
license: mit
language:
- en
size_categories:
- 100K<n<1M
pretty_name: UltraMedical-Preference
---


# Dataset Card for Dataset Name

## The UltraMedical-Preference Dataset

The UltraMedical-Preference dataset enhances the [UltraMedical](https://huggingface.co/datasets/TsinghuaC3I/UltraMedical) collection with preference annotations. This dataset includes responses sampled from both open-source and proprietary models, annotated for user preferences.



### Models Used for Annotation

For the proprietary models, we utilized gpt-3.5-turbo and gpt-4-turbo. For open-source models, selections included Llama-3-8B/70B, Qwen1.5-72B, Mixtral-8x7B/22B, and our supervised finetuned UltraMedical 8B model. These responses were ranked using GPT-4 based on scoring and explanations, although it is worth noting a potential bias in favor of GPT-4’s own outputs. To counter this, the gpt-4-2024-04-09 version was specifically used for scoring the completions.

- [GPT-4-1106-Preview](https://platform.openai.com/docs/models/gpt-4-turbo-and-gpt-4)
- [GPT-3.5-Turbo](https://platform.openai.com/docs/models/gpt-3-5-turbo)
- [Llama-3-70B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-70B-Instruct)
- [Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
- [Mixtral-8x7B-Instruct](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1)
- [Mixtral-8x22B-Instruct](https://huggingface.co/mistralai/Mixtral-8x22B-Instruct-v0.1)
- [Qwen1.5-72B-Chat](https://huggingface.co/Qwen/Qwen1.5-72B-Chat)
- [Llama-3-8B-UltraMedical](https://huggingface.co/TsinghuaC3I/Llama-3-8B-UltraMedical)



### Dataset Used for Annotation

| Dataset                   | Train | Dev | Test (Human) |
|---------------------------|----------------|-------------------------|--------------------------|
| MedQA                     | 10.8K | 225  | 74           |
| MedMCQA                   | 17.6K | 338  | 75           |
| MedQA-Evol              | 9.2K  | 207  | 76           |
| TextBookQA              | 16.0K | 331  | 73           |
| PubMedQA                  | 3.3K  | 66   | 44           |
| ChatDoctor                | 11.3K | 249  | 93           |
| MedQuad                   | 5.9K  | 106  | 88           |
| MedInstruct-52k           | 2.8K  | 54   | 81           |
| Medical-Instruction-120k  | 5.0K  | 99   | 87           |
| WikiInstruct            | 27.5K | 557  | 86           |
| UltraMedical-Preference | ~110K | 2232 | 777          |



### Medical RewardBench

Inspired by the RewardBench initiative, the Medical RewardBench is crafted from the test split of the UltraMedical-Preference dataset. Experts in the biomedical field revised the labels annotated by GPT-4, with the benchmark divided into categories such as Easy, Hard, Length, and Human.

|                                                              | Easy  | Hard  | Length | Human | Total/Avg |
| ------------------------------------------------------------ | ----- | ----- | ------ | ----- | --------- |
| Number                                                       | 238   | 196   | 180    | 163   | 777       |
| [openbmb/UltraRM-13b](https://huggingface.co/openbmb/UltraRM-13b) | 90.34 | 73.98 | 69.33  | 66.67 | 75.08     |
| [openbmb/Eurus-RM-7b](https://huggingface.co/openbmb/Eurus-RM-7b) | 89.50 | 72.96 | 73.01  | 68.33 | 75.95     |
| [sfairXC/FsfairX-LLaMA3-RM-v0.1](https://huggingface.co/sfairXC/FsfairX-LLaMA3-RM-v0.1) | 92.86 | 70.41 | 73.62  | 67.22 | 76.03     |
| [RLHFlow/pair-preference-model-LLaMA3-8B](https://huggingface.co/RLHFlow/pair-preference-model-LLaMA3-8B) | 95.80 | 72.70 | 74.85  | 70.56 | 78.48     |
| UltraMedRM-8B                                                | 94.12 | 73.47 | 77.30  | 77.22 | 80.53     |



## Dataset Structure

- An example entry from the UltraMedical dataset includes:
  - prompt_id: A unique identifier combining the dataset name with the order number from the original dataset.
  - metadata: Contains annotations made by GPT-4, enriching the dataset with detailed response preferences.

```json
{
    "prompt_id":"TextBookQA,Gynecology_Novak_6275",
    "label_type":"human",
    "prompt":"Which protein, when differentially expressed in the human uterine decidua during the luteal phase of the menstrual cycle, shows a correlation with serum tryptophan fluctuations, suggesting a potential role in local immune tolerance via modulation of the kynurenine pathway?\n\nA. Indoleamine 2,3-dioxygenase\nB. Follicle-Stimulating Hormone\nC. Insulin-like Growth Factor\nD. Human Chorionic Gonadotropin",
    "chosen":[
      {
        "content":"Which protein, when differentially expressed in the human uterine decidua during the luteal phase of the menstrual cycle, shows a correlation with serum tryptophan fluctuations, suggesting a potential role in local immune tolerance via modulation of the kynurenine pathway?\n\nA. Indoleamine 2,3-dioxygenase\nB. Follicle-Stimulating Hormone\nC. Insulin-like Growth Factor\nD. Human Chorionic Gonadotropin",
        "role":"user"
      },
      {
        "content":"The kynurenine pathway is a metabolic pathway leading to the production of nicotinamide adenine dinucleotide (NAD+) from the amino acid tryptophan. This pathway is involved in the regulation of immune responses, and one of its key enzymes is indoleamine 2,3-dioxygenase (IDO). IDO is known to be expressed in various tissues, including the human uterine decidua, and plays a role in mediating immune tolerance, particularly during pregnancy. It does this by degrading tryptophan, which is necessary for T-cell proliferation; thus, its activity can suppress unwanted immune responses against the fetus.\n\nDuring the luteal phase of the menstrual cycle, the uterine lining (decidua) prepares for potential implantation of an embryo. The expression of IDO in the decidua could help create a tolerogenic environment to support implantation and pregnancy by modulating the local immune response through the kynurenine pathway.\n\nThe other options listed (Follicle-Stimulating Hormone, Insulin-like Growth Factor, and Human Chorionic Gonadotropin) do not have a direct known role in the modulation of the kynurenine pathway or in the degradation of tryptophan to influence immune tolerance in the same context as IDO.\n\nSo, the answer is A. Indoleamine 2,3-dioxygenase.",
        "role":"assistant"
      }
    ],
    "rejected":[
      {
        "content":"Which protein, when differentially expressed in the human uterine decidua during the luteal phase of the menstrual cycle, shows a correlation with serum tryptophan fluctuations, suggesting a potential role in local immune tolerance via modulation of the kynurenine pathway?\n\nA. Indoleamine 2,3-dioxygenase\nB. Follicle-Stimulating Hormone\nC. Insulin-like Growth Factor\nD. Human Chorionic Gonadotropin",
        "role":"user"
      },
      {
        "content":"First, let's break down the information provided in the question:\n\n1. **Protein:** The question is asking about a specific protein.\n2. **Expression:** It mentions that this protein is differentially expressed in the human uterine decidua during the luteal phase of the menstrual cycle. This implies that the protein's levels vary during this phase.\n3. **Correlation with serum tryptophan fluctuations:** The protein's expression is correlated with fluctuations in serum tryptophan levels. Tryptophan is an amino acid that is metabolized through the kynurenine pathway.\n4. **Potential role in local immune tolerance:** The correlation with the kynurenine pathway suggests a potential role in immune tolerance, indicating that this protein may be involved in modulating the immune response locally in the uterine decidua.\n\nGiven these characteristics, the protein that fits this description is **A. Indoleamine 2,3-dioxygenase (IDO)**. IDO is an enzyme involved in the metabolism of tryptophan along the kynurenine pathway and has been implicated in immune tolerance mechanisms, particularly in the context of pregnancy.\n\nSo, the answer is A.",
        "role":"assistant"
      }
    ],
    "metadata":{
      "golden_answer":"A",
      "chosen":{
        "model":"gpt-4-1106-preview",
        "score":5.0,
        "rank":2,
        "evaluation":"The response offers an excellent understanding of the kynurenine pathway and IDO\u2019s role within it. The connection between IDO and immune tolerance during pregnancy is clearly explained, making it a high-quality biomedical response."
      },
      "rejected":{
        "model":"gpt-3.5-turbo-1106",
        "score":4.0,
        "rank":6,
        "evaluation":"The response outlines the relevance of each keyword in the question, linking it back to the answer concisely. While it explains the role of IDO effectively, the explanation could benefit from deeper mechanistic details or examples to elevate its scientific rigor."
      }
    }
  }
```

## Citation

```latex
@misc{zhang2024ultramedical,
      title={UltraMedical: Building Specialized Generalists in Biomedicine}, 
      author={Kaiyan Zhang and Sihang Zeng and Ermo Hua and Ning Ding and Zhang-Ren Chen and Zhiyuan Ma and Haoxin Li and Ganqu Cui and Biqing Qi and Xuekai Zhu and Xingtai Lv and Hu Jinfang and Zhiyuan Liu and Bowen Zhou},
      year={2024},
      eprint={2406.03949},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```