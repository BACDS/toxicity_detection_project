# Toxicity Detection – NLP & Generative AI Final Project

This repository contains a complete machine learning system for **multi-label toxicity detection in text**, developed as part of the *Natural Language Processing – Final Project*.

The project is based on the **Google Jigsaw Toxic Comment Classification dataset** and aims to design an almost production-ready ML system, going beyond simple model training by addressing **evaluation, latency, explainability, robustness, and reproducibility**.

---

## Project overview

Online toxicity detection is a challenging NLP task due to:
- strong class imbalance,
- context-dependent interpretations (irony, sarcasm, quotations),
- deliberate obfuscation strategies used to bypass moderation systems.

In this project, toxicity is modeled as a **multi-label classification problem**, where a single comment can simultaneously belong to several categories:
- `toxic`
- `severe_toxic`
- `obscene`
- `threat`
- `insult`
- `identity_hate`

Two main modeling approaches are explored and compared:
1. A **Large Language Model (LLM) baseline** used in zero-shot inference.
2. A **fine-tuned RoBERTa-base model** trained specifically on the dataset.

---

## Repository structure

```text
toxicity_detection_project/
├── data/
│   └── processed/              # Preprocessed training and test datasets
├── LLM_inference/              # LLM baseline inference (Mistral 7B)
├── Fine_tuning_RoBERTa-base/    # RoBERTa fine-tuning, inference & analysis
├── README.md                   # Project overview (this file)
```


Each major component of the system is isolated in its own directory to ensure clarity and reproducibility.

---

## Methodology

The project follows the workflow below:

1. **Data preprocessing**
   - Text cleaning and normalization
   - Handling of obfuscation patterns (leet speak, emojis, symbol substitutions)
   - Tokenization using Hugging Face tokenizers

2. **LLM baseline**
   - Zero-shot multi-label classification using a quantized Mistral 7B Instruct model
   - Strict JSON-based prompting to ensure parsable outputs
   - Evaluation on a deterministic subset of the test set

3. **Fine-tuning RoBERTa-base**
   - Multi-label sequence classification
   - Weighted loss to address class imbalance
   - Hyperparameter optimization using Optuna

4. **Evaluation & comparison**
   - Performance metrics (macro-F1, micro-F1, weighted F1)
   - Detailed latency measurements
   - Comparison between LLM baseline and fine-tuned model

5. **Model explainability**
   - Token-level attribution using Integrated Gradients (Captum)

6. **Robustness analysis**
   - Jailbreaking and obfuscation experiments to assess model resilience

---

## Reproducibility

All experiments were conducted with:
- Fixed random seed (`seed = 42`)
- Deterministic sampling for dataset subsets
- Consistent preprocessing and tokenization configurations

Hardware and execution environment details are documented in the project report.

---

## How to use this repository

This repository is organized around **Jupyter notebooks**, each dedicated to a specific stage of the pipeline.

- To explore the **LLM baseline**, see:  
  `LLM_inference/`

- To reproduce **RoBERTa fine-tuning and inference**, see:  
  `Fine_tuning_RoBERTa-base/`

- Preprocessed datasets are available in:  
  `data/processed/`

Each folder contains a dedicated README explaining how to run the corresponding notebooks.

---

## Results (high-level)

- The LLM baseline achieves high accuracy but poor recall on rare toxic classes and suffers from high latency.
- The fine-tuned RoBERTa model significantly improves F1-scores across all toxicity labels while being orders of magnitude faster at inference time.
- Explainability analyses confirm that the model relies on linguistically meaningful toxicity cues.
- Jailbreaking experiments highlight remaining vulnerabilities and motivate future robustness improvements.

Detailed results, figures, and analyses are provided in the final project report.

---

## Limitations and future work

While the system performs well, several limitations remain:
- sensitivity to rare and emerging obfuscation patterns,
- absence of explicit fairness evaluation across demographic groups,
- lack of calibration for decision thresholds depending on moderation policies.

Potential extensions include bias analysis, model compression, deployment-oriented optimizations, and adversarial training strategies.

---

## Authors

- **Nourhene NOUARI**
- **Balthasar SAUBOT**
- **Oumyma NOUARI**

ESIEA – Natural Language Processing & Generative AI
