# DistilBERT Fine-Tuning for IMDb Sentiment Classification

A hands-on NLP project exploring how to fine-tune a pretrained Transformer model for binary sentiment classification using Hugging Face Transformers and the IMDb movie reviews dataset.

## Overview

In this project, I fine-tuned **DistilBERT**, a lightweight Transformer model, to classify movie reviews as either positive or negative.

The goal was to understand the practical process of adapting a pretrained language model to a specific NLP task, rather than simply using an already fine-tuned model.

The experiment was implemented in **Google Colab** using a GPU.

## What I Learned

- What pretrained Transformer models are and how they work at a high level.
- The difference between a pretrained language model and a fine-tuned classification model.
- How tokenization converts text into model-readable input.
- How to prepare a dataset for sequence classification.
- How to fine-tune DistilBERT using Hugging Face's `Trainer` API.
- How to evaluate a model using accuracy.
- How to make predictions on custom text.
- How to save and reload a fine-tuned model.

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- Google Colab
- DistilBERT

## Dataset

**IMDb Movie Reviews Dataset**

The dataset contains movie reviews labeled as:

- `0` — Negative
- `1` — Positive

Dataset: [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)

For this experiment, I used:
- 5,000 training examples
- 1,000 evaluation examples

## Model

**Model:** `distilbert/distilbert-base-uncased`

DistilBERT is a smaller, faster version of BERT. It uses a Transformer encoder architecture and is designed to retain much of BERT's language understanding capabilities with fewer parameters.

For this task, a sequence-classification model was used with two output labels: positive and negative.

## Implementation Workflow

### 1. Environment Setup

Installed the required Python libraries and configured Google Colab to use a GPU.

### 2. Model and Tokenizer Loading

Loaded the pretrained DistilBERT tokenizer and sequence-classification model.

### 3. Text Tokenization

Converted movie reviews into token IDs using the tokenizer.

Applied truncation and padding with a maximum sequence length of 256 tokens.

### 4. Dataset Preparation

Selected a subset of the IMDb dataset and prepared it for model training and evaluation.

### 5. Fine-Tuning

Fine-tuned the model using Hugging Face's `Trainer` API.

Training configuration:
- Epochs: 3
- Training batch size: 8
- Learning rate: 2e-5
- Weight decay: 0.01
- Maximum sequence length: 256

### 6. Evaluation

Evaluated the fine-tuned model using classification accuracy.

### 7. Custom Predictions

Tested the model on new movie-review sentences to check whether it could identify positive and negative sentiment.

### 8. Model Saving

Saved the fine-tuned model and tokenizer using Hugging Face's `save_pretrained()` method.

## Results

| Experiment | Accuracy |
|---|---:|
| Original DistilBERT with newly initialized classification head | 51.3% |
| IMDb fine-tuned DistilBERT | **89.6%** |
| Existing SST-2 fine-tuned DistilBERT | 86.7% |

These results are from my experiments on the selected IMDb evaluation subset.

**Note:** The original DistilBERT classification head was newly initialized, so its result is a baseline for the untrained classification head, not a measure of the pretrained model's general language understanding.

The SST-2 model was already fine-tuned for sentiment classification on another dataset. Its result is a transfer comparison, not a perfectly controlled comparison.

## Key Takeaways

This experiment helped me understand that:

- Pretraining and fine-tuning serve different purposes.
- A pretrained model can be adapted to a specific task using labeled data.
- Tokenization is an essential step in preparing text for Transformer models.
- Fine-tuning updates model parameters to improve performance on the target task.
- Evaluation is necessary to understand how well a model performs on unseen examples.

## How to Run

1. Open the notebook in `notebooks/`.
2. Upload it to Google Colab.
3. Select a GPU runtime.
4. Run the notebook cells in order.

## Acknowledgements

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [IMDb Dataset](https://huggingface.co/datasets/stanfordnlp/imdb)
- [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased)

---

**Project Type:** Hands-on NLP / Transformer Fine-Tuning  
**Environment:** Google Colab  
**Task:** Binary Sentiment Classification
