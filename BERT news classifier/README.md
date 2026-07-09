---
title: BERT News Classifier
emoji: 📰
colorFrom: indigo
colorTo: violet
sdk: gradio
sdk_version: 4.26.0
app_file: app.py
pinned: false
---

# 📰 BERT News Topic Classifier

Fine-tunes **bert-base-uncased** on the [AG News dataset](https://huggingface.co/datasets/ag_news) to classify news headlines into 4 topic categories, then deploys a live demo with **Gradio**.

## Categories

| Label | Description |
|-------|-------------|
| 🌍 World | International news, politics, conflicts |
| 🏆 Sports | Match results, transfers, tournaments |
| 💼 Business | Markets, companies, economy, finance |
| 🔬 Sci/Tech | Science discoveries, tech products, AI |

## Project Structure

```
BERT news classifier/
├── train.py          # Fine-tunes bert-base-uncased on AG News
├── evaluate.py       # Full evaluation: accuracy + F1 + report
├── app.py            # Gradio web app for live inference
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── outputs/          # Saved model & tokeniser (created after training)
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU (optional):** If you have a CUDA-capable GPU, PyTorch will automatically use it. Training is ~10× faster on GPU.

### 2. Train the model

```bash
python train.py
```

- Downloads the AG News dataset (~100 MB) automatically from Hugging Face Hub.
- Fine-tunes `bert-base-uncased` for **3 epochs** (≈ 30–60 min on CPU, ~10 min on GPU).
- Saves the best checkpoint to `./outputs/`.

### 3. Evaluate

```bash
python evaluate.py
```

Prints:
- **Overall Accuracy** (~93–94% expected)
- **Weighted F1-Score**
- **Per-class Precision / Recall / F1**
- **Confusion Matrix**

### 4. Launch the Gradio demo

You can access the live 24/7 web application hosted on Hugging Face Spaces here:
👉 **[Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/Umerkhalil/BERT_news_Classifier)**

To run it locally:
```bash
python app.py
```

Opens a web interface at **http://127.0.0.1:7860** — type any news headline and get instant category predictions with confidence scores.

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Base model | bert-base-uncased |
| Max token length | 128 |
| Batch size | 16 (train) / 32 (eval) |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Optimizer | AdamW |

## Skills Demonstrated

- ✅ NLP using Transformers (Hugging Face)
- ✅ Transfer learning & fine-tuning
- ✅ Evaluation metrics: Accuracy, F1-Score, Classification Report
- ✅ Lightweight model deployment (Gradio)
