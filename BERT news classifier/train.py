"""
train.py
--------
Fine-tunes bert-base-uncased on the AG News dataset (4 categories).

Usage:
    python train.py

Output:
    Saves the fine-tuned model + tokenizer to ./outputs/
"""

import os
import numpy as np
from datasets import load_dataset
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, f1_score

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_NAME    = "bert-base-uncased"
OUTPUT_DIR    = "./outputs"
MAX_LENGTH    = 128
NUM_LABELS    = 4
BATCH_SIZE    = 16
NUM_EPOCHS    = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY  = 0.01
SEED          = 42

# AG News label mapping (dataset uses 0-indexed internally after loading)
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

import torch

# ── Load Dataset ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Loading AG News dataset ...")
print("=" * 60)

raw_dataset = load_dataset("fancyzhx/ag_news")

# Downsample if running on CPU to prevent long execution times
if not torch.cuda.is_available():
    print("[WARNING] CUDA is not available. To train in a reasonable amount of time on CPU,")
    print("   we will use a subset of 500 training and 100 testing examples.")
    print("   (To train on the full dataset, comment out the downsampling in train.py)\n")
    raw_dataset["train"] = raw_dataset["train"].shuffle(seed=SEED).select(range(500))
    raw_dataset["test"] = raw_dataset["test"].shuffle(seed=SEED).select(range(100))

# The dataset has columns: "text" and "label"
print(f"Train size : {len(raw_dataset['train']):,}")
print(f"Test size  : {len(raw_dataset['test']):,}")
print(f"Label names: {LABEL_NAMES}\n")

# ── Tokeniser ────────────────────────────────────────────────────────────────
print("Loading tokeniser ...")
tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)


def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,          # dynamic padding via DataCollator
    )


print("Tokenising dataset ...")
tokenized = raw_dataset.map(tokenize, batched=True, remove_columns=["text"])
tokenized.set_format("torch")

# ── Model ────────────────────────────────────────────────────────────────────
print(f"\nLoading {MODEL_NAME} ...")
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label={i: name for i, name in enumerate(LABEL_NAMES)},
    label2id={name: i for i, name in enumerate(LABEL_NAMES)},
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ── Metrics ──────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1  = f1_score(labels, predictions, average="weighted")
    return {"accuracy": acc, "f1": f1}

# ── Training Arguments ───────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE * 2,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=200,
    seed=SEED,
    report_to="none",           # disable wandb / other trackers
    fp16=False,                 # set True if your GPU supports it
)

# ── Trainer ──────────────────────────────────────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# ── Train ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Starting fine-tuning ...")
print("=" * 60)
trainer.train()

# ── Save best model ──────────────────────────────────────────────────────────
print("\nSaving best model and tokeniser to", OUTPUT_DIR)
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n[OK]  Training complete!")
print(f"   Model saved to: {OUTPUT_DIR}/")
print("   Run `python evaluate.py` to see full evaluation metrics.")
print("   Run `python app.py`      to launch the Gradio demo.")
