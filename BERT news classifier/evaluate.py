"""
evaluate.py
-----------
Loads the fine-tuned model from ./outputs/ and evaluates it on the
AG News test split.

Metrics reported:
  • Overall Accuracy
  • Weighted F1-Score
  • Per-class Precision, Recall, F1 (classification report)

Usage:
    python evaluate.py
"""

import os
import numpy as np
import torch
from datasets import load_dataset
from transformers import BertTokenizerFast, BertForSequenceClassification, DataCollatorWithPadding
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ── Configuration ────────────────────────────────────────────────────────────
MODEL_DIR  = "./outputs"
MAX_LENGTH = 128
BATCH_SIZE = 32
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

# ── Sanity check ─────────────────────────────────────────────────────────────
if not os.path.isdir(MODEL_DIR):
    raise FileNotFoundError(
        f"Model directory '{MODEL_DIR}' not found.\n"
        "Please run `python train.py` first."
    )

# ── Load model & tokeniser ───────────────────────────────────────────────────
print("=" * 60)
print("Loading fine-tuned model from", MODEL_DIR)
print("=" * 60)

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)
model     = BertForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

print(f"Running on: {device}\n")

# ── Load & tokenise test set ─────────────────────────────────────────────────
print("Loading AG News test split ...")
raw_test = load_dataset("fancyzhx/ag_news", split="test")

# Downsample on CPU to prevent long evaluation times
if device.type == "cpu":
    print("[WARNING] CUDA is not available. To evaluate in a reasonable amount of time on CPU,")
    print("   we will use a subset of 200 test examples.")
    raw_test = raw_test.shuffle(seed=42).select(range(200))

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )

tokenized_test = raw_test.map(tokenize, batched=True, remove_columns=["text"])
tokenized_test.set_format("torch")

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
loader = DataLoader(tokenized_test, batch_size=BATCH_SIZE, collate_fn=data_collator)

# ── Inference ────────────────────────────────────────────────────────────────
print("Running inference on test set ...")
all_preds  = []
all_labels = []

with torch.no_grad():
    for step, batch in enumerate(loader):
        labels = batch.pop("labels").numpy()
        batch  = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**batch)
        preds   = torch.argmax(outputs.logits, dim=-1).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labels)

        if (step + 1) % 20 == 0:
            print(f"  Processed {(step + 1) * BATCH_SIZE:,} / {len(raw_test):,} samples ...")

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

# ── Metrics ──────────────────────────────────────────────────────────────────
accuracy = accuracy_score(all_labels, all_preds)
f1_weighted = f1_score(all_labels, all_preds, average="weighted")
f1_macro    = f1_score(all_labels, all_preds, average="macro")

print("\n" + "=" * 60)
print("               EVALUATION RESULTS")
print("=" * 60)
print(f"  Overall Accuracy   : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"  Weighted F1-Score  : {f1_weighted:.4f}")
print(f"  Macro    F1-Score  : {f1_macro:.4f}")
print("=" * 60)

print("\n-- Per-class Classification Report --\n")
print(
    classification_report(
        all_labels,
        all_preds,
        target_names=LABEL_NAMES,
        digits=4,
    )
)

print("-- Confusion Matrix --\n")
cm = confusion_matrix(all_labels, all_preds)
header = f"{'':12s}" + "".join(f"{name:>12s}" for name in LABEL_NAMES)
print(header)
print("-" * len(header))
for i, row in enumerate(cm):
    row_str = f"{LABEL_NAMES[i]:12s}" + "".join(f"{v:12d}" for v in row)
    print(row_str)

print("\n[OK]  Evaluation complete!")
