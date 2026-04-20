#!/usr/bin/env python3
"""
Experiment 8: MDRE with Temperature Bridges

6-way softmax classifier:
  Class 0: Qwen(T=1)
  Class 1: Qwen(T=3)
  Class 2: Qwen(T=6)
  Class 3: Gemma(T=6)
  Class 4: Gemma(T=3)
  Class 5: Gemma(T=1)

At the MDRE optimum: h_i(x) - h_j(x) = log p_i(x) / p_j(x)
The Qwen(T=1) vs Gemma(T=1) ratio is h_0(x) - h_5(x).
"""

import json, os, sys, random
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, confusion_matrix

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
DATA_DIR = Path.home() / "density-ratio-exp-8" / "data"
CHECKPOINT_DIR = Path.home() / "density-ratio-exp-8" / "checkpoints" / "mdre"
RESULTS_DIR = Path.home() / "density-ratio-exp-8" / "results"

for d in [CHECKPOINT_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LENGTH = 2048
VAL_SPLIT = 0.2

BATCH_SIZE = 8
LEARNING_RATE = 2e-4
EPOCHS = 15
PATIENCE = 5
LABEL_SMOOTHING = 0.05

LORA_RANK = 16
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]

CLASS_MAP = {
    ("qwen3", 1.0): 0,
    ("qwen3", 3.0): 1,
    ("qwen3", 6.0): 2,
    ("gemma4", 6.0): 3,
    ("gemma4", 3.0): 4,
    ("gemma4", 1.0): 5,
}
NUM_CLASSES = len(CLASS_MAP)
CLASS_NAMES = ["Qwen_T1", "Qwen_T3", "Qwen_T6", "Gemma_T6", "Gemma_T3", "Gemma_T1"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MDREDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=MAX_LENGTH):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["trace"], truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt")
        class_idx = CLASS_MAP[(ex["model"], ex["temperature"])]
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(class_idx, dtype=torch.long),
        }


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    print("\n[1/4] Loading data...")
    data_file = DATA_DIR / "all_traces_with_logprobs.jsonl"
    with open(data_file) as f:
        all_data = [json.loads(l) for l in f]

    valid_data = []
    for d in all_data:
        if d["trace"].startswith("[ERROR"):
            continue
        key = (d["model"], d.get("temperature", 1.0))
        if key not in CLASS_MAP:
            continue
        valid_data.append(d)

    print(f"  Total valid traces: {len(valid_data)}")
    class_counts = Counter(CLASS_MAP[(d["model"], d["temperature"])] for d in valid_data)
    for c in range(NUM_CLASSES):
        print(f"    {CLASS_NAMES[c]}: {class_counts.get(c, 0)}")

    min_count = min(class_counts.values())
    print(f"\n  Balancing to {min_count} per class...")
    by_class = defaultdict(list)
    for d in valid_data:
        by_class[CLASS_MAP[(d["model"], d["temperature"])]].append(d)
    balanced_data = []
    for c in range(NUM_CLASSES):
        random.shuffle(by_class[c])
        balanced_data.extend(by_class[c][:min_count])
    random.shuffle(balanced_data)
    print(f"  Balanced dataset: {len(balanced_data)} traces ({min_count} per class)")

    all_problems = sorted(set(d["problem_id"] for d in balanced_data))
    random.shuffle(all_problems)
    n_val = max(1, int(len(all_problems) * VAL_SPLIT))
    val_problems = set(all_problems[:n_val])

    train_data = [d for d in balanced_data if d["problem_id"] not in val_problems]
    val_data = [d for d in balanced_data if d["problem_id"] in val_problems]
    print(f"  Train: {len(train_data)} | Val: {len(val_data)}")

    print("\n[2/4] Building MDRE model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_CLASSES, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=LORA_RANK, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES, lora_dropout=0.05, bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model = model.to(device)

    print(f"\n[3/4] Training MDRE ({NUM_CLASSES}-way)...")
    print(f"  Classes: {CLASS_NAMES}")
    print(f"  Label smoothing: {LABEL_SMOOTHING}")

    train_dataset = MDREDataset(train_data, tokenizer)
    val_dataset = MDREDataset(val_data, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    train_counts = Counter(CLASS_MAP[(d["model"], d["temperature"])] for d in train_data)
    print("  Train class distribution:")
    for c in range(NUM_CLASSES):
        print(f"    {CLASS_NAMES[c]}: {train_counts.get(c, 0)}")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps)

    best_val_loss = float("inf")
    patience_counter = 0
    training_log = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss, n_batches = 0, 0
        all_preds, all_labels = [], []
        epoch_logits = {c: [] for c in range(NUM_CLASSES)}

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.float()

            loss = criterion(logits, labels)
            preds = logits.argmax(dim=-1)

            total_loss += loss.item()
            n_batches += 1
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            for i, lab in enumerate(labels.cpu().tolist()):
                epoch_logits[lab].append(logits[i].detach().cpu().tolist())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if (step + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{EPOCHS}, Step {step+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}, Acc: {(preds == labels).float().mean().item():.3f}")

        train_loss = total_loss / n_batches
        train_acc = accuracy_score(all_labels, all_preds)

        all_h_diffs = []
        for c in range(NUM_CLASSES):
            if epoch_logits[c]:
                logit_arr = np.array(epoch_logits[c])
                h_diff = logit_arr[:, 0] - logit_arr[:, 5]
                all_h_diffs.extend(h_diff.tolist())
        h_diff_std = np.std(all_h_diffs) if all_h_diffs else 0.0
        h_diff_mean = np.mean(all_h_diffs) if all_h_diffs else 0.0

        model.eval()
        val_loss_t, val_n = 0, 0
        val_preds, val_labels_list = [], []
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device))
                logits = outputs.logits.float()
                labels_b = batch["labels"].to(device)
                loss_v = criterion(logits, labels_b)
                val_loss_t += loss_v.item()
                val_n += 1
                val_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                val_labels_list.extend(labels_b.cpu().tolist())

        val_loss = val_loss_t / max(val_n, 1)
        val_acc = accuracy_score(val_labels_list, val_preds)

        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "h_diff_std": round(float(h_diff_std), 2),
            "h_diff_mean": round(float(h_diff_mean), 2),
        }
        training_log.append(epoch_log)

        print(f"\n  Epoch {epoch+1}: loss={train_loss:.4f} acc={train_acc:.3f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
              f"\n    h_0-h_5 (ratio proxy): mean={h_diff_mean:.1f} std={h_diff_std:.1f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  >>> Saving checkpoint (val_loss={val_loss:.4f})")
            model.save_pretrained(CHECKPOINT_DIR)
            tokenizer.save_pretrained(CHECKPOINT_DIR)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    print("\n[4/4] Saving training results...")
    results = {
        "hyperparameters": {
            "model": MODEL_NAME, "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES, "max_length": MAX_LENGTH,
            "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
            "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
            "epochs": EPOCHS, "label_smoothing": LABEL_SMOOTHING,
            "seed": SEED,
        },
        "training_log": training_log,
        "timestamp": datetime.now().isoformat(),
    }
    with open(RESULTS_DIR / "training_curves.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nDone! Run evaluate_exp8.py next.")


if __name__ == "__main__":
    main()
