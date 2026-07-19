"""Evaluate the fine-tuned cross-encoder on the TEST split and report F1 per
label plus the macro average.
"""
import os

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_utils import LABELS, preprocess_example

MODEL_DIR = os.environ.get("BEST_DIR", os.path.join(os.environ.get("OUTPUT_DIR", "outputs"), "best"))
DATASET = os.environ.get("DATASET", "facehuggerapoorv/resume-jd-match")
MAX_LEN = int(os.environ.get("MAX_LEN", "1024"))
EVAL_BS = int(os.environ.get("EVAL_BS", "16"))


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def main():
    device = pick_device()
    print(f"[eval] device={device} model_dir={MODEL_DIR} max_len={MAX_LEN}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()

    test = load_dataset(DATASET, split="test").map(
        preprocess_example,
        remove_columns=load_dataset(DATASET, split="test").column_names,
        desc="parsing resume/jd",
    )

    y_true = np.array(test["labels"])
    y_pred = []
    for start in range(0, len(test), EVAL_BS):
        batch = test[start:start + EVAL_BS]
        enc = tokenizer(
            batch["resume"], batch["jd"],
            truncation="longest_first", max_length=MAX_LEN,
            padding=True, return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits
        y_pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
        print(f"\r[eval] {min(start + EVAL_BS, len(test))}/{len(test)}", end="", flush=True)
    print()
    y_pred = np.array(y_pred)

    per = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    print("\n============ TEST RESULTS ============")
    print(f"{'label':<16}{'F1':>8}")
    for name, val in zip(LABELS, per):
        print(f"{name:<16}{val:>8.4f}")
    print("-" * 24)
    print(f"{'Macro F1':<16}{macro:>8.4f}")
    print(f"{'Weighted F1':<16}{weighted:>8.4f}")
    print(f"{'Accuracy':<16}{acc:>8.4f}")
    print("\n--- full classification report ---")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4, zero_division=0))
    print("--- confusion matrix (rows=true, cols=pred) ---")
    print("labels:", LABELS)
    print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))


if __name__ == "__main__":
    main()
