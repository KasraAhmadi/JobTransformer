"""Fine-tune Alibaba-NLP/gte-reranker-modernbert-base as a cross-encoder
3-class classifier (No Fit / Potential Fit / Good Fit).

Cross-encoder framing: the resume and JD are fed as a *text pair*, so the
tokenizer inserts the model's separator token between them:

    [CLS] <resume tokens> [SEP] <jd tokens> [SEP]

A single 3-way softmax head sits on top of the pooled representation.
"""
import os

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from data_utils import ID2LABEL, LABEL2ID, LABEL_KEYS, preprocess_example

# ----------------------------- config (env-overridable) -----------------------
MODEL_NAME = os.environ.get("MODEL_NAME", "Alibaba-NLP/gte-reranker-modernbert-base")
DATASET = os.environ.get("DATASET", "facehuggerapoorv/resume-jd-match")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs")
BEST_DIR = os.path.join(OUTPUT_DIR, "best")
MAX_LEN = int(os.environ.get("MAX_LEN", "1024"))          # raise to 8192 on a big GPU
EPOCHS = float(os.environ.get("EPOCHS", "3"))
LR = float(os.environ.get("LR", "2e-5"))
TRAIN_BS = int(os.environ.get("TRAIN_BS", "8"))
EVAL_BS = int(os.environ.get("EVAL_BS", "16"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
VAL_FRAC = float(os.environ.get("VAL_FRAC", "0.1"))
SEED = int(os.environ.get("SEED", "42"))
USE_CLASS_WEIGHTS = os.environ.get("USE_CLASS_WEIGHTS", "1") == "1"
ATTN_IMPL = os.environ.get("ATTN_IMPL", "sdpa")           # "eager" if sdpa misbehaves on MPS
EARLY_STOPPING_PATIENCE = int(os.environ.get("EARLY_STOPPING_PATIENCE", "2"))  # 0 disables


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    per = f1_score(labels, preds, labels=[0, 1, 2], average=None, zero_division=0)
    out = {"f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
           "accuracy": accuracy_score(labels, preds)}
    for key, val in zip(LABEL_KEYS, per):
        out[f"f1_{key}"] = float(val)
    return out


class WeightedTrainer(Trainer):
    """Trainer with optional class-weighted cross-entropy (helps the minority
    classes, since `No Fit` dominates the data)."""

    def __init__(self, class_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = None
        if self.class_weights is not None:
            weight = self.class_weights.to(outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def main():
    device = pick_device()
    print(f"[train] device={device} model={MODEL_NAME} max_len={MAX_LEN}")

    # ------------------------------ data ------------------------------------
    raw = load_dataset(DATASET)
    ds = raw.map(
        preprocess_example,
        remove_columns=raw["train"].column_names,
        desc="parsing resume/jd",
    )
    ds = ds.class_encode_column("labels")  # -> ClassLabel, enables stratified split

    split = ds["train"].train_test_split(
        test_size=VAL_FRAC, seed=SEED, stratify_by_column="labels"
    )
    train_ds, val_ds = split["train"], split["test"]
    print(f"[train] train={len(train_ds)} val={len(val_ds)} test={len(ds['test'])}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        # text pair -> [CLS] resume [SEP] jd [SEP]; longest_first trims the
        # longer of the two so both keep a fair share of the budget.
        return tokenizer(
            batch["resume"], batch["jd"],
            truncation="longest_first", max_length=MAX_LEN,
        )

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["resume", "jd"])
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=["resume", "jd"])

    # ------------------------------ model -----------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="single_label_classification",
        ignore_mismatched_sizes=True,   # reranker ships a 1-logit head; reinit to 3
        attn_implementation=ATTN_IMPL,
    )

    class_weights = None
    if USE_CLASS_WEIGHTS:
        counts = np.bincount(np.array(train_ds["labels"]), minlength=3).astype(np.float64)
        w = counts.sum() / (3.0 * np.maximum(counts, 1.0))  # inverse-frequency
        class_weights = torch.tensor(w, dtype=torch.float32)
        print(f"[train] class counts={counts.tolist()} weights={w.round(3).tolist()}")

    # bf16 needs Ampere+ (compute capability >= 8.0) for hardware acceleration;
    # on older GPUs (e.g. Pascal) torch.cuda.is_bf16_supported() still returns
    # True but it's emulated and slower than fp16, so gate on the arch instead.
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    use_fp16 = device == "cuda" and not use_bf16
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        per_device_train_batch_size=TRAIN_BS,
        per_device_eval_batch_size=EVAL_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        bf16=use_bf16,
        fp16=use_fp16,
        dataloader_pin_memory=False,   # avoids MPS warning / overhead
        report_to="none",
        seed=SEED,
    )

    # Stop once eval f1_macro stops improving for N consecutive evals; the best
    # checkpoint is restored at the end via load_best_model_at_end. Lets EPOCHS
    # be set high without wasting compute past convergence.
    callbacks = []
    if EARLY_STOPPING_PATIENCE > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE))

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        callbacks=callbacks,
    )

    trainer.train()

    print("[train] validation metrics of best model:")
    for k, v in trainer.evaluate().items():
        print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

    os.makedirs(BEST_DIR, exist_ok=True)
    trainer.save_model(BEST_DIR)
    tokenizer.save_pretrained(BEST_DIR)
    print(f"[train] saved best model -> {BEST_DIR}")


if __name__ == "__main__":
    main()
