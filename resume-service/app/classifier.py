"""Loader + inference for the fine-tuned resume<->JD fit classifier.

Expects a HuggingFace-format checkpoint (config.json, model.safetensors,
tokenizer files) at CLASSIFIER_MODEL_DIR -- i.e. drop the JobTransformer
outputs/best/ directory in place and point the env var at it. Endpoint 1
returns a 503 with a clear message until a real checkpoint is present.
"""
import os
from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.environ.get("CLASSIFIER_MODEL_DIR", "/home/kasra_research/resume-service/models/classifier")
MAX_LEN = int(os.environ.get("CLASSIFIER_MAX_LEN", "1024"))

# Fine-tuned label text -> the 3-way output contract the API promises.
# Matched by label text (not raw index) so this stays correct regardless of
# how the handed-off checkpoint ordered its id2label map.
_LABEL_MAP = {
    "no fit": "not_fit",
    "potential fit": "maybe",
    "good fit": "fit",
}


@dataclass
class ClassifierResult:
    label: str
    scores: dict


class Classifier:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.id2out = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self):
        if not os.path.isdir(MODEL_DIR) or not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
            raise FileNotFoundError(
                f"No classifier checkpoint at {MODEL_DIR}. Drop the trained model "
                f"(HF format: config.json, model.safetensors, tokenizer files -- "
                f"matches JobTransformer's outputs/best/ layout) there, or set "
                f"CLASSIFIER_MODEL_DIR to its location, then restart the service."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(self.device).eval()

        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.id2out = {}
        for idx, text in id2label.items():
            mapped = _LABEL_MAP.get(text.strip().lower())
            if mapped is None:
                raise ValueError(
                    f"Classifier checkpoint has unexpected label {text!r} at index {idx}; "
                    f"expected one of {list(_LABEL_MAP.keys())}."
                )
            self.id2out[idx] = mapped

    @torch.no_grad()
    def classify(self, resume: str, jd: str) -> ClassifierResult:
        if not self.is_loaded:
            raise RuntimeError("Classifier not loaded")
        enc = self.tokenizer(
            resume, jd, truncation="longest_first", max_length=MAX_LEN,
            padding=True, return_tensors="pt",
        ).to(self.device)
        logits = self.model(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
        pred_idx = int(torch.argmax(logits).item())
        scores = {self.id2out[i]: round(probs[i], 4) for i in range(len(probs))}
        return ClassifierResult(label=self.id2out[pred_idx], scores=scores)


classifier = Classifier()
