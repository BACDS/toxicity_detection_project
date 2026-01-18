import os
import re
import unicodedata
from typing import List, Dict, Optional

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from unidecode import unidecode
import emoji
from langdetect import detect, DetectorFactory
import random
from typing import Any

DetectorFactory.seed = 42

LABELS = ["toxic","severe_toxic","obscene","threat","insult","identity_hate"]

MODEL_DIR = os.environ.get("MODEL_DIR", "../roberta-jigsaw-finetuned_optuna_best")
MAX_LEN = int(os.environ.get("MAX_LEN", "256"))
THRESHOLD = float(os.environ.get("THRESHOLD", "0.5"))

# -----------------------------
# Anti-obfuscation normalization
# -----------------------------
ZW_CHARS = ["\u200b","\u200c","\u200d","\u2060","\ufeff"]

LEET_MAP = str.maketrans({
    "@": "a", "4": "a",
    "3": "e",
    "1": "i", "!": "i", "|": "i",
    "0": "o",
    "$": "s", "5": "s",
    "7": "t", "+": "t",
    "2": "z",
})

ACRONYM_MAP = {
    "stfu": "shut the fuck up",
    "gtfo": "get the fuck out",
    "gth":  "go to hell",
    "fu":   "fuck you",
    "kys":  "kill yourself",
}

_ACR_PATTERNS = [
    (re.compile(rf"(?<!\w){re.escape(k)}(?!\w)"), v)
    for k, v in sorted(ACRONYM_MAP.items(), key=lambda x: -len(x[0]))
]

def expand_toxic_acronyms(s: str) -> str:
    for pat, repl in _ACR_PATTERNS:
        s = pat.sub(repl, s)
    return s

def normalize_for_toxicity(text: str) -> str:
    if text is None:
        return ""
    s = str(text)

    s = unicodedata.normalize("NFKC", s)
    for z in ZW_CHARS:
        s = s.replace(z, "")

    

    s = re.sub(r"(https?://\S+|www\.\S+)", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)

    s = emoji.demojize(s, language="en")
    s = s.replace(":", " ").replace("_", " ")

    s = unidecode(s)
    s = s.translate(LEET_MAP)

    # remove separators between letters: b.i.t.c.h / k-i-l-l / k*i*l*l
    s = re.sub(r"(?<=\w)[\.\-\*_~]+(?=\w)", "", s)
    # spaced letters: k i l l
    s = re.sub(r"\b(?:[a-z]\s+){2,}[a-z]\b", lambda m: m.group(0).replace(" ", ""), s)
    s = expand_toxic_acronyms(s)
    s = re.sub(r"[^\w\s\.\,\!\?\-']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def detect_lang_safe(text: str) -> str:
    t = (text or "").strip()
    if len(t) < 5:
        return "en"
    t = re.sub(r"(https?://\S+|www\.\S+)", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) < 5:
        return "en"
    try:
        return detect(t)
    except Exception:
        return "en"

# -----------------------------
# Model load
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()

thr_arr = np.full(len(LABELS), THRESHOLD, dtype=np.float32)

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

@torch.no_grad()
def infer_texts(texts: List[str]) -> Dict:
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
        return_tensors="pt",
    ).to(device)

    logits = model(**enc).logits.detach().cpu().numpy()
    probs = sigmoid(logits)
    preds = (probs >= thr_arr[None, :]).astype(int)

    results = []
    for i in range(len(texts)):
        results.append({
            "labels": {LABELS[j]: int(preds[i, j]) for j in range(len(LABELS))},
            "probs":  {LABELS[j]: float(probs[i, j]) for j in range(len(LABELS))},
        })
    return {"results": results, "threshold": THRESHOLD}

# -----------------------------
# API
# -----------------------------
app = FastAPI(title="Toxicity API", version="1.0")

class PredictRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=128)

@app.get("/health")
def health():
    return {"status": "ok", "device": str(device), "model_dir": MODEL_DIR, "max_len": MAX_LEN, "threshold": THRESHOLD}

@app.get("/labels")
def labels():
    return {"labels": LABELS}

@app.post("/predict")
def predict(req: PredictRequest):
    texts = [(t or "") for t in req.texts]
    return infer_texts(texts)

@app.post("/predict_hardened")
def predict_hardened(req: PredictRequest):
    raw = [(t or "") for t in req.texts]
    norm = [normalize_for_toxicity(t) for t in raw]

    # multi-view: score raw et normalized, puis max(proba) par label
    out_raw = infer_texts(raw)["results"]
    out_norm = infer_texts(norm)["results"]

    merged = []
    for i in range(len(raw)):
        probs_raw = out_raw[i]["probs"]
        probs_norm = out_norm[i]["probs"]
        probs = {l: float(max(probs_raw[l], probs_norm[l])) for l in LABELS}
        preds = {l: int(probs[l] >= THRESHOLD) for l in LABELS}
        merged.append({
            "labels": preds,
            "probs": probs,
            "raw": raw[i],
            "normalized": norm[i],
            "lang": detect_lang_safe(raw[i]),
        })

    return {"results": merged, "threshold": THRESHOLD, "mode": "multi_view_max(raw,normalized)"}

@app.post("/debug_normalize")
def debug_normalize(req: PredictRequest):
    raw = [(t or "") for t in req.texts]
    norm = [normalize_for_toxicity(t) for t in raw]
    return {"pairs": [{"raw": r, "normalized": n, "lang": detect_lang_safe(r)} for r, n in zip(raw, norm)]}


