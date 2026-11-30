"""Memuat model terlatih untuk prediksi satu teks (dipakai oleh app.py).

Urutan pencarian model:
1. Hugging Face Hub, jika variabel lingkungan HF_MODEL_ID diisi
   (mis. "username/indobert-hate-speech-id")  -> cocok untuk Hugging Face Spaces
2. Folder IndoBERT lokal hasil fine-tuning (default: models/indobert_hs, atau env MODEL_DIR)
3. Model baseline TF-IDF + LR (models/baseline_tfidf_lr.joblib)
"""
from __future__ import annotations

import os
from pathlib import Path

from src.data_utils import ROOT_DIR, load_slang_dict, normalize_text, basic_clean

BASELINE_PATH = ROOT_DIR / "models" / "baseline_tfidf_lr.joblib"
BERT_DIR = Path(os.environ.get("MODEL_DIR", ROOT_DIR / "models" / "indobert_hs"))
HUB_ID = os.environ.get("HF_MODEL_ID")  # ID model di Hugging Face Hub (opsional)


class BaselinePredictor:
    name = "TF-IDF + Logistic Regression"

    def __init__(self, path: Path = BASELINE_PATH):
        import joblib

        self.model = joblib.load(path)
        self.slang = load_slang_dict()

    def predict_proba(self, text: str) -> float:
        """Probabilitas teks termasuk ujaran kebencian (0..1)."""
        norm = normalize_text(text, self.slang)
        return float(self.model.predict_proba([norm])[0, 1])


class BertPredictor:
    name = "IndoBERT (fine-tuned)"

    def __init__(self, model_dir: Path | str = BERT_DIR):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.eval()

    def predict_proba(self, text: str) -> float:
        enc = self.tokenizer(
            basic_clean(text), truncation=True, max_length=128, return_tensors="pt"
        )
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        return float(self.torch.softmax(logits, dim=-1)[0, 1])


def load_predictor():
    """Pilih model terbaik yang tersedia."""
    if HUB_ID:
        return BertPredictor(HUB_ID)
    if (BERT_DIR / "config.json").exists():
        return BertPredictor(BERT_DIR)
    if BASELINE_PATH.exists():
        return BaselinePredictor(BASELINE_PATH)
    raise FileNotFoundError(
        "Belum ada model. Jalankan `python -m src.train_baseline` untuk baseline, "
        "atau latih IndoBERT lewat notebooks/03_finetune_indobert.ipynb lalu taruh "
        "hasilnya di folder models/indobert_hs/."
    )
