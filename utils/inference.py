"""
inference.py
============
Model loading and inference for the AG News BERT classifier.

Supports:
  • Single text prediction with confidence scores
  • Batch prediction
  • Top-k predictions
  • Lazy model loading (model is only loaded on first call)
"""

import os
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import BertForSequenceClassification, BertTokenizer

logger = logging.getLogger(__name__)

# ── Label constants ────────────────────────────────────────────────────────────
LABEL_MAP = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

CATEGORY_EMOJIS = {
    "World":    "🌍",
    "Sports":   "⚽",
    "Business": "💼",
    "Sci/Tech": "🔬",
}

CATEGORY_COLORS = {
    "World":    "#4f46e5",
    "Sports":   "#10b981",
    "Business": "#f59e0b",
    "Sci/Tech": "#ec4899",
}

DEFAULT_MODEL_DIR = os.path.join("model", "saved_model", "best")


# ── Predictor class ────────────────────────────────────────────────────────────

class NewsClassifier:
    """
    Wrapper around a fine-tuned BERT model for AG News classification.

    Usage
    -----
        clf = NewsClassifier()
        result = clf.predict("Apple unveils new AI chip")
        print(result)
    """

    def __init__(
        self,
        model_dir:  str = DEFAULT_MODEL_DIR,
        max_length: int = 128,
        device:     Optional[torch.device] = None,
    ):
        self.model_dir  = model_dir
        self.max_length = max_length
        self.device     = device or self._get_device()
        self._model     = None
        self._tokenizer = None

    # ── Device ────────────────────────────────────────────────────────────────

    @staticmethod
    def _get_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    # ── Lazy loading ──────────────────────────────────────────────────────────

    def _load_model(self):
        """Load tokenizer and model from disk (called once, on first predict)."""
        if self._model is not None:
            return   # already loaded

        if not Path(self.model_dir).exists():
            raise FileNotFoundError(
                f"Model directory not found: {self.model_dir!r}. "
                "Run train.py first to fine-tune and save the model."
            )

        logger.info("Loading model from %s …", self.model_dir)
        t0 = time.time()

        self._tokenizer = BertTokenizer.from_pretrained(self.model_dir)
        self._model = BertForSequenceClassification.from_pretrained(
            self.model_dir,
            num_labels=len(LABEL_MAP),
        )
        self._model.to(self.device)
        self._model.eval()

        logger.info("Model loaded in %.2f s on %s", time.time() - t0, self.device)

    def is_model_loaded(self) -> bool:
        return self._model is not None

    # ── Tokenise ──────────────────────────────────────────────────────────────

    def _tokenize(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Tokenise a list of texts and move tensors to device."""
        enc = self._tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    # ── Predict ───────────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, text: str, top_k: int = 4) -> Dict:
        """
        Classify a single news text.

        Parameters
        ----------
        text  : raw news headline or article snippet
        top_k : number of top predictions to include in result

        Returns
        -------
        dict with keys:
          text, category, confidence, probabilities (all 4 classes),
          top_k_predictions, inference_time_ms
        """
        self._load_model()
        t0 = time.time()

        encoding = self._tokenize([text])
        outputs  = self._model(**encoding)

        # Convert raw logits to probabilities
        probs = F.softmax(outputs.logits, dim=-1).squeeze(0)  # (4,)

        pred_id   = probs.argmax().item()
        pred_label = LABEL_MAP[pred_id]
        confidence = probs[pred_id].item()

        # All class probabilities
        all_probs = {
            LABEL_MAP[i]: round(probs[i].item() * 100, 2)
            for i in range(len(LABEL_MAP))
        }

        # Top-k sorted
        top_k_preds = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:top_k]

        inference_ms = round((time.time() - t0) * 1000, 1)

        return {
            "text":               text,
            "category":           pred_label,
            "emoji":              CATEGORY_EMOJIS[pred_label],
            "color":              CATEGORY_COLORS[pred_label],
            "confidence":         round(confidence * 100, 2),
            "probabilities":      all_probs,
            "top_k_predictions":  [
                {"category": cat, "probability": prob}
                for cat, prob in top_k_preds
            ],
            "inference_time_ms":  inference_ms,
        }

    @torch.no_grad()
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Classify multiple texts efficiently in a single forward pass.

        Returns a list of result dicts (same schema as predict()).
        """
        self._load_model()

        if not texts:
            return []

        t0       = time.time()
        encoding = self._tokenize(texts)
        outputs  = self._model(**encoding)
        probs    = F.softmax(outputs.logits, dim=-1)  # (batch, 4)

        results = []
        for i, text in enumerate(texts):
            p         = probs[i]
            pred_id   = p.argmax().item()
            pred_label = LABEL_MAP[pred_id]
            all_probs  = {
                LABEL_MAP[j]: round(p[j].item() * 100, 2)
                for j in range(len(LABEL_MAP))
            }
            top_k = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)

            results.append({
                "text":               text,
                "category":           pred_label,
                "emoji":              CATEGORY_EMOJIS[pred_label],
                "color":              CATEGORY_COLORS[pred_label],
                "confidence":         round(p[pred_id].item() * 100, 2),
                "probabilities":      all_probs,
                "top_k_predictions":  [
                    {"category": c, "probability": pr} for c, pr in top_k
                ],
            })

        total_ms = round((time.time() - t0) * 1000, 1)
        logger.info("Batch of %d classified in %.1f ms", len(texts), total_ms)
        return results


# ── Module-level convenience functions ───────────────────────────────────────

# Singleton classifier instance (loaded lazily)
_classifier: Optional[NewsClassifier] = None


def get_classifier(model_dir: str = DEFAULT_MODEL_DIR) -> NewsClassifier:
    """Return (or create) the module-level singleton classifier."""
    global _classifier
    if _classifier is None or _classifier.model_dir != model_dir:
        _classifier = NewsClassifier(model_dir=model_dir)
    return _classifier


def predict_text(text: str, model_dir: str = DEFAULT_MODEL_DIR) -> Dict:
    """Convenience wrapper for single-text prediction."""
    return get_classifier(model_dir).predict(text)


def predict_texts(texts: List[str], model_dir: str = DEFAULT_MODEL_DIR) -> List[Dict]:
    """Convenience wrapper for batch prediction."""
    return get_classifier(model_dir).predict_batch(texts)
