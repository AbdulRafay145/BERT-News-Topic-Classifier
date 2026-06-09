"""
preprocessing.py
================
Handles dataset loading, cleaning, tokenization, and DataLoader creation
for the AG News classification task.

AG News label mapping (1-indexed in raw data):
  1 -> World
  2 -> Sports
  3 -> Business
  4 -> Sci/Tech
"""

import os
import logging
import pandas as pd
import numpy as np
from typing import Tuple, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from datasets import load_dataset
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# ── Label configuration ───────────────────────────────────────────────────────
LABEL_MAP = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
LABEL_TO_ID = {v: k for k, v in LABEL_MAP.items()}
NUM_LABELS = 4

# Category colours used by the frontend
CATEGORY_COLORS = {
    "World":    "#4f46e5",   # indigo
    "Sports":   "#10b981",   # emerald
    "Business": "#f59e0b",   # amber
    "Sci/Tech": "#ec4899",   # pink
}

# ── Dataset class ─────────────────────────────────────────────────────────────

class AGNewsDataset(Dataset):
    """
    PyTorch Dataset wrapper for AG News.

    Each sample is tokenised on-the-fly so that the tokenizer's padding /
    truncation logic is applied uniformly during DataLoader collation.

    Parameters
    ----------
    texts : List[str]   – raw news headlines / article snippets
    labels: List[int]   – integer class ids (0-3)
    tokenizer           – a HuggingFace BertTokenizer instance
    max_length: int     – maximum token sequence length (default 128)
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: BertTokenizer,
        max_length: int = 128,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        # Tokenise: returns input_ids, attention_mask (and token_type_ids)
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",   # pad to max_length
            truncation=True,        # truncate longer sequences
            return_tensors="pt",    # return PyTorch tensors
        )

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),       # (seq_len,)
            "attention_mask": encoding["attention_mask"].squeeze(0),   # (seq_len,)
            "labels":         torch.tensor(label, dtype=torch.long),
        }


# ── Data loading helpers ──────────────────────────────────────────────────────

def load_ag_news_from_huggingface(
    split: str = "train",
    sample_size: Optional[int] = None,
) -> Tuple[List[str], List[int]]:
    """
    Download AG News from the Hugging Face Hub.

    Returns (texts, labels) where labels are 0-indexed (0-3).
    """
    logger.info("Loading AG News dataset from Hugging Face (split=%s)…", split)
    ds = load_dataset("ag_news", split=split)

    if sample_size:
        ds = ds.select(range(min(sample_size, len(ds))))

    # 'text' field combines title + description; 'label' is already 0-indexed
    texts  = ds["text"]
    labels = ds["label"]
    logger.info("Loaded %d samples.", len(texts))
    return list(texts), list(labels)


def load_ag_news_from_csv(
    csv_path: str,
    sample_size: Optional[int] = None,
) -> Tuple[List[str], List[int]]:
    """
    Load AG News from a local CSV file (e.g. the uploaded test.csv).

    Expected columns: 'Class Index', 'Title', 'Description'
    Class Index is 1-indexed; we convert to 0-indexed.
    """
    logger.info("Loading AG News from CSV: %s", csv_path)
    df = pd.read_csv(csv_path)

    # Normalise column names
    df.columns = [c.strip() for c in df.columns]
    required = {"Class Index", "Title", "Description"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns: {required}")

    if sample_size:
        df = df.head(sample_size)

    # Combine title and description into a single text field
    df["text"]  = df["Title"].astype(str) + " " + df["Description"].astype(str)
    df["label"] = df["Class Index"].astype(int) - 1  # 1-indexed → 0-indexed

    texts  = df["text"].tolist()
    labels = df["label"].tolist()
    logger.info("Loaded %d samples from CSV.", len(texts))
    return texts, labels


def clean_text(text: str) -> str:
    """
    Lightweight text normalisation.
    BERT's own tokenizer handles most edge cases, so we only do minimal
    cleaning here: strip leading/trailing whitespace and collapse multiple
    spaces.
    """
    import re
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


# ── DataLoader factory ────────────────────────────────────────────────────────

def create_dataloaders(
    train_texts: List[str],
    train_labels: List[int],
    val_texts:   List[str],
    val_labels:  List[int],
    tokenizer:   BertTokenizer,
    batch_size:  int = 16,
    max_length:  int = 128,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and validation DataLoaders.

    Returns (train_loader, val_loader).
    """
    train_dataset = AGNewsDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset   = AGNewsDataset(val_texts,   val_labels,   tokenizer, max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    logger.info(
        "DataLoaders created — train batches: %d | val batches: %d",
        len(train_loader), len(val_loader),
    )
    return train_loader, val_loader


def prepare_data(
    source: str = "huggingface",
    csv_path: Optional[str] = None,
    sample_size: Optional[int] = None,
    val_size: float = 0.2,
    tokenizer: Optional[BertTokenizer] = None,
    batch_size: int = 16,
    max_length: int = 128,
) -> Tuple[DataLoader, DataLoader, List[str], List[int], List[str], List[int]]:
    """
    End-to-end data preparation.

    Parameters
    ----------
    source      : 'huggingface' or 'csv'
    csv_path    : path to CSV when source='csv'
    sample_size : optional cap on number of samples (for fast experiments)
    val_size    : fraction of data to use for validation
    tokenizer   : BertTokenizer; if None, bert-base-uncased is loaded
    batch_size  : DataLoader batch size
    max_length  : tokenizer max sequence length

    Returns
    -------
    train_loader, val_loader,
    train_texts, train_labels,
    val_texts,   val_labels
    """
    if tokenizer is None:
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    # ── Load raw data ──────────────────────────────────────────────────────────
    if source == "huggingface":
        texts, labels = load_ag_news_from_huggingface(
            split="train", sample_size=sample_size
        )
    elif source == "csv":
        if csv_path is None:
            raise ValueError("csv_path must be provided when source='csv'")
        texts, labels = load_ag_news_from_csv(csv_path, sample_size=sample_size)
    else:
        raise ValueError(f"Unknown source: {source!r}. Use 'huggingface' or 'csv'.")

    # ── Clean ──────────────────────────────────────────────────────────────────
    texts = [clean_text(t) for t in texts]

    # ── Train / val split ─────────────────────────────────────────────────────
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels,
        test_size=val_size,
        random_state=42,
        stratify=labels,
    )
    logger.info(
        "Split — train: %d | val: %d", len(train_texts), len(val_texts)
    )

    # ── Build DataLoaders ─────────────────────────────────────────────────────
    train_loader, val_loader = create_dataloaders(
        train_texts, train_labels,
        val_texts,   val_labels,
        tokenizer,
        batch_size=batch_size,
        max_length=max_length,
    )

    return (
        train_loader, val_loader,
        train_texts,  train_labels,
        val_texts,    val_labels,
    )
