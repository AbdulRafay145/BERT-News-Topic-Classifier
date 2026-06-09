"""
evaluate.py
===========
Evaluate a saved BERT checkpoint on the AG News test split
(or a custom CSV) and produce a full report with plots.

Usage
-----
    python evaluate.py                              # eval on HF test split
    python evaluate.py --csv dataset/test.csv       # eval on local CSV
    python evaluate.py --sample_size 1000           # quick eval
"""

import argparse
import logging

import torch
from transformers import BertForSequenceClassification, BertTokenizer

from utils.helpers import setup_logging, ensure_dirs
from utils.preprocessing import prepare_data, NUM_LABELS
from utils.trainer import evaluate_one_epoch, get_device
from utils.metrics import (
    compute_metrics,
    compute_per_class_metrics,
    get_classification_report,
    plot_confusion_matrix,
    plot_per_class_f1,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned BERT on AG News test data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_dir",   default="model/saved_model/best")
    parser.add_argument("--source",      default="huggingface", choices=["huggingface", "csv"])
    parser.add_argument("--csv",         default="dataset/test.csv", dest="csv_path")
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--max_length",  type=int, default=128)
    return parser.parse_args()


def main():
    setup_logging(log_dir="logs")
    ensure_dirs("outputs")
    args = parse_args()

    # ── Load model ─────────────────────────────────────────────────────────────
    logger.info("Loading model from %s…", args.model_dir)
    device    = get_device()
    tokenizer = BertTokenizer.from_pretrained(args.model_dir)
    model     = BertForSequenceClassification.from_pretrained(
        args.model_dir, num_labels=NUM_LABELS
    )
    model.to(device)
    model.eval()

    # ── Load test data ─────────────────────────────────────────────────────────
    # We repurpose prepare_data with val_size=1.0 hack, or load CSV directly.
    # For simplicity we load the HF test split (or CSV) into a DataLoader.
    if args.source == "huggingface":
        from utils.preprocessing import load_ag_news_from_huggingface, AGNewsDataset
        from torch.utils.data import DataLoader

        texts, labels = load_ag_news_from_huggingface(
            split="test", sample_size=args.sample_size
        )
    else:
        from utils.preprocessing import load_ag_news_from_csv, AGNewsDataset
        from torch.utils.data import DataLoader

        texts, labels = load_ag_news_from_csv(args.csv_path, sample_size=args.sample_size)

    from utils.preprocessing import clean_text, AGNewsDataset
    from torch.utils.data import DataLoader

    texts = [clean_text(t) for t in texts]
    dataset = AGNewsDataset(texts, labels, tokenizer, max_length=args.max_length)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    logger.info("Test samples: %d", len(texts))

    # ── Evaluate ───────────────────────────────────────────────────────────────
    _, _, preds, true_labels = evaluate_one_epoch(model, loader, device)

    # ── Reports ────────────────────────────────────────────────────────────────
    metrics = compute_metrics(true_labels, preds)
    logger.info("Overall metrics: %s", metrics)

    per_class = compute_per_class_metrics(true_labels, preds)
    report    = get_classification_report(true_labels, preds)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    print("\n" + report)

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_confusion_matrix(true_labels, preds, save_path="outputs/eval_confusion_matrix.png")
    plot_per_class_f1(true_labels, preds,     save_path="outputs/eval_per_class_f1.png")

    print("✅ Evaluation complete. Plots saved to outputs/")


if __name__ == "__main__":
    main()
