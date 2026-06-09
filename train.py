"""
train.py
========
Entry point for fine-tuning BERT on the AG News dataset.

Usage
-----
# Train using AG News from Hugging Face (default):
    python train.py

# Train using the local CSV (uploaded test.csv):
    python train.py --source csv --csv_path dataset/test.csv

# Quick smoke test (500 samples, 1 epoch):
    python train.py --sample_size 500 --epochs 1

Options
-------
    --source        'huggingface' or 'csv'         (default: huggingface)
    --csv_path      path to CSV when source=csv    (default: dataset/test.csv)
    --sample_size   cap dataset size (int)         (default: None = full)
    --epochs        number of training epochs      (default: 3)
    --batch_size    samples per batch              (default: 16)
    --lr            learning rate                  (default: 2e-5)
    --max_length    tokenizer max length           (default: 128)
    --patience      early stopping patience        (default: 3)
    --output_dir    where to save checkpoints      (default: model/saved_model)
    --seed          random seed                    (default: 42)
"""

import argparse
import time
import logging
from pathlib import Path

from transformers import BertTokenizer

from utils.helpers import setup_logging, set_seed, ensure_dirs, save_json, format_duration
from utils.preprocessing import prepare_data, NUM_LABELS
from utils.trainer import full_training_pipeline
from utils.metrics import (
    plot_confusion_matrix,
    plot_training_history,
    plot_per_class_f1,
    get_classification_report,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune BERT on AG News dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source",      default="huggingface", choices=["huggingface", "csv"])
    parser.add_argument("--csv_path",    default="dataset/test.csv")
    parser.add_argument("--sample_size", type=int,   default=None)
    parser.add_argument("--epochs",      type=int,   default=3)
    parser.add_argument("--batch_size",  type=int,   default=16)
    parser.add_argument("--lr",          type=float, default=2e-5)
    parser.add_argument("--max_length",  type=int,   default=128)
    parser.add_argument("--patience",    type=int,   default=3)
    parser.add_argument("--output_dir",  default="model/saved_model")
    parser.add_argument("--seed",        type=int,   default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Setup ──────────────────────────────────────────────────────────────────
    setup_logging(log_dir="logs")
    set_seed(args.seed)
    ensure_dirs("model/saved_model", "model/tokenizer", "outputs", "logs")

    logger.info("=" * 60)
    logger.info("BERT News Classifier — Training")
    logger.info("=" * 60)
    logger.info("Config: %s", vars(args))

    # ── Tokenizer ──────────────────────────────────────────────────────────────
    logger.info("Loading BertTokenizer (bert-base-uncased)…")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    # ── Data ───────────────────────────────────────────────────────────────────
    logger.info("Preparing data (source=%s)…", args.source)
    (
        train_loader, val_loader,
        train_texts,  train_labels,
        val_texts,    val_labels,
    ) = prepare_data(
        source=args.source,
        csv_path=args.csv_path if args.source == "csv" else None,
        sample_size=args.sample_size,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    # ── Training ───────────────────────────────────────────────────────────────
    logger.info("Starting training (%d epochs)…", args.epochs)
    t_start = time.time()

    model, history = full_training_pipeline(
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer=tokenizer,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        patience=args.patience,
        num_labels=NUM_LABELS,
    )

    elapsed = time.time() - t_start
    logger.info("Training finished in %s", format_duration(elapsed))

    # ── Final evaluation ───────────────────────────────────────────────────────
    from utils.trainer import evaluate_one_epoch, get_device
    device = get_device()
    model.to(device)

    _, _, val_preds, val_true = evaluate_one_epoch(model, val_loader, device)

    report = get_classification_report(val_true, val_preds)
    logger.info("\nClassification Report:\n%s", report)
    print("\n" + "=" * 60)
    print("FINAL CLASSIFICATION REPORT")
    print("=" * 60)
    print(report)

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_confusion_matrix(val_true, val_preds, save_path="outputs/confusion_matrix.png")
    plot_per_class_f1(val_true, val_preds,     save_path="outputs/per_class_f1.png")
    plot_training_history(
        history["train_loss"], history["val_loss"],
        history["train_acc"],  history["val_acc"],
        save_path="outputs/training_history.png",
    )

    # ── Save artefacts ─────────────────────────────────────────────────────────
    save_json(history, "outputs/training_history.json")
    logger.info("All outputs saved to outputs/")

    print("\n✅ Training complete!")
    print(f"   Best model  → {args.output_dir}/best/")
    print(f"   Plots       → outputs/")
    print(f"   Duration    → {format_duration(elapsed)}")
    print(f"   Best F1     → {history['best_metrics'].get('f1', 'N/A')}")


if __name__ == "__main__":
    main()
