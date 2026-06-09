"""
predict.py
==========
Command-line interface for single and batch news classification.

Usage
-----
# Single prediction:
    python predict.py --text "Apple launches new AI-powered iPhone"

# Batch prediction from a text file (one headline per line):
    python predict.py --file headlines.txt

# Batch prediction from the test CSV:
    python predict.py --csv dataset/test.csv --n 20

# Export results to JSON:
    python predict.py --csv dataset/test.csv --n 100 --export outputs/predictions.json
"""

import argparse
import json
import csv
import logging
from pathlib import Path

from utils.helpers import setup_logging
from utils.inference import NewsClassifier, LABEL_MAP

logger = logging.getLogger(__name__)

BANNER = """
╔══════════════════════════════════════════════╗
║   BERT News Classifier — Inference CLI       ║
╚══════════════════════════════════════════════╝
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify news headlines with a fine-tuned BERT model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text",  type=str, help="Single news headline to classify")
    group.add_argument("--file",  type=str, help="Path to a text file (one headline per line)")
    group.add_argument("--csv",   type=str, help="Path to a CSV file (must have a 'Title' column or first column)")

    parser.add_argument("--model_dir", default="model/saved_model/best")
    parser.add_argument("--top_k",    type=int,  default=4, help="Number of top predictions to show")
    parser.add_argument("--n",        type=int,  default=None, help="Max samples to process (CSV mode)")
    parser.add_argument("--export",   type=str,  default=None, help="Export results to a JSON file")
    return parser.parse_args()


def print_result(result: dict, index: int = None):
    """Pretty-print a single prediction result."""
    prefix = f"[{index}] " if index is not None else ""
    print(f"\n{prefix}TEXT:       {result['text'][:100]}{'…' if len(result['text']) > 100 else ''}")
    print(f"  CATEGORY:   {result['emoji']}  {result['category']}")
    print(f"  CONFIDENCE: {result['confidence']:.1f}%")
    print("  PROBABILITIES:")
    for item in result["top_k_predictions"]:
        bar = "█" * int(item["probability"] / 5)
        print(f"    {item['category']:<12}  {item['probability']:5.1f}%  {bar}")


def main():
    setup_logging(log_dir="logs")
    args = parse_args()
    print(BANNER)

    clf = NewsClassifier(model_dir=args.model_dir)

    # ── Single text ────────────────────────────────────────────────────────────
    if args.text:
        result = clf.predict(args.text, top_k=args.top_k)
        print_result(result)
        if args.export:
            Path(args.export).parent.mkdir(parents=True, exist_ok=True)
            with open(args.export, "w") as f:
                json.dump([result], f, indent=2)
            print(f"\n💾 Exported to {args.export}")

    # ── Text file ──────────────────────────────────────────────────────────────
    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]

        if args.n:
            texts = texts[:args.n]

        logger.info("Classifying %d headlines from %s…", len(texts), args.file)
        results = clf.predict_batch(texts)

        for i, r in enumerate(results, 1):
            print_result(r, index=i)

        if args.export:
            Path(args.export).parent.mkdir(parents=True, exist_ok=True)
            with open(args.export, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\n💾 Exported {len(results)} results to {args.export}")

    # ── CSV ────────────────────────────────────────────────────────────────────
    elif args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
        df.columns = [c.strip() for c in df.columns]

        # Determine text column
        if "Title" in df.columns:
            texts = df["Title"].astype(str).tolist()
        elif "text" in df.columns:
            texts = df["text"].astype(str).tolist()
        else:
            texts = df.iloc[:, 0].astype(str).tolist()

        if args.n:
            texts = texts[:args.n]

        logger.info("Classifying %d headlines from %s…", len(texts), args.csv)
        results = clf.predict_batch(texts)

        for i, r in enumerate(results[:10], 1):
            print_result(r, index=i)

        if len(results) > 10:
            print(f"\n  … and {len(results) - 10} more (use --export to save all)")

        if args.export:
            Path(args.export).parent.mkdir(parents=True, exist_ok=True)
            with open(args.export, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\n💾 Exported {len(results)} results to {args.export}")


if __name__ == "__main__":
    main()
