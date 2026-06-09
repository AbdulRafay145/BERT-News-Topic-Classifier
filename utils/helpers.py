"""
helpers.py
==========
Shared utility functions: logging setup, seed fixing, directory creation.
"""

import os
import json
import random
import logging
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Any, Dict


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(log_dir: str = "logs", level: int = logging.INFO) -> logging.Logger:
    """
    Configure root logger to write to both console and a dated log file.

    Returns the root logger.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = os.path.join(log_dir, f"run_{timestamp}.log")

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file),
        ],
    )
    logger = logging.getLogger(__name__)
    logger.info("Log file: %s", log_file)
    return logger


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Fix random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    except ImportError:
        pass


# ── File I/O ──────────────────────────────────────────────────────────────────

def save_json(obj: Any, path: str, indent: int = 2):
    """Serialise obj to a JSON file, creating parent directories as needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)


def load_json(path: str) -> Any:
    """Load JSON from file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs(*dirs: str):
    """Create multiple directories (if they don't exist)."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


# ── Training config ───────────────────────────────────────────────────────────

DEFAULT_CONFIG: Dict = {
    "model_name":    "bert-base-uncased",
    "num_labels":    4,
    "max_length":    128,
    "batch_size":    16,
    "epochs":        3,
    "lr":            2e-5,
    "weight_decay":  0.01,
    "warmup_ratio":  0.1,
    "val_size":      0.2,
    "patience":      3,
    "seed":          42,
    "output_dir":    "model/saved_model",
    "log_dir":       "logs",
    "outputs_dir":   "outputs",
}


def load_config(path: str = ".env") -> Dict:
    """
    Load training config from a JSON file.

    Falls back to DEFAULT_CONFIG for any missing keys.
    """
    if os.path.exists(path):
        try:
            cfg = load_json(path)
            return {**DEFAULT_CONFIG, **cfg}
        except Exception:
            pass
    return DEFAULT_CONFIG.copy()


def format_duration(seconds: float) -> str:
    """Human-readable duration string."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"
