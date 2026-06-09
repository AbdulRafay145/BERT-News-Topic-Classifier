"""
trainer.py
==========
Training and validation loops for fine-tuning BERT on AG News.

Key features
------------
* AdamW optimiser with linear warm-up + linear decay schedule
* Mixed-precision training (AMP) when a GPU is present
* Per-epoch checkpointing with early stopping
* Detailed logging of loss and accuracy at every step (optional)
"""

import os
import logging
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from transformers import (
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW

from utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


# ── Model factory ─────────────────────────────────────────────────────────────

def build_model(num_labels: int = 4, device: Optional[torch.device] = None) -> BertForSequenceClassification:
    """
    Load a pretrained bert-base-uncased with a classification head.

    The model is moved to `device` (CPU/CUDA/MPS) automatically.
    """
    if device is None:
        device = get_device()

    logger.info("Loading bert-base-uncased with %d output labels…", num_labels)
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=num_labels,
        # Reduce memory use by hiding pooler output from attention
        output_attentions=False,
        output_hidden_states=False,
    )
    model.to(device)
    logger.info("Model moved to %s", device)
    return model


def get_device() -> torch.device:
    """Return the best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info("Using device: %s", device)
    return device


# ── Training helpers ──────────────────────────────────────────────────────────

def build_optimizer_and_scheduler(
    model:           BertForSequenceClassification,
    train_loader:    DataLoader,
    lr:              float = 2e-5,
    weight_decay:    float = 0.01,
    epochs:          int   = 3,
    warmup_ratio:    float = 0.1,
) -> Tuple:
    """
    Create AdamW optimiser and a linear warm-up → linear decay scheduler.

    AdamW is the standard choice for BERT fine-tuning.
    No weight decay is applied to bias and LayerNorm parameters.
    """
    # Separate parameters that should NOT receive weight decay
    no_decay = ["bias", "LayerNorm.weight"]
    params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    optimizer = AdamW(params, lr=lr, eps=1e-8)

    total_steps  = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    logger.info(
        "Optimiser: AdamW | LR: %g | Total steps: %d | Warmup steps: %d",
        lr, total_steps, warmup_steps,
    )
    return optimizer, scheduler


# ── Core loops ────────────────────────────────────────────────────────────────

def train_one_epoch(
    model:       BertForSequenceClassification,
    loader:      DataLoader,
    optimizer:   torch.optim.Optimizer,
    scheduler,
    device:      torch.device,
    scaler:      Optional[GradScaler] = None,
    grad_clip:   float = 1.0,
    log_every:   int   = 50,
) -> Tuple[float, float]:
    """
    Run one full training epoch.

    Returns (avg_loss, accuracy).
    """
    model.train()
    total_loss   = 0.0
    correct      = 0
    total        = 0
    start        = time.time()

    for step, batch in enumerate(loader, 1):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        optimizer.zero_grad()

        if scaler is not None:
            # Mixed-precision forward pass
            with autocast():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()

        total_loss += loss.item()
        preds      = outputs.logits.argmax(dim=-1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

        if step % log_every == 0:
            elapsed = time.time() - start
            logger.info(
                "  Step %4d/%d | loss: %.4f | acc: %.4f | %.1fs elapsed",
                step, len(loader),
                total_loss / step,
                correct / total,
                elapsed,
            )

    avg_loss = total_loss / len(loader)
    accuracy = correct   / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate_one_epoch(
    model:  BertForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    """
    Run one full validation / test epoch.

    Returns (avg_loss, accuracy, all_preds, all_labels).
    """
    model.eval()
    total_loss = 0.0
    all_preds  = []
    all_labels = []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        total_loss += outputs.loss.item()
        preds = outputs.logits.argmax(dim=-1)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader)
    metrics  = compute_metrics(all_labels, all_preds)
    accuracy = metrics["accuracy"]

    logger.info("  Val loss: %.4f | Val acc: %.4f", avg_loss, accuracy)
    return avg_loss, accuracy, all_preds, all_labels


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def save_checkpoint(
    model:       BertForSequenceClassification,
    tokenizer,
    epoch:       int,
    metrics:     Dict,
    output_dir:  str = "model/saved_model",
    best:        bool = False,
):
    """Save model weights + tokenizer to disk."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    save_dir = os.path.join(output_dir, "best" if best else f"epoch_{epoch}")
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # Persist metrics alongside the checkpoint
    import json
    meta = {"epoch": epoch, **metrics}
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Checkpoint saved → %s | metrics: %s", save_dir, metrics)
    return save_dir


# ── Full training pipeline ────────────────────────────────────────────────────

class EarlyStopping:
    """Stop training when val_loss has not improved for `patience` epochs."""

    def __init__(self, patience: int = 3, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_loss  = float("inf")
        self.counter    = 0
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            logger.info(
                "EarlyStopping counter: %d / %d", self.counter, self.patience
            )
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def full_training_pipeline(
    train_loader:  DataLoader,
    val_loader:    DataLoader,
    tokenizer,
    epochs:        int   = 3,
    lr:            float = 2e-5,
    batch_size:    int   = 16,   # informational only (already set in loader)
    output_dir:    str   = "model/saved_model",
    patience:      int   = 3,
    num_labels:    int   = 4,
) -> Tuple[BertForSequenceClassification, Dict]:
    """
    Orchestrate the complete fine-tuning pipeline.

    Returns the best model and a history dict with per-epoch metrics.
    """
    device = get_device()
    model  = build_model(num_labels=num_labels, device=device)

    optimizer, scheduler = build_optimizer_and_scheduler(
        model, train_loader, lr=lr, epochs=epochs
    )

    # AMP GradScaler for CUDA only
    scaler = GradScaler() if device.type == "cuda" else None

    early_stop = EarlyStopping(patience=patience)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
    }
    best_val_loss = float("inf")
    best_metrics  = {}

    for epoch in range(1, epochs + 1):
        logger.info("=" * 60)
        logger.info("EPOCH %d / %d", epoch, epochs)
        logger.info("=" * 60)

        t_loss, t_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, scaler
        )
        v_loss, v_acc, v_preds, v_labels = evaluate_one_epoch(
            model, val_loader, device
        )

        metrics = compute_metrics(v_labels, v_preds)
        metrics["train_loss"] = round(t_loss, 4)
        metrics["val_loss"]   = round(v_loss, 4)
        metrics["train_acc"]  = round(t_acc,  4)

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)

        logger.info(
            "Epoch %d summary | train_loss: %.4f | val_loss: %.4f | "
            "val_acc: %.4f | val_f1: %.4f",
            epoch, t_loss, v_loss, v_acc, metrics["f1"],
        )

        # ── Save best checkpoint ───────────────────────────────────────────────
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_metrics  = metrics
            save_checkpoint(model, tokenizer, epoch, metrics, output_dir, best=True)
            logger.info("✔ New best model saved (val_loss: %.4f)", v_loss)

        # ── Per-epoch checkpoint ───────────────────────────────────────────────
        save_checkpoint(model, tokenizer, epoch, metrics, output_dir, best=False)

        # ── Early stopping ─────────────────────────────────────────────────────
        if early_stop(v_loss):
            logger.info("Early stopping triggered after epoch %d.", epoch)
            break

    history["best_metrics"] = best_metrics
    logger.info("Training complete. Best metrics: %s", best_metrics)
    return model, history
