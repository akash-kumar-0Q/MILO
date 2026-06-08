"""
Training script for MiniGPT.

Run locally:
    python train.py

Run on Google Colab:
    Use the provided MiniGPT_Colab.ipynb notebook (recommended — free GPU).

What happens:
  1. Loads encoded training data from data/train.bin and data/val.bin
  2. Builds the GPT model
  3. Trains with AdamW optimizer
  4. Evaluates on validation set every eval_interval steps
  5. Saves the best checkpoint to checkpoints/minigpt.pt
"""

import os
import time
import numpy as np
import torch

from config import GPTConfig, SMALL
from model import GPT
from tokenizer import CharTokenizer


# ── Configuration ──────────────────────────────────────────────────────────────
# Change SMALL to TINY for a quick test, or MEDIUM for better quality
cfg = SMALL

DATA_DIR       = os.path.join(os.path.dirname(__file__), "data")
TOKENIZER_FILE = os.path.join(DATA_DIR, "tokenizer.json")
TRAIN_BIN      = os.path.join(DATA_DIR, "train.bin")
VAL_BIN        = os.path.join(DATA_DIR, "val.bin")
CKPT_DIR       = os.path.join(os.path.dirname(__file__), cfg.checkpoint_dir)
CKPT_PATH      = os.path.join(CKPT_DIR, cfg.checkpoint_name)


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_data(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint16)


def get_batch(data: np.ndarray, cfg: GPTConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (input, target) sequences."""
    ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + cfg.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + cfg.block_size + 1].astype(np.int64)) for i in ix])
    return x.to(cfg.device), y.to(cfg.device)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_data: np.ndarray,
    val_data: np.ndarray,
    cfg: GPTConfig,
) -> dict[str, float]:
    """Evaluate model on both splits and return average losses."""
    model.eval()
    losses = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        split_losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg)
            _, loss = model(x, y)
            split_losses[k] = loss.item()
        losses[split] = split_losses.mean().item()
    model.train()
    return losses


# ── Main Training Loop ─────────────────────────────────────────────────────────

def train():
    # Validate data files exist
    for path, name in [(TRAIN_BIN, "train.bin"), (VAL_BIN, "val.bin"), (TOKENIZER_FILE, "tokenizer.json")]:
        if not os.path.exists(path):
            print(f"Missing: {path}")
            print("Run first:  python data/prepare.py")
            return

    os.makedirs(CKPT_DIR, exist_ok=True)

    # Load data
    train_data = load_data(TRAIN_BIN)
    val_data   = load_data(VAL_BIN)
    print(f"Train: {len(train_data):,} tokens | Val: {len(val_data):,} tokens")

    # Update vocab size from tokenizer
    tokenizer = CharTokenizer(vocab_file=TOKENIZER_FILE)
    cfg.vocab_size = tokenizer.vocab_size

    # Build model
    model = GPT(cfg).to(cfg.device)
    print(f"Model: {model.num_parameters():,} parameters | Device: {cfg.device}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2),
    )

    best_val_loss = float("inf")
    t0 = time.time()

    print("\n" + "─" * 60)
    print(f"Training for {cfg.max_iters:,} steps ...")
    print("─" * 60)

    for step in range(cfg.max_iters + 1):

        # ── Evaluate ───────────────────────────────────────────────────────
        if step % cfg.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, cfg)
            elapsed = time.time() - t0
            print(
                f"step {step:5d}/{cfg.max_iters} | "
                f"train loss: {losses['train']:.4f} | "
                f"val loss: {losses['val']:.4f} | "
                f"time: {elapsed:.1f}s"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                model.save(CKPT_PATH, cfg)
                print(f"  ✓ Best model saved (val loss: {best_val_loss:.4f})")

        if step == cfg.max_iters:
            break

        # ── Forward + Backward ────────────────────────────────────────────
        x, y = get_batch(train_data, cfg)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

    total_time = time.time() - t0
    print("\n" + "─" * 60)
    print(f"Training complete in {total_time/60:.1f} minutes")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved at:  {CKPT_PATH}")
    print("\nNext step → run: python generate.py")


if __name__ == "__main__":
    train()
