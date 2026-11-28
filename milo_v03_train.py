"""Train a fresh MILO v0.3 GPT model using the byte-BPE conversation data."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

from config import TINY
from model import GPT
from tokenizer_bpe import ByteBPETokenizer


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "conversations"
TRAIN_PATH = DATA_DIR / "chat_v03_train.bin"
VAL_PATH = DATA_DIR / "chat_v03_val.bin"
TOKENIZER_PATH = DATA_DIR / "milo_v03_bpe_tokenizer.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "milo" / "milo_v03_bpe.pt"


def load_data(path):
    return np.fromfile(path, dtype=np.uint16)


def get_batch(data, config):
    starts = torch.randint(0, len(data) - config.block_size, (config.batch_size,))
    inputs = torch.stack([
        torch.from_numpy(data[int(start):int(start) + config.block_size].astype(np.int64))
        for start in starts
    ])
    targets = torch.stack([
        torch.from_numpy(data[int(start) + 1:int(start) + config.block_size + 1].astype(np.int64))
        for start in starts
    ])
    return inputs.to(config.device), targets.to(config.device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, config):
    model.eval()
    results = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.empty(config.eval_iters)
        for index in range(config.eval_iters):
            inputs, targets = get_batch(data, config)
            _, loss = model(inputs, targets)
            losses[index] = loss.item()
        results[name] = losses.mean().item()
    model.train()
    return results


def train(max_iters=1000, overwrite_checkpoint=False):
    if max_iters < 1:
        raise ValueError("Training steps must be at least 1.")
    for path in (TRAIN_PATH, VAL_PATH, TOKENIZER_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. First run: python data/conversations/prepare_milo_v03.py"
            )
    if CHECKPOINT_PATH.exists() and not overwrite_checkpoint:
        raise FileExistsError(
            f"Checkpoint already exists: {CHECKPOINT_PATH}. "
            "Use --overwrite-checkpoint only when replacing this v0.3 checkpoint is intended."
        )

    tokenizer = ByteBPETokenizer.load(TOKENIZER_PATH)
    train_data = load_data(TRAIN_PATH)
    val_data = load_data(VAL_PATH)
    if len(train_data) <= TINY.block_size or len(val_data) <= TINY.block_size:
        raise ValueError("Training and validation data must each exceed block_size tokens.")
    if int(max(train_data.max(), val_data.max())) >= tokenizer.vocab_size:
        raise ValueError("Encoded dataset contains token IDs outside the BPE vocabulary.")

    config = replace(
        TINY,
        vocab_size=tokenizer.vocab_size,
        max_iters=max_iters,
        eval_interval=min(100, max_iters),
        eval_iters=20,
        batch_size=16,
    )
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Construct a new model from the architecture config. No checkpoint is loaded.
    model = GPT(config).to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2),
    )

    print("MILO v0.3 BPE training (fresh random initialization)")
    print(f"Vocabulary: {config.vocab_size}")
    print(f"Parameters: {model.num_parameters():,}")
    print(f"Training/validation tokens: {len(train_data):,}/{len(val_data):,}")
    print(f"Device: {config.device}")
    print(f"Steps: {config.max_iters}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    for step in range(config.max_iters + 1):
        if step % config.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, config)
            print(
                f"Step {step}/{config.max_iters} | "
                f"train loss {losses['train']:.4f} | val loss {losses['val']:.4f}"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                model.save(str(CHECKPOINT_PATH), config)

        if step == config.max_iters:
            break
        inputs, targets = get_batch(train_data, config)
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

    print(f"Training finished. Best validation loss: {best_val_loss:.4f}")
    print("Training completion is not evidence of broad language understanding.")
    return best_val_loss


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--overwrite-checkpoint", action="store_true")
    args = parser.parse_args()
    train(args.steps, args.overwrite_checkpoint)
