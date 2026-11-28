
import os
import time
import numpy as np
import torch
from dataclasses import replace

from config import TINY
from model import GPT
from tokenizer import CharTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(ROOT, "data", "conversations")
TRAIN_BIN = os.path.join(DATA_DIR, "chat_train.bin")
VAL_BIN = os.path.join(DATA_DIR, "chat_val.bin")
TOKENIZER_FILE = os.path.join(DATA_DIR, "chat_tokenizer.json")

CKPT_DIR = os.path.join(ROOT, "checkpoints", "milo")
CKPT_PATH = os.path.join(CKPT_DIR, "milo_model.pt")

# Independent configuration. Original TINY remains unchanged.
cfg = replace(
    TINY,
    max_iters=1000,
    eval_interval=100,
    eval_iters=20,
    batch_size=16,
)


def load_data(path):
    return np.fromfile(path, dtype=np.uint16)


def get_batch(data):
    ix = torch.randint(
        len(data) - cfg.block_size,
        (cfg.batch_size,)
    )

    x = torch.stack([
        torch.from_numpy(
            data[i:i + cfg.block_size].astype(np.int64)
        )
        for i in ix
    ])

    y = torch.stack([
        torch.from_numpy(
            data[i + 1:i + cfg.block_size + 1].astype(np.int64)
        )
        for i in ix
    ])

    return x.to(cfg.device), y.to(cfg.device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    model.eval()
    results = {}

    for name, data in [
        ("train", train_data),
        ("val", val_data)
    ]:
        losses = torch.zeros(cfg.eval_iters)

        for k in range(cfg.eval_iters):
            x, y = get_batch(data)
            _, loss = model(x, y)
            losses[k] = loss.item()

        results[name] = losses.mean().item()

    model.train()
    return results


def train():
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    for path in [TRAIN_BIN, VAL_BIN, TOKENIZER_FILE]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}")

    os.makedirs(CKPT_DIR, exist_ok=True)

    train_data = load_data(TRAIN_BIN)
    val_data = load_data(VAL_BIN)

    if len(train_data) <= cfg.block_size:
        raise ValueError("Training dataset is too small.")

    if len(val_data) <= cfg.block_size:
        raise ValueError("Validation dataset is too small.")

    tokenizer = CharTokenizer(vocab_file=TOKENIZER_FILE)
    cfg.vocab_size = tokenizer.vocab_size

    model = GPT(cfg).to(cfg.device)

    print("\n================================")
    print("       MILO TRAINING")
    print("================================")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")
    print(f"Vocabulary: {cfg.vocab_size}")
    print(f"Parameters: {model.num_parameters():,}")
    print(f"Device: {cfg.device}")
    print(f"Checkpoint: {CKPT_PATH}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2)
    )

    best_val_loss = float("inf")
    start_time = time.time()

    for step in range(cfg.max_iters + 1):

        if step % cfg.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data)

            print(
                f"Step {step}/{cfg.max_iters} | "
                f"Train: {losses['train']:.4f} | "
                f"Validation: {losses['val']:.4f} | "
                f"Time: {time.time() - start_time:.1f}s"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                model.save(CKPT_PATH, cfg)
                print("Milo checkpoint saved!")

        if step == cfg.max_iters:
            break

        x, y = get_batch(train_data)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            cfg.grad_clip
        )

        optimizer.step()

    print("\nMILO TRAINING COMPLETE")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {CKPT_PATH}")


if __name__ == "__main__":
    train()
