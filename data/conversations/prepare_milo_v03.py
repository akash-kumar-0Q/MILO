"""Prepare a separate byte-BPE dataset for MILO v0.3.

Reads only conversations.txt and writes versioned artifacts alongside it.
Existing v0.2 datasets and tokenizer files are not used or overwritten.
"""

import argparse
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT))
from tokenizer_bpe import ByteBPETokenizer


DATASET_PATH = Path(__file__).with_name("conversations.txt")
OUTPUT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = OUTPUT_DIR / "chat_v03_train.bin"
VAL_PATH = OUTPUT_DIR / "chat_v03_val.bin"
TOKENIZER_PATH = OUTPUT_DIR / "milo_v03_bpe_tokenizer.json"


def load_conversations():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Conversation dataset not found: {DATASET_PATH}")

    raw_text = DATASET_PATH.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    conversations = [block.strip() for block in raw_text.split("\n\n") if block.strip()]
    valid = [
        conversation
        for conversation in conversations
        if "User:" in conversation and "ANTON:" in conversation
    ]
    if len(valid) < 2:
        raise ValueError("At least two valid User:/ANTON: conversations are required.")
    return valid


def prepare_dataset(max_vocab_size=512, min_frequency=2):
    conversations = load_conversations()
    random.Random(42).shuffle(conversations)

    split_index = int(len(conversations) * 0.9)
    split_index = max(1, min(split_index, len(conversations) - 1))
    train_text = "\n\n".join(conversations[:split_index]) + "\n\n"
    val_text = "\n\n".join(conversations[split_index:]) + "\n\n"

    # Learn merges from the training portion only. Byte fallback encodes any
    # validation or user-input character even when it was not seen in training.
    tokenizer = ByteBPETokenizer.train(
        train_text,
        max_vocab_size=max_vocab_size,
        min_frequency=min_frequency,
    )
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    np.asarray(train_ids, dtype=np.uint16).tofile(TRAIN_PATH)
    np.asarray(val_ids, dtype=np.uint16).tofile(VAL_PATH)
    tokenizer.save(TOKENIZER_PATH)

    print(f"Conversations: {len(conversations)} total")
    print(f"Training conversations: {split_index}")
    print(f"Validation conversations: {len(conversations) - split_index}")
    print(f"BPE vocabulary: {tokenizer.vocab_size} tokens")
    print(f"Training tokens: {len(train_ids):,}")
    print(f"Validation tokens: {len(val_ids):,}")
    print(f"Training data: {TRAIN_PATH}")
    print(f"Validation data: {VAL_PATH}")
    print(f"Tokenizer: {TOKENIZER_PATH}")
    return tokenizer.vocab_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-vocab-size", type=int, default=512)
    parser.add_argument("--min-frequency", type=int, default=2)
    arguments = parser.parse_args()
    prepare_dataset(arguments.max_vocab_size, arguments.min_frequency)
