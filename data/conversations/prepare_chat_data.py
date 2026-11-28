
"""
ANTON Conversational Dataset Preparation
Creates separate training files without touching Shakespeare data.
"""

import sys
import random
from pathlib import Path

import numpy as np

# Locate the main MiniGPT project directory
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tokenizer import CharTokenizer

# Input dataset
DATASET_PATH = Path(__file__).with_name("conversations.txt")

# Separate ANTON output files
OUTPUT_DIR = Path(__file__).resolve().parent

TRAIN_PATH = OUTPUT_DIR / "chat_train.bin"
VAL_PATH = OUTPUT_DIR / "chat_val.bin"
TOKENIZER_PATH = OUTPUT_DIR / "chat_tokenizer.json"

# Reproducible dataset split
RANDOM_SEED = 42
TRAIN_RATIO = 0.90


def load_conversations():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    text = DATASET_PATH.read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n").strip()

    conversations = [
        block.strip()
        for block in text.split("\n\n")
        if block.strip()
    ]

    valid = []

    for conversation in conversations:
        if "User:" in conversation and "ANTON:" in conversation:
            valid.append(conversation)
        else:
            print("Skipping invalid conversation:")
            print(conversation)

    if len(valid) < 2:
        raise ValueError(
            "At least two valid conversation examples are required."
        )

    return valid


def prepare_dataset():
    print("\n========================================")
    print(" ANTON CONVERSATIONAL DATA PREPARATION")
    print("========================================\n")

    conversations = load_conversations()

    print(f"Conversations loaded: {len(conversations)}")

    # Shuffle and split complete conversations
    random.seed(RANDOM_SEED)
    random.shuffle(conversations)

    split_index = int(len(conversations) * TRAIN_RATIO)
    split_index = max(1, min(split_index, len(conversations) - 1))

    train_conversations = conversations[:split_index]
    val_conversations = conversations[split_index:]

    train_text = "\n\n".join(train_conversations) + "\n\n"
    val_text = "\n\n".join(val_conversations) + "\n\n"

    # Build a separate character tokenizer.
    # Include both splits so validation characters are known.
    full_text = train_text + val_text
    tokenizer = CharTokenizer(text=full_text)

    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    # Save numerical data using the same format as MiniGPT
    np.array(train_ids, dtype=np.uint16).tofile(TRAIN_PATH)
    np.array(val_ids, dtype=np.uint16).tofile(VAL_PATH)

    # Save separate tokenizer
    tokenizer.save(str(TOKENIZER_PATH))

    print("\n----------- RESULTS -----------")
    print(f"Training conversations: {len(train_conversations)}")
    print(f"Validation conversations: {len(val_conversations)}")
    print(f"Training characters: {len(train_ids):,}")
    print(f"Validation characters: {len(val_ids):,}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    print("\nFiles created:")
    print(f"Training data: {TRAIN_PATH}")
    print(f"Validation data: {VAL_PATH}")
    print(f"Tokenizer: {TOKENIZER_PATH}")

    print("\nDataset preparation complete!")

    if len(train_ids) < 1000:
        print("\nWARNING:")
        print("Your dataset is very small.")
        print("We should expand it before serious model training.")

    print("\nNext: inspect the dataset before training.")


if __name__ == "__main__":
    prepare_dataset()
