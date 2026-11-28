"""Train a fresh MILO model on a small factual Q&A demonstration set."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import torch

from config import TINY
from model import GPT
from tokenizer_bpe import ByteBPETokenizer


ROOT = Path(__file__).resolve().parent
SOURCE_PATH = ROOT / "data" / "conversations" / "conversations.txt"
TOKENIZER_PATH = ROOT / "data" / "conversations" / "milo_v03_bpe_tokenizer.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "milo" / "milo_demo.pt"
OUTPUT_DIR = ROOT / "experiments" / "milo_demo"

SEED = 731
DEFAULT_STEPS = 2000
LOG_INTERVAL = 200
DEMO_QUESTIONS = (
    "What is AI?",
    "What is Python?",
    "What is machine learning?",
    "What is RAM?",
    "What is a CPU?",
    "What is a GPU?",
    "What is an algorithm?",
    "What is an operating system?",
    "What is a database?",
)


def read_single_line_qa(path):
    """Read adjacent User/ANTON examples from the supplied conversation corpus."""
    lines = path.read_text(encoding="utf-8").splitlines()
    pairs = {}
    for index, line in enumerate(lines):
        if not line.startswith("User: "):
            continue
        question = line[len("User: "):].strip()
        for answer_line in lines[index + 1:]:
            if answer_line.startswith("User: "):
                break
            if answer_line.startswith("ANTON: "):
                pairs.setdefault(question, answer_line[len("ANTON: "):].strip())
                break
    return pairs


def select_examples(source_path):
    pairs = read_single_line_qa(source_path)
    missing = [question for question in DEMO_QUESTIONS if question not in pairs]
    if missing:
        raise ValueError(f"Demo questions missing from source corpus: {missing}")
    return [(question, pairs[question]) for question in DEMO_QUESTIONS]


def build_batch(examples, tokenizer, block_size, device):
    """Build fixed Q&A examples with loss applied only to answer-token targets."""
    encoded = []
    for question, answer in examples:
        prompt = f"User: {question}\nANTON:"
        # Encode the prompt and response independently so inference uses the same
        # prompt token IDs even if a BPE merge could cross their text boundary.
        prompt_ids = tokenizer.encode(prompt)
        answer_ids = tokenizer.encode(f" {answer}\n")
        sequence = prompt_ids + answer_ids
        if len(sequence) - 1 > block_size:
            raise ValueError(f"Example exceeds the model context: {question}")
        encoded.append((prompt_ids, sequence))

    max_input_length = max(len(sequence) - 1 for _, sequence in encoded)
    inputs = torch.zeros((len(encoded), max_input_length), dtype=torch.long)
    targets = torch.full((len(encoded), max_input_length), -100, dtype=torch.long)
    for row, (prompt_ids, sequence) in enumerate(encoded):
        input_ids = sequence[:-1]
        target_ids = sequence[1:]
        inputs[row, :len(input_ids)] = torch.tensor(input_ids, dtype=torch.long)
        # The first answer token is sequence[prompt_length]. Its prediction uses
        # input position prompt_length - 1 (the final token of the question prefix).
        target_start = len(prompt_ids) - 1
        targets[row, target_start:len(target_ids)] = torch.tensor(
            target_ids[target_start:], dtype=torch.long
        )
    return inputs.to(device), targets.to(device)


def train(steps=DEFAULT_STEPS):
    if steps < 1:
        raise ValueError("Training steps must be at least 1.")
    if CHECKPOINT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing checkpoint: {CHECKPOINT_PATH}"
        )
    for path in (SOURCE_PATH, TOKENIZER_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required demo input is missing: {path}")

    tokenizer = ByteBPETokenizer.load(TOKENIZER_PATH)
    examples = select_examples(SOURCE_PATH)
    config = replace(
        TINY,
        vocab_size=tokenizer.vocab_size,
        batch_size=len(examples),
        max_iters=steps,
        learning_rate=8e-4,
        weight_decay=0.01,
        dropout=0.0,
    )
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device(config.device)
    model = GPT(config).to(device)  # New random initialization; no checkpoint load.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2),
    )
    inputs, targets = build_batch(examples, tokenizer, config.block_size, device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("MILO factual Q&A demonstration training")
    print("Fresh random initialization. Existing checkpoints are never read.")
    print(f"Examples: {len(examples)} | Parameters: {model.num_parameters():,}")
    print(f"Device: {device} | Steps: {steps} | Learning rate: {config.learning_rate}")
    print("Loss is calculated only over answer tokens; question text is context.")
    for question, answer in examples:
        print(f"  {question} -> {answer}")

    losses = []
    model.eval()
    with torch.no_grad():
        _, initial_loss = model(inputs, targets)
    losses.append((0, float(initial_loss.item())))
    print(f"Step 0/{steps} | answer-token loss {initial_loss.item():.4f}")

    model.train()
    for step in range(1, steps + 1):
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if step % LOG_INTERVAL == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                _, measured = model(inputs, targets)
            losses.append((step, float(measured.item())))
            print(f"Step {step}/{steps} | answer-token loss {measured.item():.4f}")
            model.train()

    model.eval()
    with torch.no_grad():
        _, final_loss = model(inputs, targets)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects every existing checkpoint, including this target.
    with CHECKPOINT_PATH.open("xb") as checkpoint_file:
        torch.save({"model_state": model.state_dict(), "config": config}, checkpoint_file)

    with (OUTPUT_DIR / "training_loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "answer_token_loss"))
        writer.writerows((step, f"{loss:.8f}") for step, loss in losses)
    summary = {
        "seed": SEED,
        "steps": steps,
        "device": str(device),
        "parameter_count": model.num_parameters(),
        "learning_rate": config.learning_rate,
        "dropout": config.dropout,
        "weight_decay": config.weight_decay,
        "initial_answer_token_loss": float(initial_loss.item()),
        "final_answer_token_loss": float(final_loss.item()),
        "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)),
        "checkpoint_loaded_during_training": False,
        "examples": [{"question": q, "answer": a} for q, a in examples],
    }
    (OUTPUT_DIR / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Final answer-token loss: {final_loss.item():.4f}")
    print(f"Saved new checkpoint: {CHECKPOINT_PATH}")
    print("No other checkpoint path was written.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    train(parser.parse_args().steps)
