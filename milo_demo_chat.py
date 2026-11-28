"""Load and query the separately trained MILO factual Q&A demo checkpoint."""

import argparse
from pathlib import Path

import torch

from model import GPT
from tokenizer_bpe import ByteBPETokenizer
from milo_demo_train import DEMO_QUESTIONS, SOURCE_PATH, select_examples


ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "checkpoints" / "milo" / "milo_demo.pt"
TOKENIZER_PATH = ROOT / "data" / "conversations" / "milo_v03_bpe_tokenizer.json"


def load_demo():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Demo checkpoint not found: {CHECKPOINT_PATH}. Run milo_demo_train.py first."
        )
    tokenizer = ByteBPETokenizer.load(TOKENIZER_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = GPT.load(str(CHECKPOINT_PATH), device=device)
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint and tokenizer vocabulary sizes do not match.")
    return model, tokenizer, torch.device(device), config


def answer_question(model, tokenizer, device, question, max_new_tokens=80):
    prompt = f"User: {question.strip()}\nANTON:"
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("Prompt encoded to an empty token sequence.")
    if len(prompt_ids) >= model.config.block_size:
        raise ValueError("Question is too long for this demo's context window.")
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        generated = model.generate(
            prompt_tensor,
            max_new_tokens=min(max_new_tokens, model.config.block_size - len(prompt_ids)),
            temperature=1.0,
            top_k=1,
        )
    continuation = tokenizer.decode(generated[0, len(prompt_ids):].tolist())
    # These demo answers are single line. Stop when the model emits the trained
    # line ending so extra sampling does not turn one answer into another example.
    return continuation.split("\n", 1)[0].strip()


def self_test(model, tokenizer, device):
    expected = dict(select_examples(SOURCE_PATH))
    results = []
    for question in DEMO_QUESTIONS:
        answer = answer_question(model, tokenizer, device, question)
        correct = answer == expected[question]
        results.append((question, answer, expected[question], correct))
        print(f"Prompt: {question}")
        print(f"MILO: {answer}")
        print(f"Expected: {expected[question]}")
        print(f"Result: {'CORRECT (exact match)' if correct else 'NOT AN EXACT MATCH'}\n")
    count = sum(result[3] for result in results)
    print(f"Exact matches: {count}/{len(results)}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="Question, for example: What is Python?")
    parser.add_argument(
        "--self-test", action="store_true", help="Run all fixed demo questions and compare to source answers."
    )
    args = parser.parse_args()
    if not args.self_test and not args.prompt:
        parser.error("Provide a question or use --self-test.")

    model, tokenizer, device, config = load_demo()
    print(f"Loaded saved demo checkpoint on {device} ({model.num_parameters():,} parameters).")
    print("Inference starts from the saved weights; no training runs in this process.\n")
    if args.self_test:
        self_test(model, tokenizer, device)
    else:
        print(answer_question(model, tokenizer, device, args.prompt))


if __name__ == "__main__":
    main()
