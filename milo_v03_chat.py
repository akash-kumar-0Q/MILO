import argparse
from pathlib import Path

import torch

from model import GPT
from tokenizer_bpe import ByteBPETokenizer


ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "checkpoints" / "milo" / "milo_v03_bpe.pt"
TOKENIZER_PATH = ROOT / "data" / "conversations" / "milo_v03_bpe_tokenizer.json"


# def generate_reply(model, tokenizer, history, max_new_tokens=128):
#     prompt_ids = tokenizer.encode(history)
#     device = next(model.parameters()).device
#     context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
#     with torch.no_grad():
#         output = model.generate(
#             context,
#             max_new_tokens=max_new_tokens,
#             temperature=0.8,
#             top_k=min(40, model.config.vocab_size),
#         )
#     generated_text = tokenizer.decode(output[0].tolist())
#     response = generated_text[len(history):].split("\nUser:", 1)[0].strip()
#     return response


def generate_reply(model, tokenizer, history, max_new_tokens=128):
    prompt_ids = tokenizer.encode(history)
    device = next(model.parameters()).device

    context = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        output = model.generate(
            context,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_k=min(40, model.config.vocab_size),
        )

    # Decode only newly generated tokens
    new_tokens = output[0][len(prompt_ids):].tolist()
    response = tokenizer.decode(new_tokens)

    # Stop when another conversation speaker label appears
    for marker in ("\nUser:", "\nANTON:"):
        response = response.split(marker, 1)[0]

    return response.strip()



def main(max_new_tokens=128):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {CHECKPOINT_PATH}. First run: python milo_v03_train.py"
        )
    tokenizer = ByteBPETokenizer.load(TOKENIZER_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = GPT.load(str(CHECKPOINT_PATH), device=device)
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Checkpoint vocabulary ({config.vocab_size}) does not match "
            f"tokenizer ({tokenizer.vocab_size})."
        )

    print("MILO v0.3 BPE | Type 'exit' to quit.")
    print(f"Device: {device} | Vocabulary: {tokenizer.vocab_size}")
    history = ""
    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            print("Milo: Goodbye!")
            break
        if not user_text:
            continue

        history += f"User: {user_text}\nANTON:"
        response = generate_reply(model, tokenizer, history, max_new_tokens)
        print(f"Milo: {response}\n")
        history += f" {response}\n\n"
        # Keep history within the model's context while preserving a prompt.
        history_ids = tokenizer.encode(history)
        if len(history_ids) > config.block_size - 32:
            history = tokenizer.decode(history_ids[-(config.block_size - 32):])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    arguments = parser.parse_args()
    if arguments.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    main(arguments.max_new_tokens)
