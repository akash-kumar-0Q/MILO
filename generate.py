"""
Text generation script — load a trained model and generate text.

Usage:
    python generate.py
    python generate.py --prompt "To be or not to be" --tokens 300
    python generate.py --prompt "Once upon a time" --temp 1.2 --topk 50
"""

import os
import argparse
import torch

from model import GPT
from tokenizer import CharTokenizer


DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
CKPT_DIR  = os.path.join(os.path.dirname(__file__), "checkpoints")
CKPT_PATH = os.path.join(CKPT_DIR, "minigpt.pt")
VOCAB_FILE = os.path.join(DATA_DIR, "tokenizer.json")


def generate(
    prompt: str = "\n",
    max_new_tokens: int = 500,
    temperature: float = 0.8,
    top_k: int = 200,
    device: str = None,
) -> str:
    # Auto-detect device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Check files exist
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(
            f"No checkpoint found at {CKPT_PATH}.\n"
            "Train the model first:  python train.py"
        )
    if not os.path.exists(VOCAB_FILE):
        raise FileNotFoundError(
            f"Tokenizer not found at {VOCAB_FILE}.\n"
            "Prepare data first:  python data/prepare.py"
        )

    # Load model & tokenizer
    model, config = GPT.load(CKPT_PATH, device=device)
    tokenizer = CharTokenizer(vocab_file=VOCAB_FILE)

    print(f"Model loaded | {model.num_parameters():,} parameters | device: {device}")
    print(f"Generating {max_new_tokens} tokens | temp={temperature} | top_k={top_k}\n")
    print("─" * 60)
    print(prompt, end="", flush=True)

    # Encode prompt
    prompt_ids = tokenizer.encode(prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    # Decode only the newly generated tokens
    new_ids = output_ids[0][len(prompt_ids):].tolist()
    generated_text = tokenizer.decode(new_ids)
    print(generated_text)
    print("─" * 60)

    return prompt + generated_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text from MiniGPT")
    parser.add_argument("--prompt", type=str, default="\n",
                        help="Starting text for generation")
    parser.add_argument("--tokens", type=int, default=500,
                        help="Number of new tokens to generate")
    parser.add_argument("--temp", type=float, default=0.8,
                        help="Temperature (0.5=focused, 1.0=balanced, 1.5=creative)")
    parser.add_argument("--topk", type=int, default=200,
                        help="Top-k sampling (lower = more conservative)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: cuda or cpu (auto-detected if not set)")
    args = parser.parse_args()

    generate(
        prompt=args.prompt,
        max_new_tokens=args.tokens,
        temperature=args.temp,
        top_k=args.topk,
        device=args.device,
    )
