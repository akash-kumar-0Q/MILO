"""Isolated single-sequence memorization experiment for MILO v0.3."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from config import TINY
from model import GPT
from tokenizer_bpe import ByteBPETokenizer


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "conversations" / "chat_v03_train.bin"
TOKENIZER_PATH = ROOT / "data" / "conversations" / "milo_v03_bpe_tokenizer.json"
OUTPUT_DIR = ROOT / "experiments" / "memorization"
SEED = 2026
SEQUENCE_OFFSET = 0
TRAINING_STEPS = 300
LOG_INTERVAL = 50


def write_loss_svg(points, path):
    """Write a small loss plot as SVG without requiring a plotting package."""
    width, height = 900, 520
    left, right, top, bottom = 82, 28, 42, 72
    plot_w, plot_h = width - left - right, height - top - bottom
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if y_max == y_min:
        y_max = y_min + 1.0
    y_pad = (y_max - y_min) * 0.08
    y_min, y_max = max(0.0, y_min - y_pad), y_max + y_pad

    def px(x):
        return left + (x - x_min) / max(1, x_max - x_min) * plot_w

    def py(y):
        return top + (y_max - y) / (y_max - y_min) * plot_h

    path_points = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
    y_ticks = [y_min + (y_max - y_min) * i / 5 for i in range(6)]
    x_ticks = sorted(set([x_min, *[x for x in xs if x % 50 == 0], x_max]))
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="25" text-anchor="middle" font-family="sans-serif" font-size="18">MILO single-sequence memorization: loss</text>',
    ]
    for tick in y_ticks:
        y = py(tick)
        pieces.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd"/>')
        pieces.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{tick:.3f}</text>')
    for tick in x_ticks:
        x = px(tick)
        pieces.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}" stroke="#eeeeee"/>')
        pieces.append(f'<text x="{x:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="sans-serif" font-size="12">{tick}</text>')
    pieces.extend([
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
        f'<polyline points="{path_points}" fill="none" stroke="#1769aa" stroke-width="3"/>',
        f'<text x="{left + plot_w/2:.1f}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="14">Training step</text>',
        f'<text transform="translate(22 {top + plot_h/2:.1f}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="14">Cross-entropy loss (nats/token)</text>',
        '</svg>',
    ])
    path.write_text("\n".join(pieces), encoding="utf-8")


def run(steps=TRAINING_STEPS):
    if steps < 1:
        raise ValueError("Training steps must be at least 1.")
    for path in (TRAIN_PATH, TOKENIZER_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required experiment input is missing: {path}")

    tokenizer = ByteBPETokenizer.load(TOKENIZER_PATH)
    data = np.fromfile(TRAIN_PATH, dtype=np.uint16)
    block_size = TINY.block_size
    start = SEQUENCE_OFFSET
    end = start + block_size + 1  # 128 contexts plus their next-token targets
    if len(data) < end:
        raise ValueError(f"Training data has {len(data)} tokens; need at least {end}.")
    if int(data[start:end].max()) >= tokenizer.vocab_size:
        raise ValueError("Selected data contains an ID outside the BPE vocabulary.")

    config = replace(
        TINY,
        vocab_size=tokenizer.vocab_size,
        batch_size=1,
        max_iters=steps,
        learning_rate=3e-4,
    )
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device(config.device)

    # Construct from config only: this creates new random weights. No checkpoint is read.
    model = GPT(config).to(device)
    initial_parameters = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2),
    )

    window = torch.tensor(data[start:end].astype(np.int64), dtype=torch.long, device=device)
    inputs = window[:-1].unsqueeze(0)  # (1, 128)
    targets = window[1:].unsqueeze(0)  # next token at each of the 128 positions
    points = []

    def evaluate_loss():
        model.eval()
        with torch.no_grad():
            _, loss = model(inputs, targets)
        model.train()
        return float(loss.item())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("MILO controlled memorization experiment")
    print("Fresh random initialization; no checkpoint is loaded or saved.")
    print(f"Architecture: {config.n_layer} layers, {config.n_head} heads, {config.n_embd} embedding, context {block_size}, vocabulary {config.vocab_size}")
    print(f"Parameters: {model.num_parameters():,} | Device: {device} | Sequence offset: {start}")
    print(f"Training positions: {inputs.shape[1]} | Steps: {steps} | Learning rate: {config.learning_rate}")
    print("Selected material:")
    print(tokenizer.decode(window.tolist()))

    initial_loss = evaluate_loss()
    points.append((0, initial_loss))
    print(f"Step 0/{steps} | loss {initial_loss:.4f}")

    model.train()
    for step in range(1, steps + 1):
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if step % LOG_INTERVAL == 0 or step == steps:
            measured_loss = evaluate_loss()
            points.append((step, measured_loss))
            print(f"Step {step}/{steps} | loss {measured_loss:.4f}")

    final_loss = evaluate_loss()
    with torch.no_grad():
        squared_change = sum(
            (parameter - initial).float().pow(2).sum()
            for parameter, initial in zip(model.parameters(), initial_parameters)
        )
        parameter_change_l2 = float(squared_change.sqrt().item())
    model.eval()
    with torch.no_grad():
        prompt = inputs[:, :32]
        generated = model.generate(prompt, max_new_tokens=96, temperature=0.8, top_k=20)
    generated_text = tokenizer.decode(generated[0].tolist())

    with (OUTPUT_DIR / "loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "loss"))
        writer.writerows((step, f"{loss:.8f}") for step, loss in points)
    write_loss_svg(points, OUTPUT_DIR / "loss_curve.svg")
    summary = {
        "seed": SEED,
        "sequence_offset": start,
        "context_positions": int(inputs.shape[1]),
        "steps": steps,
        "learning_rate": config.learning_rate,
        "device": str(device),
        "parameter_count": model.num_parameters(),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduction": initial_loss - final_loss,
        "parameter_change_l2": parameter_change_l2,
        "training_sequence": tokenizer.decode(window.tolist()),
        "generation_prompt": tokenizer.decode(prompt[0].tolist()),
        "generated_text": generated_text,
        "checkpoint_loaded": False,
        "checkpoint_saved": False,
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Final evaluation on same fixed sequence | loss {final_loss:.4f} (started {initial_loss:.4f})")
    print(f"L2 distance from initial parameter values: {parameter_change_l2:.4f}")
    print("Generated continuation (prompt is included):")
    print(generated_text)
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=TRAINING_STEPS)
    run(parser.parse_args().steps)
