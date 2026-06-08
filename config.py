from dataclasses import dataclass, field
import torch


@dataclass
class GPTConfig:
    # ── Tokenizer ──────────────────────────────────────────────────────────
    vocab_size: int = 65          # updated automatically after data prep

    # ── Architecture ───────────────────────────────────────────────────────
    block_size: int = 256         # max context length (tokens the model sees at once)
    n_layer: int = 6              # number of transformer blocks stacked
    n_head: int = 6               # attention heads per block  (n_embd % n_head == 0)
    n_embd: int = 384             # embedding / hidden dimension
    dropout: float = 0.2          # dropout rate (0 = no dropout during inference)

    # ── Training ───────────────────────────────────────────────────────────
    batch_size: int = 64          # sequences per training step
    max_iters: int = 5000         # total training steps
    learning_rate: float = 3e-4   # AdamW learning rate
    weight_decay: float = 1e-1    # L2 regularisation
    beta1: float = 0.9            # AdamW β₁
    beta2: float = 0.95           # AdamW β₂
    grad_clip: float = 1.0        # clip gradients to this norm

    # ── Evaluation ─────────────────────────────────────────────────────────
    eval_interval: int = 500      # evaluate every N steps
    eval_iters: int = 200         # number of batches used for evaluation

    # ── Checkpointing ──────────────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "minigpt.pt"

    # ── Device ─────────────────────────────────────────────────────────────
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # ── Generation defaults ────────────────────────────────────────────────
    temperature: float = 0.8      # higher = more creative, lower = more focused
    top_k: int = 200              # only sample from top-k tokens


# Tiny config — trains in ~5 min on Colab free GPU, good for testing
TINY = GPTConfig(
    block_size=128,
    n_layer=4,
    n_head=4,
    n_embd=128,
    max_iters=2000,
    batch_size=32,
)

# Small config — trains in ~30 min on Colab, decent quality
SMALL = GPTConfig(
    block_size=256,
    n_layer=6,
    n_head=6,
    n_embd=384,
    max_iters=5000,
    batch_size=64,
)

# Medium config — trains in ~2 hrs on Colab, good quality
MEDIUM = GPTConfig(
    block_size=512,
    n_layer=8,
    n_head=8,
    n_embd=512,
    max_iters=10000,
    batch_size=32,
)
