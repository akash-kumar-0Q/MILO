"""
MiniGPT — GPT language model built from scratch with PyTorch.

Architecture (same family as GPT-2 / GPT-3):
  Token Embedding + Positional Embedding
  → N × TransformerBlock (LayerNorm → Attention → LayerNorm → MLP)
  → Final LayerNorm → Linear head → logits → softmax → token probabilities
"""

import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from config import GPTConfig


# ─────────────────────────────────────────────────────────────────────────────
# Causal Self-Attention
# ─────────────────────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal mask so each token can only
    attend to itself and previous tokens (not future ones — same as GPT).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, \
            "n_embd must be divisible by n_head"

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        # Q, K, V projections — all in one matrix for efficiency
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: lower-triangular matrix of 1s
        # Shape: (1, 1, block_size, block_size) — broadcasts over batch & heads
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
                 .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape   # batch, sequence length, embedding dim

        # Compute Q, K, V
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Reshape into (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale          # (B, nh, T, T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        out = att @ v                                     # (B, nh, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble heads

        return self.resid_dropout(self.c_proj(out))


# ─────────────────────────────────────────────────────────────────────────────
# Feed-Forward Network (MLP)
# ─────────────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """
    Position-wise feed-forward network.
    Expands to 4× the embedding dimension, applies GELU, then projects back.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Transformer Block
# ─────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    One transformer block:  LayerNorm → Attention → residual
                         +  LayerNorm → MLP       → residual
    Pre-norm formulation (more stable than post-norm).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # attention with residual
        x = x + self.mlp(self.ln2(x))    # MLP with residual
        return x


# ─────────────────────────────────────────────────────────────────────────────
# GPT Model
# ─────────────────────────────────────────────────────────────────────────────

class GPT(nn.Module):
    """
    Full GPT language model.

    Usage:
        config = GPTConfig(vocab_size=65)
        model  = GPT(config)
        logits, loss = model(x, targets)   # training
        tokens = model.generate(prompt, max_new_tokens=200)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),   # token embeddings
            wpe  = nn.Embedding(config.block_size, config.n_embd),   # position embeddings
            drop = nn.Dropout(config.dropout),
            h    = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),                      # final layer norm
        ))

        # Language model head — projects embeddings → vocab logits
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share token embedding & output weights (GPT-2 trick)
        self.transformer.wte.weight = self.lm_head.weight

        # Initialise weights
        self.apply(self._init_weights)
        # Scale residual projections (GPT-2 paper, §2.3)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        idx     : (B, T)  — token indices
        targets : (B, T)  — next-token targets for computing loss
        returns : logits (B, T, vocab_size), loss (scalar or None)
        """
        B, T = idx.shape
        assert T <= self.config.block_size, \
            f"Sequence length {T} exceeds block_size {self.config.block_size}"

        device = idx.device
        pos = torch.arange(0, T, dtype=torch.long, device=device)  # (T,)

        tok_emb = self.transformer.wte(idx)   # (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)   # (T, n_embd)  — broadcasts over B
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)              # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = None,
    ) -> torch.Tensor:
        """
        Autoregressively generate tokens after the given prompt.

        idx             : (B, T) — prompt token indices
        max_new_tokens  : how many new tokens to generate
        temperature     : 1.0 = neutral, <1 = focused, >1 = creative
        top_k           : if set, sample only from the top-k tokens
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size if needed
            idx_cond = idx[:, -self.config.block_size:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # last token's logits

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, next_token], dim=1)             # (B, T+1)

        return idx

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str, config: GPTConfig):
        torch.save({"model_state": self.state_dict(), "config": config}, path)
        print(f"Model saved → {path}")

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> tuple["GPT", GPTConfig]:
        # Only load trusted checkpoints created by this project.
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = checkpoint["config"]
        model  = cls(config)
        model.load_state_dict(checkpoint["model_state"])
        model.to(device)
        model.eval()
        return model, config
