from __future__ import annotations

import tensorforge as tf
from tensorforge import Tensor, nn


class TransformerBlock(nn.Module):
    """Pre-norm block: x + attn(ln(x)), then x + mlp(ln(x))."""

    def __init__(self, n_embd: int, n_head: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiHeadAttention(n_embd, n_head, causal=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.fc1 = nn.Linear(n_embd, 4 * n_embd)
        self.fc2 = nn.Linear(4 * n_embd, n_embd)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.fc2(tf.gelu(self.fc1(self.ln2(x))))


class MiniGPT(nn.Module):
    """Character-level decoder-only Transformer."""

    def __init__(self, vocab_size: int, block_size: int, n_layer: int = 4, n_head: int = 4, n_embd: int = 128) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd, std=0.02)
        self.pos = nn.Embedding(block_size, n_embd, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, ids: Tensor) -> Tensor:
        _, time = ids.shape
        if time > self.block_size:
            raise ValueError(f"sequence length {time} exceeds block_size {self.block_size}")
        h = self.tok(ids) + self.pos(tf.arange(time))
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln_f(h))

    def generate(self, ids: Tensor, max_new_tokens: int, temperature: float = 1.0) -> Tensor:
        """Autoregressively samples `max_new_tokens` ids after the int32 prompt [B, T]."""
        with tf.no_grad():
            for _ in range(max_new_tokens):
                context = ids[:, -self.block_size:]
                logits = self(context)[:, -1]
                probs = tf.softmax(logits * (1.0 / temperature), -1)
                ids = tf.cat([ids, tf.multinomial(probs).reshape([-1, 1])], 1)
        return ids
