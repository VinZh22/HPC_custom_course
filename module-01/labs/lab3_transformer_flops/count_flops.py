"""Lab 3 — count a transformer's FLOPs by hand.                Tier 1 skeleton.

Implement the TODO functions. The convention (used by every paper, every
"6ND" estimate, and PyTorch's profiler alike):

  - a matmul of [m x k] @ [k x n] costs 2·m·n·k FLOPs (one multiply + one add
    per term; the bias add and other O(m·n) terms are ignored);
  - ONLY matmuls are counted: softmax, LayerNorm, GELU, masking and residual
    adds are O(S·d) or O(S²) *elementwise* work — vanishingly small next to
    the O(S·d²) matmuls (and, revealingly, memory-bound: Module 3 makes you
    fuse them for exactly that reason);
  - embeddings are table lookups — 0 FLOPs;
  - backward: each forward matmul Y = X·W spawns TWO backward matmuls
    (dX = dY·Wᵀ and dW = Xᵀ·dY), so backward ≈ 2x forward.

All counts are for ONE forward pass over a whole [batch x seq_len] input of
the model in gpt.py (untied lm_head, learned positional embeddings).
bench.py checks your numbers against the PyTorch profiler's — measured, as
always.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class GPTConfig:
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    seq_len: int = 128
    batch: int = 4
    vocab: int = 4096


def n_matmul_params(cfg: GPTConfig) -> int:
    """PROVIDED: parameters that participate in matmuls (the "N" of 6ND) —
    per layer: q,k,v,out projections (4·d²) + MLP up/down (2·d·d_ff);
    plus the untied lm_head (d·vocab). Embeddings and biases excluded."""
    per_layer = 4 * cfg.d_model ** 2 + 2 * cfg.d_model * cfg.d_ff
    return cfg.n_layers * per_layer + cfg.d_model * cfg.vocab


def flops_attn_qkv(cfg: GPTConfig) -> float:
    """The three [B·S x d] @ [d x d] projections producing Q, K, V."""
    b = cfg.batch
    d = cfg.d_model
    s = cfg.seq_len
    return 6*b*s*d*d


def flops_attn_scores(cfg: GPTConfig) -> float:
    """Q @ Kᵀ: per head, [S x d/H] @ [d/H x S] — batch and heads multiply.
    (The causal mask discards half of it AFTER it is computed — this model,
    like any non-flash attention, pays for the full S x S matrix.)"""
    return cfg.n_heads * 2 * cfg.seq_len * (cfg.d_model // cfg.n_heads) * cfg.seq_len * cfg.batch


def flops_attn_av(cfg: GPTConfig) -> float:
    """attn @ V: per head, [S x S] @ [S x d/H]."""
    return 2 * cfg.seq_len**2 * cfg.d_model * cfg.batch


def flops_attn_out(cfg: GPTConfig) -> float:
    """The output projection [B·S x d] @ [d x d]."""
    b = cfg.batch
    d = cfg.d_model
    s = cfg.seq_len
    return 2*b*s*d*d


def flops_mlp(cfg: GPTConfig) -> float:
    """Up projection [B·S x d] @ [d x d_ff], then down [B·S x d_ff] @ [d_ff x d]."""
    b = cfg.batch
    d = cfg.d_model
    s = cfg.seq_len
    return 2 * b * s * d * cfg.d_ff + 2 * b * s * cfg.d_ff * d


def flops_block(cfg: GPTConfig) -> float:
    """One transformer block = attention (qkv + scores + av + out) + MLP."""
    return flops_attn_qkv(cfg) + flops_attn_scores(cfg) + flops_attn_av(cfg) + flops_attn_out(cfg) + flops_mlp(cfg)


def flops_lm_head(cfg: GPTConfig) -> float:
    """[B·S x d] @ [d x vocab]."""
    return 2 * cfg.batch * cfg.seq_len * cfg.d_model * cfg.vocab


def flops_forward(cfg: GPTConfig) -> float:
    """The whole model: n_layers blocks + lm_head (embeddings are lookups)."""
    return cfg.n_layers * flops_block(cfg) + flops_lm_head(cfg)


def flops_forward_backward(cfg: GPTConfig) -> float:
    """Forward + backward (see the convention in the module docstring)."""
    return 3 * flops_forward(cfg)


def flops_6nd(cfg: GPTConfig) -> float:
    """The famous estimate: training cost ≈ 6·N·D FLOPs, N = matmul params
    (use n_matmul_params), D = number of tokens processed (here: one batch).
    bench.py shows you how close it lands to your exact count."""
    return 6 * n_matmul_params(cfg) * cfg.batch * cfg.seq_len


def mfu(tokens_per_sec: float, cfg: GPTConfig, peak_flops_per_sec: float) -> float:
    """Model FLOPs Utilization: the fraction of the hardware's peak that your
    training throughput actually represents.
    (achieved training FLOP/s, from flops_forward_backward per token and the
    token rate) / (peak FLOP/s). Returns a fraction in [0, 1]-ish."""
    return ((flops_forward_backward(cfg)/(cfg.batch * cfg.seq_len)) * tokens_per_sec) / (peak_flops_per_sec)
