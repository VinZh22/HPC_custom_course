"""Correctness tests for Lab 3 (FLOPs accounting).

Two references: hand-computed values for a tiny config (checkable on paper),
and the PyTorch profiler on a small model (the trustworthy oracle).

Run from the repo root:  pytest module-01/labs/lab3_transformer_flops
"""
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))

import count_flops as cf  # noqa: E402

# Tiny enough to verify every number on paper:
TINY = cf.GPTConfig(n_layers=1, d_model=8, n_heads=2, d_ff=16,
                    seq_len=4, batch=1, vocab=32)


def test_tiny_components():
    assert cf.flops_attn_qkv(TINY) == pytest.approx(1536)     # 3·2·1·4·8·8
    assert cf.flops_attn_scores(TINY) == pytest.approx(256)   # 2·1·2·4·4·4
    assert cf.flops_attn_av(TINY) == pytest.approx(256)
    assert cf.flops_attn_out(TINY) == pytest.approx(512)      # 2·1·4·8·8
    assert cf.flops_mlp(TINY) == pytest.approx(2048)          # 2·(2·1·4·8·16)
    assert cf.flops_lm_head(TINY) == pytest.approx(2048)      # 2·1·4·8·32


def test_tiny_totals():
    assert cf.flops_block(TINY) == pytest.approx(4608)
    assert cf.flops_forward(TINY) == pytest.approx(6656)
    assert cf.flops_forward_backward(TINY) == pytest.approx(19968)


def test_composition_holds_on_default_config():
    cfg = cf.GPTConfig()
    parts = (cf.flops_attn_qkv(cfg) + cf.flops_attn_scores(cfg)
             + cf.flops_attn_av(cfg) + cf.flops_attn_out(cfg)
             + cf.flops_mlp(cfg))
    assert cf.flops_block(cfg) == pytest.approx(parts)
    assert cf.flops_forward(cfg) == pytest.approx(
        cfg.n_layers * cf.flops_block(cfg) + cf.flops_lm_head(cfg))
    assert cf.flops_forward_backward(cfg) == pytest.approx(
        3 * cf.flops_forward(cfg))


def test_6nd():
    # N = 768 matmul params, D = 4 tokens -> 6·768·4 = 18432
    assert cf.n_matmul_params(TINY) == 768  # provided — pins the convention
    assert cf.flops_6nd(TINY) == pytest.approx(18432)


def test_mfu():
    # 19968 FLOPs per fwd+bwd over 4 tokens = 4992 FLOPs/token; at 1000 tok/s
    # against a 4.992 MFLOP/s "peak", utilization is exactly 1.
    assert cf.mfu(1000, TINY, 4_992_000) == pytest.approx(1.0)
    assert cf.mfu(500, TINY, 4_992_000) == pytest.approx(0.5)
    # batch=3: total FLOPs triple AND tokens triple — FLOPs/token is unchanged,
    # so mfu must be too. Dividing by seq_len instead of batch*seq_len fails here.
    tiny_b3 = cf.GPTConfig(n_layers=1, d_model=8, n_heads=2, d_ff=16,
                           seq_len=4, batch=3, vocab=32)
    assert cf.mfu(1000, tiny_b3, 4_992_000) == pytest.approx(1.0)


def test_against_profiler():
    torch = pytest.importorskip("torch")
    from torch.profiler import ProfilerActivity, profile

    from gpt import GPT

    cfg = cf.GPTConfig(n_layers=2, d_model=64, n_heads=2, d_ff=128,
                       seq_len=32, batch=1, vocab=256)
    torch.manual_seed(0)
    model = GPT(cfg)
    tokens = torch.randint(cfg.vocab, (cfg.batch, cfg.seq_len))
    model(tokens)  # warm-up
    with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
        model(tokens)
    measured = sum(evt.flops or 0 for evt in prof.key_averages())
    assert measured == pytest.approx(cf.flops_forward(cfg), rel=0.02), \
        "your forward count disagrees with the profiler by more than 2%"
