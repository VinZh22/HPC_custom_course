"""Correctness tests for Module 3 Lab 5 (Triton fused Bias + GELU + LayerNorm)."""
import sys
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))


@pytest.mark.parametrize("d", [127, 768, 2048, 4096])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_fused_matches_torch(d, dtype):
    from fused_triton import fused_bias_gelu_ln

    torch.manual_seed(42)
    rows = 32
    x = torch.randn(rows, d, device="cuda", dtype=dtype)
    b = torch.randn(d, device="cuda", dtype=dtype)
    w = torch.randn(d, device="cuda", dtype=dtype) + 1.0
    bln = torch.randn(d, device="cuda", dtype=dtype)

    got = fused_bias_gelu_ln(x, b, w, bln, eps=1e-5)
    ref = F.layer_norm(
        F.gelu((x + b).float(), approximate="tanh"),
        (d,), w.float(), bln.float(), eps=1e-5,
    ).to(dtype)

    assert got.shape == ref.shape and got.dtype == dtype
    tol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(got, ref, rtol=tol[0], atol=tol[1])
