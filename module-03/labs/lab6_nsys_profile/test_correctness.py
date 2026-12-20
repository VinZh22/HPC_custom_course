"""Correctness tests for Module 3 Lab 6 (Nsight Systems & torch.profiler)."""
import sys
from pathlib import Path
import pytest

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))


def test_classify_kernel_compute_vs_memory():
    from profile_step import classify_kernel

    # Large 4096^3 BF16 GEMM: AI = 2*4096 / (3*2) ~ 1365 >> 206 -> compute
    n = 4096
    c = classify_kernel("bf16_gemm", 2 * n**3, 3 * n * n * 2, 2e-4)
    assert c["bound"] == "compute"
    assert c["ai"] > 1000.0
    assert c["achieved_tflops"] > 0

    # Elementwise GELU: ~8 FLOPs / 8 bytes = 1.0 << 206 -> memory
    m = classify_kernel("gelu_fwd", 8 * 1e6, 8 * 1e6, 1e-5)
    assert m["bound"] == "memory"
    assert m["ai"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        classify_kernel("bad", 10.0, 0.0, 1e-3)


def test_collect_top_kernels_schema():
    from profile_step import collect_top_kernels
    from train_step import build_workload, run_one_step
    import torch

    model, opt, x, y = build_workload(batch=4, seq_len=128)
    run_one_step(model, opt, x, y)
    torch.cuda.synchronize()

    top = collect_top_kernels(model, opt, x, y, top_k=5)
    assert isinstance(top, list) and len(top) == 5
    times = [row["cuda_time_ms"] for row in top]
    assert all(t > 0 for t in times)
    assert times == sorted(times, reverse=True)
    for row in top:
        assert set(row.keys()) >= {"name", "cuda_time_ms", "count", "category"}
        assert row["category"] in {"gemm", "memory_op"}
