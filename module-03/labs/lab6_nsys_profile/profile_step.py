"""Lab 6 — Profiling a Real PyTorch Training Step & Roofline Classification.  Tier 1.

Goal: profile one forward + backward + AdamW step of TinyGPT on our H200
using `torch.profiler` and `nsys`, extract the top-K CUDA kernels by total
GPU time, and classify kernels as compute-bound vs. memory-bound against
the H200 BF16 roofline (989 TFLOP/s dense, 4.8 TB/s HBM3e, ridge 206 FLOP/B).
"""
import torch
from torch.profiler import ProfilerActivity, profile

H200_BF16_TFLOPS = 989.0
H200_HBM3E_TBS = 4.8
H200_BF16_RIDGE = (H200_BF16_TFLOPS * 1e12) / (H200_HBM3E_TBS * 1e12)  # ~206.04 FLOP/B


# TODO 1 — Classify a kernel as "compute" or "memory" bound given its
# arithmetic intensity (flops / nbytes) compared against `ridge_ai`.
# Return a dict:
#   {"name": name, "ai": ai, "achieved_tflops": tflops,
#    "achieved_gbps": gbps, "bound": "compute" | "memory"}
# Raise ValueError if nbytes <= 0 or time_s <= 0.
def classify_kernel(
    name: str,
    flops: float,
    nbytes: float,
    time_s: float,
    ridge_ai: float = H200_BF16_RIDGE,
) -> dict:
    raise NotImplementedError("TODO 1: implement classify_kernel")


# TODO 2 — Profile one `run_one_step(model, opt, x, y)` using
# `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])`
# and return the top `top_k` GPU-active ops sorted by descending total CUDA time.
#
# Each entry in the returned list must be a dict:
#   {"name": str, "cuda_time_ms": float, "count": int, "category": "gemm" | "memory_op"}
#
# Heuristic for `category`: label as "gemm" if the op name contains any of
# ("gemm", "mm", "bmm", "linear", "matmul", "nvjet", "cutlass", "attention", "sdpa")
# case-insensitively; otherwise "memory_op".
def collect_top_kernels(model, opt, x, y, top_k: int = 5) -> list[dict]:
    raise NotImplementedError("TODO 2: implement collect_top_kernels")
