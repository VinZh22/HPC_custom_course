#!/usr/bin/env python3
"""Lab 6 gate: Nsight Systems + torch.profiler on a real H200 transformer step.  PROVIDED."""
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
import torch

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(LAB))


def main():
    from common import bench as cb
    from profile_step import collect_top_kernels
    from train_step import build_workload, run_one_step

    model, opt, x, y = build_workload(batch=16, seq_len=512)
    for _ in range(2):
        run_one_step(model, opt, x, y)
    torch.cuda.synchronize()

    try:
        top = collect_top_kernels(model, opt, x, y, top_k=5)
    except NotImplementedError as e:
        print(f"profile_step.py not finished: {e}")
        print("FAIL")
        return 1

    print("Top-5 CUDA ops (torch.profiler, TinyGPT 6L BF16):")
    for i, row in enumerate(top, 1):
        print(f"  {i}. {row['name']:<42} {row['cuda_time_ms']:8.3f} ms  "
              f"calls={row['count']:<4} [{row['category']}]")

    # Run Nsight Systems CLI and verify trace + kernel summary
    nsys = shutil.which("nsys") or "/opt/nvidia/nsight-compute/2026.3.0/host/target-linux-x64/nsys"
    trace_prefix = LAB / "trace_step"
    cmd = [nsys, "profile", "-o", str(trace_prefix), "--stats=true",
           "--force-overwrite=true", sys.executable, str(LAB / "train_step.py")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    nsys_ok = (r.returncode == 0) and (LAB / "trace_step.nsys-rep").exists()
    has_kern_table = "cuda_gpu_kern_sum" in r.stdout or "Time (%)" in r.stdout

    summary = {
        "top_kernels": top,
        "nsys_returncode": r.returncode,
        "nsys_rep_exists": (LAB / "trace_step.nsys-rep").exists(),
        "context": {"machine": platform.node(), "gpu": torch.cuda.get_device_name(0)},
    }
    (LAB / "profile_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    cats = {row["category"] for row in top}
    oks = [
        cb.check("collected 5 GPU ops with positive CUDA time",
                 len(top) == 5 and all(row["cuda_time_ms"] > 0 for row in top)),
        cb.check("top-5 contains at least one GEMM/attention op",
                 "gemm" in cats, f"categories seen: {cats}"),
        cb.check("nsys profile generated trace_step.nsys-rep", nsys_ok, r.stderr[-400:]),
        cb.check("nsys printed GPU kernel summary", has_kern_table),
    ]
    return cb.finish(oks)


if __name__ == "__main__":
    sys.exit(main())
