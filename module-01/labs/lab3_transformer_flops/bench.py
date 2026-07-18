#!/usr/bin/env python3
"""Lab 3 gate: your hand count vs the PyTorch profiler.            PROVIDED.

Profiles one forward and one forward+backward of the gpt.py model on CPU with
`with_flops=True` (the profiler knows the 2·m·n·k formula for mm/addmm/bmm —
the same convention you were told to use) and compares to count_flops.py.

PASS requires ALL of:
  - measured_fwd / analytic_fwd       within [0.98, 1.02]   (matmuls are exact;
                                       a miss means a term is missing or double-counted)
  - measured_fwd_bwd / analytic       within [0.93, 1.07]   (backward really is
                                       2x forward — measured, not folklore)
  - sixnd_vs_exact                    within [0.80, 1.20]   (6ND is an estimate;
                                       it should land near, not on, the exact count)

This lab's target is agreement, not speed (stated deviation, module README).
Runtime: a few seconds, CPU only.
"""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

import count_flops as cf  # noqa: E402
from gpt import GPT  # noqa: E402

FWD_WINDOW = (0.98, 1.02)
FWD_BWD_WINDOW = (0.93, 1.07)
SIXND_WINDOW = (0.80, 1.20)


def die(msg):
    print(msg)
    print("FAIL")
    sys.exit(1)


def profiled_flops(fn):
    with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
        fn()
    return sum(evt.flops or 0 for evt in prof.key_averages())


def main():
    torch.manual_seed(0)
    cfg = cf.GPTConfig()
    model = GPT(cfg)
    tokens = torch.randint(cfg.vocab, (cfg.batch, cfg.seq_len))

    model(tokens)  # warm-up, outside the profiler

    measured_fwd = profiled_flops(lambda: model(tokens))

    def fwd_bwd():
        model.zero_grad(set_to_none=True)
        model(tokens).sum().backward()

    fwd_bwd()  # warm-up (builds autograd graph paths once)
    measured_total = profiled_flops(fwd_bwd)

    print(f"config: L={cfg.n_layers} d={cfg.d_model} H={cfg.n_heads} "
          f"ff={cfg.d_ff} S={cfg.seq_len} B={cfg.batch} V={cfg.vocab}")
    print(f"qkv={cf.flops_attn_qkv(cfg):.4g} "
          f"scores={cf.flops_attn_scores(cfg):.4g} "
          f"av={cf.flops_attn_av(cfg):.4g} "
          f"out={cf.flops_attn_out(cfg):.4g} "
          f"mlp={cf.flops_mlp(cfg):.4g}")
    print(f"block={cf.flops_block(cfg):.4g} lm_head={cf.flops_lm_head(cfg):.4g}")

    analytic_fwd = cf.flops_forward(cfg)
    analytic_total = cf.flops_forward_backward(cfg)
    sixnd = cf.flops_6nd(cfg)
    r_fwd = measured_fwd / analytic_fwd
    r_total = measured_total / analytic_total
    r_6nd = sixnd / analytic_total

    print(f"analytic_fwd={analytic_fwd:.6g} measured_fwd={measured_fwd:.6g} "
          f"ratio_fwd={r_fwd:.4f}")
    print(f"analytic_fwd_bwd={analytic_total:.6g} "
          f"measured_fwd_bwd={measured_total:.6g} ratio_fwd_bwd={r_total:.4f}")
    print(f"sixnd={sixnd:.6g} sixnd_vs_exact={r_6nd:.4f}")

    # An H200 datasheet number from the cluster report (§2: 989 TFLOP/s bf16
    # DENSE — not the 2x "with sparsity" headline): what MFU would 100k
    # tokens/s of THIS model's training be on one H200?
    print(f"mfu_100k_tok_s_h200={cf.mfu(100_000, cfg, 989e12):.6f}")

    if not FWD_WINDOW[0] <= r_fwd <= FWD_WINDOW[1]:
        die(f"forward: measured/analytic = {r_fwd:.4f}, outside {FWD_WINDOW}. "
            "Matmul counting is exact — a term is missing, doubled, or has "
            "the wrong shape.")
    if not FWD_BWD_WINDOW[0] <= r_total <= FWD_BWD_WINDOW[1]:
        die(f"fwd+bwd: measured/analytic = {r_total:.4f}, outside "
            f"{FWD_BWD_WINDOW}. Recheck the backward convention (module "
            "docstring in count_flops.py).")
    if not SIXND_WINDOW[0] <= r_6nd <= SIXND_WINDOW[1]:
        die(f"6ND lands at {r_6nd:.2f}x the exact count, outside {SIXND_WINDOW} "
            "— N or D is off (N = matmul params, D = tokens in one batch).")

    print("PASS")
    sys.exit(0)


if __name__ == "__main__":
    main()
