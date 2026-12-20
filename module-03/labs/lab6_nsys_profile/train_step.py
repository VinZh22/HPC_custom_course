#!/usr/bin/env python3
"""Minimal 6-layer BF16 GPT-style transformer training step for Lab 6.  PROVIDED.

Run under Nsight Systems:
    nsys profile -o trace_step --stats=true --force-overwrite=true \
        python3 module-03/labs/lab6_nsys_profile/train_step.py
"""
import torch
import torch.nn as nn


class TinyGPT(nn.Module):
    def __init__(self, vocab=8192, d_model=1024, nhead=16, num_layers=6, seq_len=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx):
        B, S = idx.shape
        pos = torch.arange(S, device=idx.device).unsqueeze(0)
        h = self.tok(idx) + self.pos(pos)
        h = self.blocks(h)
        return self.head(self.ln_f(h))


def build_workload(batch=16, seq_len=512, vocab=8192, device="cuda"):
    torch.manual_seed(0)
    model = TinyGPT(vocab=vocab, seq_len=seq_len).to(device=device, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, vocab, (batch, seq_len), device=device)
    y = torch.randint(0, vocab, (batch, seq_len), device=device)
    return model, opt, x, y


def run_one_step(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    logits = model(x)
    loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    loss.backward()
    opt.step()
    return loss


def main():
    model, opt, x, y = build_workload()
    # Warm-up (allocates caches, cuBLAS workspaces, optimizer states)
    for _ in range(2):
        run_one_step(model, opt, x, y)
    torch.cuda.synchronize()

    # Timed region captured by nsys
    torch.cuda.nvtx.range_push("train_step_profiled")
    for _ in range(3):
        run_one_step(model, opt, x, y)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    print("train_step complete")


if __name__ == "__main__":
    main()
