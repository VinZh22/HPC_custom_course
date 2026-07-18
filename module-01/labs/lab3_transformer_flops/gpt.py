"""gpt.py — a minimal GPT for FLOP accounting.                     PROVIDED.

Not a lab in building transformers (you have that background) — this exists so
the profiler has something trustworthy to measure. Two properties matter:

  - attention is written as EXPLICIT matmuls (q @ k^T, attn @ v), no fused
    scaled_dot_product_attention: the profiler can only count FLOPs for ops it
    has formulas for (mm/addmm/bmm), and a fused kernel would hide them;
  - every weight that multiplies activations is an nn.Linear, so your analytic
    counts in count_flops.py map 1:1 onto profiled ops.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from count_flops import GPTConfig


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        d, self.h = cfg.d_model, cfg.n_heads
        self.ln1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc_up = nn.Linear(d, cfg.d_ff)
        self.fc_down = nn.Linear(cfg.d_ff, d)

    def attend(self, x):
        b, s, d = x.shape
        hd = d // self.h

        def split(t):  # [B, S, D] -> [B, H, S, hd]
            return t.view(b, s, self.h, hd).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(hd)      # [B, H, S, S]
        mask = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        ctx = F.softmax(scores, dim=-1) @ v                   # [B, H, S, hd]
        return self.out_proj(ctx.transpose(1, 2).reshape(b, s, d))

    def forward(self, x):
        x = x + self.attend(self.ln1(x))
        return x + self.fc_down(F.gelu(self.fc_up(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)

    def forward(self, tokens):                                # [B, S] int64
        b, s = tokens.shape
        x = self.tok_emb(tokens) + self.pos_emb(torch.arange(s))
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))                     # [B, S, vocab]
