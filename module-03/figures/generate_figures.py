#!/usr/bin/env python3
"""
Generate 9 publication-grade vector SVG figures for Module 3:
GPU Architecture & CUDA Programming (calibrated to NVIDIA H200 SXM, sm_90).

Pure Python standard library only (zero external dependencies).
"""

from __future__ import annotations
import math
from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent

# Cohesive graduate-textbook color palette (matches module-02.typ & module-03.typ)
NAVY = "#1B365D"
NAVY_DARK = "#102340"
NAVY_LIGHT = "#EBF0F7"
TEAL = "#0F766E"
TEAL_LIGHT = "#E6F4F1"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
AMBER = "#B45309"
AMBER_LIGHT = "#FEF3C7"
RED = "#B91C1C"
RED_LIGHT = "#FEE2E2"
PURPLE = "#6D28D9"
PURPLE_LIGHT = "#EDE9FE"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"
BG_SOFT = "#F8FAFC"
WHITE = "#FFFFFF"
GREEN = "#15803D"
GREEN_LIGHT = "#DCFCE7"

FONT_SANS = "DejaVu Sans, Helvetica, Arial, sans-serif"
FONT_MONO = "DejaVu Sans Mono, Courier New, monospace"


def svg_header(w: float, h: float) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <marker id="arrow-navy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{NAVY}"/>
    </marker>
    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{TEAL}"/>
    </marker>
    <marker id="arrow-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{RED}"/>
    </marker>
    <marker id="arrow-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{AMBER}"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{BLUE}"/>
    </marker>
    <marker id="arrow-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{SLATE}"/>
    </marker>
    <pattern id="hatch-red" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="6" stroke="{RED}" stroke-width="1.2" stroke-opacity="0.35"/>
    </pattern>
    <pattern id="hatch-amber" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="6" stroke="{AMBER}" stroke-width="1.2" stroke-opacity="0.35"/>
    </pattern>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="{WHITE}"/>
'''


def txt(x: float, y: float, s: str, size: float = 10, fill: str = SLATE,
        weight: str = "normal", anchor: str = "start", font: str = FONT_SANS) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>\n')


def rect(x: float, y: float, w: float, h: float, fill: str = WHITE,
         stroke: str = BORDER, sw: float = 1.0, rx: float = 4, dash: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>\n')


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = SLATE,
         sw: float = 1.2, dash: str = "", marker_end: str = "", marker_start: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    me = f' marker-end="url(#{marker_end})"' if marker_end else ""
    ms = f' marker-start="url(#{marker_start})"' if marker_start else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}{ms}{me}/>\n')


# ---------------------------------------------------------------------------
# Figure 1: CPU vs GPU Silicon Philosophy & Warp Latency-Hiding Timeline
# ---------------------------------------------------------------------------
def gen_fig01() -> str:
    w, h = 760, 415
    out = [svg_header(w, h)]

    # Panel A: Silicon die comparison (Xeon 8558 vs H200 SXM)
    out.append(rect(12, 10, 344, 395, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. Silicon Budget: Latency vs. Throughput", size=10.8, fill=NAVY, weight="bold"))

    # CPU box
    out.append(rect(24, 42, 320, 152, fill=WHITE, stroke=NAVY, sw=1.1, rx=5))
    out.append(txt(34, 58, "CPU Core (Xeon 8558: 128 cores, 260 MiB L3)", size=8.6, fill=NAVY, weight="bold"))
    # Control + Branch + OoO
    out.append(rect(34, 68, 124, 50, fill=AMBER_LIGHT, stroke=AMBER, sw=1.0, rx=3))
    out.append(txt(96, 89, "Control / OoO / Branch", size=8, fill=AMBER, weight="bold", anchor="middle"))
    out.append(txt(96, 103, "Speculation & ROB", size=7.3, fill=SLATE, anchor="middle"))
    # ALUs
    for c in range(2):
        out.append(rect(166 + c * 42, 68, 36, 22, fill=TEAL, stroke=NAVY_DARK, sw=0.8, rx=2))
        out.append(txt(184 + c * 42, 82, "FMA", size=7.5, fill=WHITE, weight="bold", anchor="middle"))
        out.append(rect(166 + c * 42, 96, 36, 22, fill=TEAL_LIGHT, stroke=TEAL, sw=0.8, rx=2))
        out.append(txt(184 + c * 42, 110, "ALU", size=7.5, fill=TEAL, weight="bold", anchor="middle"))
    # Large Caches
    out.append(rect(252, 68, 82, 50, fill=BLUE_LIGHT, stroke=BLUE, sw=1.0, rx=3))
    out.append(txt(293, 89, "Large L1/L2", size=8, fill=BLUE, weight="bold", anchor="middle"))
    out.append(txt(293, 103, "+ 260 MiB L3", size=7.3, fill=SLATE, anchor="middle"))
    out.append(rect(34, 126, 300, 26, fill=NAVY_LIGHT, stroke=NAVY, sw=0.9, rx=3))
    out.append(txt(184, 143, "DRAM: 503 GiB  |  72.6 GB/s STREAM Triad", size=8, fill=NAVY, weight="bold", anchor="middle"))
    out.append(txt(184, 174, "Goal: minimize single-thread latency via giant caches & OoO", size=7.7, fill=MUTED, anchor="middle"))

    # GPU SM box
    out.append(rect(24, 206, 320, 188, fill=WHITE, stroke=TEAL, sw=1.2, rx=5))
    out.append(txt(34, 222, "GPU SM (H200 SXM: 132 SMs, 270k resident threads)", size=8.6, fill=TEAL, weight="bold"))
    # 4 warp schedulers (sub-partitions)
    for sp in range(4):
        sx = 34 + sp * 76
        out.append(rect(sx, 232, 70, 92, fill=TEAL_LIGHT, stroke=TEAL, sw=0.9, rx=3))
        out.append(rect(sx + 4, 236, 62, 14, fill=AMBER_LIGHT, stroke=AMBER, sw=0.7, rx=2))
        out.append(txt(sx + 35, 246, f"Warp Sch {sp}", size=6.6, fill=AMBER, weight="bold", anchor="middle"))
        out.append(rect(sx + 4, 253, 62, 16, fill=BLUE_LIGHT, stroke=BLUE, sw=0.7, rx=2))
        out.append(txt(sx + 35, 264, "16K Regs", size=6.8, fill=BLUE, weight="bold", anchor="middle"))
        # 4x2 grid of execution lanes + Tensor core
        for r in range(2):
            for c in range(4):
                out.append(rect(sx + 5 + c * 15.5, 273 + r * 11, 13.5, 9, fill=TEAL, stroke=WHITE, sw=0.4, rx=1))
        out.append(rect(sx + 4, 298, 62, 20, fill=PURPLE, stroke=NAVY_DARK, sw=0.7, rx=2))
        out.append(txt(sx + 35, 311, "Tensor Core", size=6.8, fill=WHITE, weight="bold", anchor="middle"))
    # Shared memory / L1 + L2 + HBM3e
    out.append(rect(34, 330, 300, 22, fill=GREEN_LIGHT, stroke=GREEN, sw=0.9, rx=3))
    out.append(txt(184, 344, "228 KiB Shared Memory / L1 per SM  |  60 MiB Shared L2", size=7.6, fill=GREEN, weight="bold", anchor="middle"))
    out.append(rect(34, 357, 300, 22, fill=NAVY, stroke=NAVY_DARK, sw=0.9, rx=3))
    out.append(txt(184, 371, "HBM3e: 141 GiB  |  4,800 GB/s (66x CPU socket BW)", size=7.8, fill=WHITE, weight="bold", anchor="middle"))

    # Panel B: Zero-overhead warp latency hiding timeline
    out.append(rect(368, 10, 380, 395, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(380, 30, "B. Latency Hiding via Oversubscribed Warps", size=10.8, fill=NAVY, weight="bold"))
    out.append(txt(380, 44, "Every resident warp keeps its own registers -> 0-cycle switch", size=8.2, fill=MUTED))

    # Top timeline: Low occupancy (1 warp -> huge stall!)
    out.append(txt(380, 70, "Low Occupancy (1 active warp): stalled on ~400-cycle HBM load", size=8.4, fill=RED, weight="bold"))
    tx0, tw = 428, 306
    out.append(txt(tx0 - 6, 94, "W0", size=8, fill=SLATE, anchor="end", font=FONT_MONO))
    out.append(rect(tx0, 82, 42, 18, fill=TEAL, stroke=WHITE, sw=0.6, rx=2))
    out.append(txt(tx0 + 21, 94, "LDG", size=7.2, fill=WHITE, weight="bold", anchor="middle"))
    out.append(rect(tx0 + 44, 82, 210, 18, fill="url(#hatch-red)", stroke=RED, sw=0.8, rx=2))
    out.append(txt(tx0 + 149, 94, "Stalled waiting on HBM3e (~400 cycles)", size=7.4, fill=RED, weight="bold", anchor="middle"))
    out.append(rect(tx0 + 256, 82, 46, 18, fill=BLUE, stroke=WHITE, sw=0.6, rx=2))
    out.append(txt(tx0 + 279, 94, "FMA", size=7.2, fill=WHITE, weight="bold", anchor="middle"))

    # Bottom timeline: High occupancy (6 resident warps interleaved -> 100% issue!)
    out.append(txt(380, 132, "High Occupancy (many resident warps): zero-cycle warp switch", size=8.4, fill=GREEN, weight="bold"))
    warps = ["W0", "W1", "W2", "W3", "W4", "W5"]
    for idx, wlab in enumerate(warps):
        wy = 144 + idx * 28
        out.append(txt(tx0 - 6, wy + 12, wlab, size=8, fill=SLATE, anchor="end", font=FONT_MONO))
        x_start = tx0 + idx * 34
        # Issue load
        out.append(rect(x_start, wy, 30, 18, fill=TEAL, stroke=WHITE, sw=0.5, rx=2))
        out.append(txt(x_start + 15, wy + 12, "LDG", size=6.8, fill=WHITE, weight="bold", anchor="middle"))
        # Waiting while other warps execute
        wait_w = 110
        if x_start + 32 + wait_w < tx0 + tw:
            out.append(rect(x_start + 32, wy + 3, wait_w, 12, fill="#F1F5F9", stroke=BORDER, sw=0.6, rx=2, dash="2,2"))
            out.append(txt(x_start + 32 + wait_w / 2, wy + 11.5, "HBM in flight", size=6.5, fill=MUTED, anchor="middle"))
            # Compute once data returns
            comp_x = x_start + 32 + wait_w + 2
            comp_w = min(32, tx0 + tw - comp_x)
            if comp_w >= 18:
                out.append(rect(comp_x, wy, comp_w, 18, fill=BLUE, stroke=WHITE, sw=0.5, rx=2))
                out.append(txt(comp_x + comp_w / 2, wy + 12, "FMA", size=6.8, fill=WHITE, weight="bold", anchor="middle"))

    # SM Issue Pipe summary bar
    sy = 320
    out.append(txt(tx0 - 6, sy + 13, "SM", size=8.2, fill=NAVY, weight="bold", anchor="end"))
    for k in range(9):
        col = TEAL if k < 6 else BLUE
        out.append(rect(tx0 + k * 34, sy, 32, 20, fill=col, stroke=WHITE, sw=0.6, rx=2))
        out.append(txt(tx0 + k * 34 + 16, sy + 13, f"W{k%6}", size=7.2, fill=WHITE, weight="bold", anchor="middle"))
    out.append(line(tx0, 352, tx0 + tw, 352, stroke=SLATE, sw=1.0, marker_end="arrow-slate"))
    out.append(txt(tx0 + tw / 2, 366, "Clock cycles (SM issue pipeline stays 100% busy)", size=8, fill=NAVY, weight="bold", anchor="middle"))

    # Little's Law box
    out.append(rect(380, 374, 356, 22, fill=NAVY_LIGHT, stroke=NAVY, sw=0.8, rx=3))
    out.append(txt(558, 388, "Little's Law on H200: 4.8 TB/s x ~250 ns => >= 1.2 MB in flight!", size=7.8, fill=NAVY, weight="bold", anchor="middle"))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 2: CUDA Execution Hierarchy & Grid-Stride Loop Mapping
# ---------------------------------------------------------------------------
def gen_fig02() -> str:
    w, h = 760, 370
    out = [svg_header(w, h)]

    # Left panel: Grid -> Block -> Warp -> Thread
    out.append(rect(12, 10, 420, 350, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. CUDA Thread Hierarchy (Mapped to H200 SMs)", size=10.8, fill=NAVY, weight="bold"))

    # Grid box
    out.append(rect(24, 44, 166, 178, fill=WHITE, stroke=NAVY, sw=1.2, rx=5))
    out.append(txt(107, 60, "Grid (gridDim.x x gridDim.y)", size=8.2, fill=NAVY, weight="bold", anchor="middle"))
    for r in range(3):
        for c in range(3):
            bx, by = 34 + c * 50, 70 + r * 46
            hi = (r == 1 and c == 1)
            out.append(rect(bx, by, 44, 38, fill=TEAL if hi else NAVY_LIGHT, stroke=NAVY_DARK if hi else NAVY, sw=1.1 if hi else 0.7, rx=3))
            out.append(txt(bx + 22, by + 16, "Block", size=7.2, fill=WHITE if hi else NAVY, weight="bold", anchor="middle"))
            out.append(txt(bx + 22, by + 29, f"({c},{r})", size=7, fill=TEAL_LIGHT if hi else SLATE, anchor="middle", font=FONT_MONO))

    # Zoom arrow Grid Block(1,1) -> Block detail
    out.append(line(190, 134, 224, 134, stroke=TEAL, sw=1.8, marker_end="arrow-teal"))

    # Block box (resident on 1 SM)
    out.append(rect(228, 44, 192, 178, fill=WHITE, stroke=TEAL, sw=1.2, rx=5))
    out.append(txt(324, 60, "Block (1,1) -> Assigned to 1 SM", size=8.2, fill=TEAL, weight="bold", anchor="middle"))
    out.append(txt(324, 73, "Shared mem + __syncthreads()", size=7.4, fill=MUTED, anchor="middle"))
    for w_idx in range(4):
        wy = 84 + w_idx * 32
        out.append(rect(238, wy, 172, 24, fill=TEAL_LIGHT if w_idx == 0 else BLUE_LIGHT, stroke=TEAL if w_idx == 0 else BLUE, sw=0.9, rx=3))
        out.append(txt(246, wy + 15, f"Warp {w_idx}:", size=7.4, fill=NAVY_DARK, weight="bold"))
        for lane in range(8):
            out.append(rect(290 + lane * 14, wy + 5, 11.5, 14, fill=TEAL if w_idx == 0 else BLUE, stroke=WHITE, sw=0.4, rx=1.5))
        out.append(txt(406, wy + 15, "32T", size=6.8, fill=SLATE, anchor="end", font=FONT_MONO))

    # Bottom hardware mapping summary strip
    out.append(rect(24, 234, 396, 114, fill=WHITE, stroke=BORDER, sw=1.0, rx=5))
    out.append(txt(36, 252, "Execution & Synchronization Boundaries", size=8.8, fill=NAVY, weight="bold"))
    rows = [
        ("Thread", "Private registers (fast) + local mem spill (slow)", BLUE),
        ("Warp (32T)", "SIMT lockstep; branch divergence serializes paths", TEAL),
        ("Block (<=1024T)", "Co-resident on 1 SM; shares 228 KiB SRAM & barrier", GREEN),
        ("Grid", "Scheduled across 132 SMs in ANY order (independent)", AMBER),
    ]
    for idx, (k, desc, col) in enumerate(rows):
        ry = 270 + idx * 19
        out.append(rect(36, ry - 10, 88, 15, fill=NAVY_LIGHT, stroke=col, sw=0.8, rx=2))
        out.append(txt(80, ry + 1, k, size=7.4, fill=col, weight="bold", anchor="middle"))
        out.append(txt(132, ry + 1, desc, size=7.8, fill=SLATE))

    # Right panel: Grid-Stride Loop & Bounds Guard
    out.append(rect(444, 10, 304, 350, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(456, 30, "B. Grid-Stride Loop & Thread Indexing", size=10.8, fill=NAVY, weight="bold"))
    out.append(txt(456, 44, "Decouples logical N from physical grid size", size=8.2, fill=MUTED))

    # Formula box
    out.append(rect(456, 56, 280, 56, fill=NAVY, stroke=NAVY_DARK, sw=1.0, rx=4))
    out.append(txt(466, 73, "int idx    = blockIdx.x * blockDim.x + threadIdx.x;", size=7.4, fill=TEAL_LIGHT, font=FONT_MONO))
    out.append(txt(466, 88, "int stride = gridDim.x  * blockDim.x;", size=7.4, fill=TEAL_LIGHT, font=FONT_MONO))
    out.append(txt(466, 103, "for (int i = idx; i < n; i += stride) C[i] = ...", size=7.4, fill="#FDE68A", font=FONT_MONO))

    # Array passes visualization (3 passes of stride=8 over N=21 elements)
    out.append(txt(456, 134, "Array C[0..N-1] covered in contiguous coalesced passes:", size=8, fill=NAVY, weight="bold"))
    colors_t = [BLUE, TEAL, GREEN, AMBER]
    for p_idx in range(3):
        py = 148 + p_idx * 48
        out.append(txt(456, py + 12, f"Pass {p_idx}:", size=7.8, fill=NAVY, weight="bold"))
        for j in range(8):
            ex = 502 + j * 29
            elem = p_idx * 8 + j
            oob = elem >= 21
            fill = "#E2E8F0" if oob else colors_t[(j // 2) % 4]
            out.append(rect(ex, py, 26, 20, fill=fill, stroke=WHITE, sw=0.6, rx=2))
            out.append(txt(ex + 13, py + 13, "OOB" if oob else str(elem), size=7, fill=MUTED if oob else WHITE, weight="bold", anchor="middle", font=FONT_MONO))
            if not oob:
                out.append(txt(ex + 13, py + 31, f"T{j}", size=6.8, fill=SLATE, anchor="middle", font=FONT_MONO))

    # Why grid-stride wins box
    out.append(rect(456, 294, 280, 54, fill=TEAL_LIGHT, stroke=TEAL, sw=1.0, rx=4))
    out.append(txt(466, 309, "Why every production kernel uses grid-stride:", size=8, fill=TEAL, weight="bold"))
    out.append(txt(466, 323, "1. Handles arbitrary N without overflow or launch limits.", size=7.5, fill=SLATE))
    out.append(txt(466, 336, "2. Adjacent threads touch adjacent addresses (coalesced).", size=7.5, fill=SLATE))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 3: Global Memory Coalescing & Shared Memory 32-Bank Conflicts
# ---------------------------------------------------------------------------
def gen_fig03() -> str:
    w, h = 760, 415
    out = [svg_header(w, h)]

    # Panel A: Global Memory Coalescing (128B cache line = 32 fp32)
    out.append(rect(12, 10, 362, 395, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. Global Memory Coalescing (128 B Cache Lines)", size=10.6, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "A 32-thread warp issues memory requests together", size=8.2, fill=MUTED))

    # Good: Coalesced (stride-1)
    out.append(rect(24, 58, 338, 150, fill=WHITE, stroke=GREEN, sw=1.1, rx=5))
    out.append(txt(34, 74, "1. Coalesced (row-major A[row * N + col]): 1 Transaction", size=8.5, fill=GREEN, weight="bold"))
    # Threads T0..T7
    for i in range(8):
        tx = 42 + i * 38
        out.append(rect(tx, 84, 30, 18, fill=GREEN_LIGHT, stroke=GREEN, sw=0.8, rx=2))
        out.append(txt(tx + 15, 96, f"T{i}", size=7.5, fill=GREEN, weight="bold", anchor="middle", font=FONT_MONO))
        out.append(line(tx + 15, 102, tx + 15, 132, stroke=GREEN, sw=1.2, marker_end="arrow-teal"))
    # One 128B cache line
    out.append(rect(38, 136, 310, 28, fill=GREEN, stroke=NAVY_DARK, sw=1.0, rx=3))
    out.append(txt(193, 154, "Single 128-Byte Cache Line (100% bus utilization)", size=8.2, fill=WHITE, weight="bold", anchor="middle"))
    out.append(txt(193, 182, "32 fp32 words fetched in 1 coalesced burst -> near 4.8 TB/s", size=7.6, fill=SLATE, anchor="middle"))
    out.append(txt(193, 196, "(Adjacent threadIdx.x maps to adjacent memory addresses)", size=7.4, fill=MUTED, anchor="middle"))

    # Bad: Strided / Column-walk (stride-N)
    out.append(rect(24, 220, 338, 172, fill=WHITE, stroke=RED, sw=1.1, rx=5))
    out.append(txt(34, 236, "2. Uncoalesced (stride-N column walk): 32 Transactions!", size=8.5, fill=RED, weight="bold"))
    for i in range(4):
        tx = 46 + i * 76
        out.append(rect(tx, 246, 32, 18, fill=RED_LIGHT, stroke=RED, sw=0.8, rx=2))
        out.append(txt(tx + 16, 258, f"T{i}", size=7.5, fill=RED, weight="bold", anchor="middle", font=FONT_MONO))
        out.append(line(tx + 16, 264, tx + 16, 294, stroke=RED, sw=1.2, marker_end="arrow-red"))
        # Separate 128B line where only 4B used!
        out.append(rect(tx - 10, 298, 64, 26, fill="#F1F5F9", stroke=RED, sw=0.9, rx=2))
        out.append(rect(tx - 10, 298, 12, 26, fill=RED, stroke=RED, sw=0.8, rx=1))
        out.append(txt(tx + 28, 314, "wasted", size=6.8, fill=MUTED, anchor="middle"))
        out.append(txt(tx + 22, 337, f"Line {i}", size=7, fill=RED, anchor="middle"))
    out.append(txt(193, 362, "32 separate 32B sectors fetched; 87.5%-97% of bytes discarded!", size=7.6, fill=RED, weight="bold", anchor="middle"))
    out.append(txt(193, 378, "Effective bandwidth collapses ~8x-16x below HBM3e peak.", size=7.5, fill=SLATE, anchor="middle"))

    # Panel B: Shared Memory 32-Way Bank Conflicts vs +1 Padding
    out.append(rect(386, 10, 362, 395, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(398, 30, "B. Shared Memory: 32 Banks (4 B Wide) & Padding", size=10.6, fill=NAVY, weight="bold"))
    out.append(txt(398, 44, "bank(addr) = (addr / 4) mod 32  (for fp32 arrays)", size=8.2, fill=TEAL, font=FONT_MONO))

    # Conflict layout: __shared__ float tile[32][32]
    out.append(rect(398, 58, 338, 150, fill=WHITE, stroke=RED, sw=1.1, rx=5))
    out.append(txt(408, 74, "1. tile[32][32] Column Read: 32-Way Bank Conflict!", size=8.5, fill=RED, weight="bold"))
    gx, gy = 412, 84
    cw, ch = 44, 18
    for r in range(4):
        for c in range(7):
            is_b0 = (c == 0)
            fill = RED if is_b0 else "#F1F5F9"
            tc = WHITE if is_b0 else SLATE
            out.append(rect(gx + c * cw, gy + r * ch, cw - 2, ch - 2, fill=fill, stroke=RED if is_b0 else BORDER, sw=0.8, rx=2))
            lab = f"B{c}" if c < 6 else "B31"
            out.append(txt(gx + c * cw + cw / 2 - 1, gy + r * ch + 11.5, lab, size=7.2, fill=tc, weight="bold" if is_b0 else "normal", anchor="middle", font=FONT_MONO))
    out.append(txt(567, 174, "Column 0 puts ALL 32 rows into Bank 0 -> serialized 32x!", size=7.7, fill=RED, weight="bold", anchor="middle"))
    out.append(txt(567, 192, "Threads T0..T31 wait in line for the same SRAM port.", size=7.5, fill=SLATE, anchor="middle"))

    # Fixed layout: __shared__ float tile[32][33]
    out.append(rect(398, 220, 338, 172, fill=WHITE, stroke=GREEN, sw=1.1, rx=5))
    out.append(txt(408, 236, "2. Padded tile[32][33]: Conflict-Free (1 Cycle)!", size=8.5, fill=GREEN, weight="bold"))
    gy2 = 248
    for r in range(4):
        for c in range(7):
            bank = (r * 33 + c) % 32
            is_col0 = (c == 0)
            fill = GREEN if is_col0 else "#F1F5F9"
            tc = WHITE if is_col0 else SLATE
            out.append(rect(gx + c * cw, gy2 + r * ch, cw - 2, ch - 2, fill=fill, stroke=GREEN if is_col0 else BORDER, sw=0.8, rx=2))
            lab = f"B{bank}" if c < 6 else "pad"
            out.append(txt(gx + c * cw + cw / 2 - 1, gy2 + r * ch + 11.5, lab, size=7.2, fill=tc, weight="bold" if is_col0 else "normal", anchor="middle", font=FONT_MONO))
    out.append(txt(567, 340, "Stride 33 === 1 (mod 32) -> Col 0 hits Banks 0, 1, 2, ..., 31!", size=7.7, fill=GREEN, weight="bold", anchor="middle"))
    out.append(txt(567, 356, "Every thread in the warp reads a distinct bank in parallel.", size=7.5, fill=SLATE, anchor="middle"))
    out.append(txt(567, 374, "Cost: 1 extra float/row (+3% SRAM) for up to 32x speedup.", size=7.4, fill=TEAL, weight="bold", anchor="middle"))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 4: Shared-Memory Tiled Matmul & H200 Multi-Precision Roofline
# ---------------------------------------------------------------------------
def gen_fig04() -> str:
    w, h = 760, 415
    out = [svg_header(w, h)]

    # Left panel: Tiled Matmul in Shared Memory
    out.append(rect(12, 10, 318, 395, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. Shared-Memory Tiled GEMM (T x T)", size=10.5, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "Each element loaded once from HBM, reused T times", size=8, fill=MUTED))

    # Matrix A (left) with row strip of tiles
    out.append(txt(68, 68, "A (M x K)", size=8.2, fill=NAVY, weight="bold", anchor="middle"))
    out.append(rect(28, 76, 80, 80, fill=WHITE, stroke=NAVY, sw=1.1, rx=2))
    out.append(rect(28, 104, 80, 20, fill=BLUE_LIGHT, stroke=BLUE, sw=0.8, rx=1))
    out.append(rect(68, 104, 20, 20, fill=BLUE, stroke=NAVY_DARK, sw=1.0, rx=1))
    out.append(txt(78, 117, "As", size=7.2, fill=WHITE, weight="bold", anchor="middle"))
    out.append(line(34, 134, 102, 134, stroke=BLUE, sw=1.3, marker_end="arrow-blue"))
    out.append(txt(68, 148, "k-tile sweep", size=7.2, fill=BLUE, anchor="middle"))

    # Matrix B (middle) with col strip of tiles
    out.append(txt(168, 68, "B (K x N)", size=8.2, fill=NAVY, weight="bold", anchor="middle"))
    out.append(rect(128, 76, 80, 80, fill=WHITE, stroke=NAVY, sw=1.1, rx=2))
    out.append(rect(164, 76, 20, 80, fill=TEAL_LIGHT, stroke=TEAL, sw=0.8, rx=1))
    out.append(rect(164, 116, 20, 20, fill=TEAL, stroke=NAVY_DARK, sw=1.0, rx=1))
    out.append(txt(174, 129, "Bs", size=7.2, fill=WHITE, weight="bold", anchor="middle"))

    # Matrix C (right) with 1 block tile
    out.append(txt(268, 68, "C (M x N)", size=8.2, fill=NAVY, weight="bold", anchor="middle"))
    out.append(rect(228, 76, 80, 80, fill=WHITE, stroke=NAVY, sw=1.1, rx=2))
    out.append(rect(264, 104, 20, 20, fill=AMBER, stroke=NAVY_DARK, sw=1.0, rx=1))
    out.append(txt(274, 117, "C", size=7.2, fill=WHITE, weight="bold", anchor="middle"))

    # Shared memory box + loop math
    out.append(line(78, 124, 110, 190, stroke=BLUE, sw=1.3, marker_end="arrow-blue"))
    out.append(line(174, 136, 174, 190, stroke=TEAL, sw=1.3, marker_end="arrow-teal"))

    out.append(rect(26, 194, 288, 92, fill=WHITE, stroke=NAVY, sw=1.1, rx=5))
    out.append(rect(26, 194, 288, 22, fill=NAVY, stroke=NAVY, sw=1.0, rx=4))
    out.append(txt(170, 208.5, "Per-Block SM Execution (Phase Loop over K/T)", size=8.1, fill=WHITE, weight="bold", anchor="middle"))
    out.append(txt(36, 232, "1. Coalesced load: As[ty][tx] & Bs[ty][tx] -> SRAM", size=7.6, fill=SLATE))
    out.append(txt(36, 247, "2. __syncthreads()  (wait for tile load)", size=7.6, fill=AMBER, weight="bold", font=FONT_MONO))
    out.append(txt(36, 262, "3. for k=0..T-1: acc += As[ty][k] * Bs[k][tx]", size=7.6, fill=TEAL, weight="bold", font=FONT_MONO))
    out.append(txt(36, 277, "4. __syncthreads()  (before overwriting SRAM)", size=7.6, fill=AMBER, weight="bold", font=FONT_MONO))

    # AI jump box
    out.append(rect(26, 298, 288, 94, fill=TEAL_LIGHT, stroke=TEAL, sw=1.0, rx=5))
    out.append(txt(36, 314, "Arithmetic Intensity Jump (fp32 = 4 B):", size=8.4, fill=TEAL, weight="bold"))
    out.append(txt(36, 331, "Naive: 2K FLOPs / (8K B) = 0.25 FLOP/B", size=7.8, fill=RED, weight="bold"))
    out.append(txt(36, 345, "  -> pinned at 0.25 x 4.8 TB/s = 1.2 TFLOP/s!", size=7.5, fill=SLATE))
    out.append(txt(36, 362, "Tiled (T=32): 2T^3 / (8T^2) = T/4 = 8.0 FLOP/B", size=7.8, fill=GREEN, weight="bold"))
    out.append(txt(36, 376, "  -> 32x less HBM traffic! Coarsening climbs further.", size=7.5, fill=SLATE))

    # Right panel: H200 Multi-Precision Roofline (Exact Log-Log Plot)
    out.append(rect(342, 10, 406, 395, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(354, 30, "B. NVIDIA H200 SXM Multi-Precision Roofline", size=10.6, fill=NAVY, weight="bold"))
    out.append(txt(354, 44, "HBM3e = 4.8 TB/s; Tensor Cores push ridge points past 200 FLOP/B", size=8, fill=MUTED))

    px0, py0, pw, ph = 398, 60, 334, 286
    out.append(rect(px0, py0, pw, ph, fill=WHITE, stroke=SLATE, sw=1.0, rx=0))

    # Log10 axes: AI in [0.1, 2000] (-1 to 3.3), Perf in [0.5, 4000] TFLOP/s (-0.3 to 3.6)
    ai_min, ai_max = -1.0, 3.35
    pf_min, pf_max = -0.35, 3.65

    def mx(ai: float) -> float:
        return px0 + ((math.log10(ai) - ai_min) / (ai_max - ai_min)) * pw

    def my(pf: float) -> float:
        return py0 + ph - ((math.log10(pf) - pf_min) / (pf_max - pf_min)) * ph

    for val in [0.1, 1, 10, 100, 1000]:
        xp = mx(val)
        out.append(line(xp, py0, xp, py0 + ph, stroke="#E2E8F0", sw=0.8))
        out.append(txt(xp, py0 + ph + 14, f"{val:g}", size=7.8, fill=SLATE, anchor="middle"))

    for val in [1, 10, 100, 1000]:
        yp = my(val)
        out.append(line(px0, yp, px0 + pw, yp, stroke="#E2E8F0", sw=0.8))
        out.append(txt(px0 - 6, yp + 3, f"{val:g}", size=7.8, fill=SLATE, anchor="end"))

    bw = 4.8  # TB/s -> TFLOP/s per (FLOP/B)
    roofs = [
        (1979.0, PURPLE, "FP8 TC: 1,979 TFLOP/s (AI=412)", -5.0),
        (989.0, TEAL, "BF16/FP16 TC: 989 TFLOP/s (AI=206)", -5.0),
        (494.0, BLUE, "TF32 TC: 494 TFLOP/s (AI=103)", 10.0),
        (67.0, NAVY, "FP32 SIMT: 67 TFLOP/s (AI=14)", -5.0),
    ]
    for peak, col, lab, dy in roofs:
        ridge = peak / bw
        x0_r = mx(0.1)
        y0_r = my(bw * 0.1)
        xr = mx(ridge)
        yr = my(peak)
        xe = mx(2000.0)
        out.append(f'<polyline points="{x0_r:.1f},{y0_r:.1f} {xr:.1f},{yr:.1f} {xe:.1f},{yr:.1f}" fill="none" stroke="{col}" stroke-width="1.9"/>\n')
        out.append(f'<circle cx="{xr:.1f}" cy="{yr:.1f}" r="3.0" fill="{col}"/>\n')
        out.append(txt(xe - 4, yr + dy, lab, size=7.3, fill=col, weight="bold", anchor="end"))

    # Kernel markers: VecAdd (0.083), Naive SGEMM (0.25), Tiled SGEMM (8.0)
    kernels = [
        (0.083 * 1.3, 0.55, RED, "VecAdd / Softmax", "Memory-bound"),
        (0.25, 1.15, AMBER, "Naive SGEMM", "0.25 FLOP/B"),
        (8.0, 28.0, GREEN, "Tiled SGEMM (T=32)", "8 FLOP/B"),
    ]
    for kai, kpf, col, klab, ksub in kernels:
        kx, ky = mx(max(0.12, kai)), my(kpf)
        out.append(f'<circle cx="{kx:.1f}" cy="{ky:.1f}" r="4.0" fill="{col}" stroke="{WHITE}" stroke-width="1.2"/>\n')
        out.append(txt(kx + 7, ky + 3, f"{klab} ({ksub})", size=7.3, fill=col, weight="bold"))

    # HBM3e slope annotation
    out.append(rect(mx(1.1), my(1.9) - 9, 128, 14, fill=WHITE, stroke="none", sw=0, rx=2))
    out.append(txt(mx(1.15), my(1.9), "HBM3e roof: 4.8 TB/s", size=7.8, fill=RED, weight="bold"))

    out.append(txt(px0 + pw / 2, py0 + ph + 34, "Arithmetic Intensity (FLOPs / Byte, log scale)", size=8.4, fill=NAVY, weight="bold", anchor="middle"))
    out.append(f'<text x="360" y="{py0 + ph/2:.1f}" font-family="{FONT_SANS}" font-size="8.4" font-weight="bold" fill="{NAVY}" text-anchor="middle" transform="rotate(-90 360 {py0 + ph/2:.1f})">TFLOP/s (log scale)</text>\n')

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 5: Warp Shuffle Tree Reduction (__shfl_down_sync) & Block Reduction
# ---------------------------------------------------------------------------
def gen_fig05() -> str:
    w, h = 760, 345
    out = [svg_header(w, h)]

    # Left panel: 5-step warp shuffle tree (illustrated on 8 lanes -> generalizes to 32)
    out.append(rect(12, 10, 446, 325, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. Register-to-Register Warp Reduction (__shfl_down_sync)", size=10.5, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "32 lanes reduced in log2(32) = 5 instructions, zero shared memory", size=8.2, fill=MUTED))

    # Draw 8 representative lanes across 4 stages (offset 4, 2, 1; annotate 16, 8, 4, 2, 1)
    n_lanes = 8
    lx0 = 76
    dx = 46
    stages = [
        (68, "Init", None, BLUE_LIGHT, BLUE),
        (132, "offset=4", 4, TEAL_LIGHT, TEAL),
        (196, "offset=2", 2, GREEN_LIGHT, GREEN),
        (260, "offset=1", 1, AMBER_LIGHT, AMBER),
    ]
    for s_idx, (sy, slab, off, bg, col) in enumerate(stages):
        out.append(txt(22, sy + 14, slab, size=8, fill=col if off else NAVY, weight="bold", font=FONT_MONO))
        active_n = n_lanes if off is None else off
        for lane in range(n_lanes):
            cx = lx0 + lane * dx
            act = lane < active_n
            out.append(rect(cx, sy, 34, 22, fill=bg if act else "#F1F5F9", stroke=col if act else BORDER, sw=1.0 if act else 0.7, rx=3))
            lbl = f"L{lane}" if s_idx == 0 else (f"sum" if (s_idx == 3 and lane == 0) else (f"p{lane}" if act else "-"))
            out.append(txt(cx + 17, sy + 14.5, lbl, size=7.5, fill=col if act else MUTED, weight="bold" if act else "normal", anchor="middle", font=FONT_MONO))
        # Draw shuffle arrows from previous stage
        if off is not None:
            prev_y = stages[s_idx - 1][0] + 22
            for dst in range(off):
                src = dst + off
                x_src = lx0 + src * dx + 17
                x_dst = lx0 + dst * dx + 17
                out.append(line(x_src, prev_y + 1, x_dst, sy - 2, stroke=col, sw=1.2, marker_end="arrow-teal" if col == TEAL else "arrow-amber"))
                out.append(line(x_dst, prev_y + 1, x_dst, sy - 2, stroke=SLATE, sw=0.8, dash="2,2"))

    out.append(rect(24, 294, 422, 30, fill=NAVY, stroke=NAVY_DARK, sw=0.9, rx=4))
    out.append(txt(235, 312.5, "for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);", size=7.6, fill="#FDE68A", anchor="middle", font=FONT_MONO))

    # Right panel: 2-Level Block Reduction for Softmax / LayerNorm (Lab 3)
    out.append(rect(470, 10, 278, 325, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(482, 30, "B. Two-Level Block Reduction (Lab 3)", size=10.5, fill=NAVY, weight="bold"))
    out.append(txt(482, 44, "1 block = 1 transformer row (e.g. D=4096)", size=8.1, fill=MUTED))

    steps_b = [
        ("Stage 1: Thread-Local Stride Loop", BLUE, BLUE_LIGHT,
         "Each of 256 threads accumulates D/256",
         "elements in registers (max, sum, or Welford)."),
        ("Stage 2: Intra-Warp Shuffle (8 warps)", TEAL, TEAL_LIGHT,
         "Each warp reduces 32 regs -> lane 0 in 5",
         "register instructions; writes 1 float to smem[8]."),
        ("Stage 3: __syncthreads() + Warp 0", GREEN, GREEN_LIGHT,
         "Warp 0 loads the 8 warp partials from smem",
         "and runs one final __shfl_down_sync -> smem[0]."),
        ("Stage 4: Broadcast & Normalize", AMBER, AMBER_LIGHT,
         "__syncthreads(); all 256 threads read row",
         "max/sum (or mean/rstd) and write output row."),
    ]
    for idx, (st, col, bg, l1, l2) in enumerate(steps_b):
        by = 58 + idx * 66
        out.append(rect(482, by, 254, 54, fill=WHITE, stroke=col, sw=1.1, rx=4))
        out.append(rect(482, by, 5, 54, fill=col, stroke=col, sw=0, rx=1))
        out.append(txt(495, by + 15, st, size=8.4, fill=col, weight="bold"))
        out.append(txt(495, by + 30, l1, size=7.6, fill=SLATE))
        out.append(txt(495, by + 43, l2, size=7.6, fill=SLATE))
        if idx < 3:
            out.append(line(609, by + 54, 609, by + 64, stroke=NAVY, sw=1.2, marker_end="arrow-navy"))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 6: Kernel Fusion — HBM3e Memory Traffic Comparison (Labs 4 & 5)
# ---------------------------------------------------------------------------
def gen_fig06() -> str:
    w, h = 760, 345
    out = [svg_header(w, h)]

    # Top half: Unfused 3-kernel pipeline (HBM ping-pong!)
    out.append(rect(12, 10, 736, 160, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 29, "A. Unfused PyTorch / CUDA Sequence: Bias -> GELU -> LayerNorm (6 HBM3e Tensor Passes)", size=10.5, fill=RED, weight="bold"))

    # HBM bar at bottom of Panel A
    out.append(rect(24, 130, 712, 28, fill=NAVY, stroke=NAVY_DARK, sw=1.0, rx=4))
    out.append(txt(380, 148, "HBM3e Global Memory (4.8 TB/s):  3x Reads + 3x Writes = 6 * B*S*D * sizeof(T) bytes moved!", size=8.4, fill="#FCA5A5", weight="bold", anchor="middle"))

    k_boxes = [
        (74, "Kernel 1: Add Bias", "y = x + b", "R: x, b | W: y"),
        (304, "Kernel 2: GELU", "z = gelu(y)", "R: y | W: z"),
        (534, "Kernel 3: LayerNorm", "out = LN(z)", "R: z, g, b | W: out"),
    ]
    for kx, kt, kexpr, kio in k_boxes:
        out.append(rect(kx, 42, 166, 52, fill=RED_LIGHT, stroke=RED, sw=1.2, rx=5))
        out.append(txt(kx + 83, 58, kt, size=8.6, fill=RED, weight="bold", anchor="middle"))
        out.append(txt(kx + 83, 72, kexpr, size=7.8, fill=NAVY_DARK, anchor="middle", font=FONT_MONO))
        out.append(txt(kx + 83, 86, kio, size=7.2, fill=SLATE, anchor="middle"))
        # Read arrow up from HBM, Write arrow down to HBM
        out.append(line(kx + 48, 130, kx + 48, 96, stroke=BLUE, sw=1.6, marker_end="arrow-blue"))
        out.append(txt(kx + 32, 117, "Read", size=7.1, fill=BLUE, weight="bold", anchor="end"))
        out.append(line(kx + 118, 94, kx + 118, 128, stroke=RED, sw=1.6, marker_end="arrow-red"))
        out.append(txt(kx + 130, 117, "Write", size=7.1, fill=RED, weight="bold", anchor="start"))

    # Bottom half: Fused 1-kernel pass (SRAM/Registers only!)
    out.append(rect(12, 182, 736, 152, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 201, "B. Fused Single-Pass Kernel (Labs 4 & 5): 1 HBM Read + 1 HBM Write (3x Less Traffic!)", size=10.5, fill=GREEN, weight="bold"))

    # Big fused SM box
    out.append(rect(96, 212, 568, 66, fill=GREEN_LIGHT, stroke=GREEN, sw=1.4, rx=6))
    out.append(txt(380, 227, "Single Fused Kernel Resident in SM Registers & Shared Memory (No Intermediate Materialization)", size=8.3, fill=GREEN, weight="bold", anchor="middle"))

    stages_f = [
        (114, "1. Load x + Bias", "reg = x[i] + b[i]"),
        (296, "2. GELU in Regs", "reg = gelu(reg)"),
        (478, "3. Warp/Block LN", "out[i] = norm(reg)"),
    ]
    for idx, (sx, st, sexpr) in enumerate(stages_f):
        out.append(rect(sx, 234, 152, 36, fill=WHITE, stroke=TEAL, sw=1.0, rx=4))
        out.append(txt(sx + 76, 249, st, size=8.1, fill=NAVY, weight="bold", anchor="middle"))
        out.append(txt(sx + 76, 262, sexpr, size=7.4, fill=TEAL, anchor="middle", font=FONT_MONO))
        if idx < 2:
            out.append(line(sx + 152, 252, sx + 180, 252, stroke=TEAL, sw=1.8, marker_end="arrow-teal"))

    # HBM bar at bottom of Panel B
    out.append(rect(24, 298, 712, 26, fill=NAVY, stroke=NAVY_DARK, sw=1.0, rx=4))
    out.append(txt(380, 315, "HBM3e Global Memory:  1x Read (x) + 1x Write (out) = 2 * B*S*D * sizeof(T) bytes (3x Bandwidth Reduction!)", size=8.3, fill="#86EFAC", weight="bold", anchor="middle"))

    out.append(line(180, 298, 180, 280, stroke=BLUE, sw=2.0, marker_end="arrow-blue"))
    out.append(txt(170, 292, "1x Read x", size=7.4, fill=BLUE, weight="bold", anchor="end"))
    out.append(line(580, 278, 580, 296, stroke=GREEN, sw=2.0, marker_end="arrow-teal"))
    out.append(txt(590, 292, "1x Write out", size=7.4, fill=GREEN, weight="bold", anchor="start"))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 7: CUDA Streams Overlap & Hopper Tensor Core Precision Scaling
# ---------------------------------------------------------------------------
def gen_fig07() -> str:
    w, h = 760, 360
    out = [svg_header(w, h)]

    # Left panel: Default Stream vs 4-Stream Pipelined Overlap
    out.append(rect(12, 10, 412, 340, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. Asynchronous Overlap with CUDA Streams & Pinned Memory", size=10.3, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "Requires cudaMallocHost (pinned); pageable host memory forces sync!", size=8, fill=AMBER, weight="bold"))

    # Serial default stream
    out.append(txt(24, 68, "1. Default Stream (serialized H2D -> Compute -> D2H)", size=8.5, fill=RED, weight="bold"))
    sx0 = 76
    out.append(txt(sx0 - 6, 90, "S0", size=8, fill=SLATE, anchor="end", font=FONT_MONO))
    # 3 chunks serialized: H2D(28), K(36), D2H(28) = 92 each
    for c in range(3):
        bx = sx0 + c * 96
        out.append(rect(bx, 78, 28, 18, fill=BLUE, stroke=WHITE, sw=0.5, rx=2))
        out.append(txt(bx + 14, 90, f"H{c}", size=7, fill=WHITE, weight="bold", anchor="middle"))
        out.append(rect(bx + 30, 78, 34, 18, fill=TEAL, stroke=WHITE, sw=0.5, rx=2))
        out.append(txt(bx + 47, 90, f"K{c}", size=7, fill=WHITE, weight="bold", anchor="middle"))
        out.append(rect(bx + 66, 78, 28, 18, fill=AMBER, stroke=WHITE, sw=0.5, rx=2))
        out.append(txt(bx + 80, 90, f"D{c}", size=7, fill=WHITE, weight="bold", anchor="middle"))
    out.append(line(sx0 + 288, 74, sx0 + 288, 102, stroke=RED, sw=1.4, dash="3,2"))
    out.append(txt(sx0 + 292, 91, "T_ser", size=7.6, fill=RED, weight="bold"))

    # 3-way overlapped streams
    out.append(txt(24, 128, "2. Multi-Stream Pipelining (DMA engines overlap with SMs)", size=8.5, fill=GREEN, weight="bold"))
    eng_labels = ["H2D DMA", "Compute", "D2H DMA"]
    eng_cols = [BLUE, TEAL, AMBER]
    for e_idx, (elab, ecol) in enumerate(zip(eng_labels, eng_cols)):
        ey = 142 + e_idx * 34
        out.append(txt(sx0 - 6, ey + 13, elab, size=7.6, fill=ecol, weight="bold", anchor="end"))
        for c in range(4):
            bx = sx0 + e_idx * 36 + c * 36
            out.append(rect(bx, ey, 34, 20, fill=ecol, stroke=WHITE, sw=0.6, rx=2))
            tag = ("H" if e_idx == 0 else ("K" if e_idx == 1 else "D")) + str(c)
            out.append(txt(bx + 17, ey + 13, tag, size=7.4, fill=WHITE, weight="bold", anchor="middle"))
    out.append(line(sx0 + 216, 138, sx0 + 216, 234, stroke=GREEN, sw=1.5, dash="3,2"))
    out.append(txt(sx0 + 220, 192, "T_pipe (~2.4x faster)", size=7.6, fill=GREEN, weight="bold"))

    # PCIe vs HBM cliff note
    out.append(rect(24, 256, 388, 80, fill=WHITE, stroke=NAVY, sw=0.9, rx=5))
    out.append(txt(34, 272, "Bandwidth Cliff on This H200 Node:", size=8.5, fill=NAVY, weight="bold"))
    out.append(txt(34, 288, "Host <-> GPU (PCIe Gen5 x16):   64 GB/s each way (128 GB/s bidir)", size=7.7, fill=SLATE, font=FONT_MONO))
    out.append(txt(34, 303, "GPU  <-> GPU (NVLink NV18):    900 GB/s aggregate per GPU", size=7.7, fill=BLUE, font=FONT_MONO))
    out.append(txt(34, 318, "GPU  <-> HBM3e (on-package): 4,800 GB/s  (75x faster than PCIe!)", size=7.7, fill=TEAL, weight="bold", font=FONT_MONO))

    # Right panel: H200 Dense Compute Peak Across Precisions (Tensor Cores)
    out.append(rect(436, 10, 312, 340, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(448, 30, "B. H200 Dense Compute Scaling (Tensor Cores)", size=10.3, fill=NAVY, weight="bold"))
    out.append(txt(448, 44, "Dense datasheet peaks (2:4 sparsity headlines divided by 2)", size=7.8, fill=MUTED))

    precs = [
        ("FP32 (SIMT CUDA Cores)", 67, "67 TFLOP/s (1x)", NAVY, "Ridge: 14 FLOP/B"),
        ("TF32 (Tensor Core)", 494, "494 TFLOP/s (7.4x)", BLUE, "Ridge: 103 FLOP/B"),
        ("BF16 / FP16 (Tensor Core)", 989, "989 TFLOP/s (14.8x)", TEAL, "Ridge: 206 FLOP/B"),
        ("FP8 (Hopper Tensor Core)", 1979, "1,979 TFLOP/s (29.5x)", PURPLE, "Ridge: 412 FLOP/B"),
    ]
    bx0, bw_max = 450, 282
    for idx, (plab, val, vtxt, col, rtxt) in enumerate(precs):
        by = 66 + idx * 58
        out.append(txt(bx0, by + 10, plab, size=8.2, fill=NAVY_DARK, weight="bold"))
        out.append(txt(bx0 + bw_max, by + 10, vtxt, size=8, fill=col, weight="bold", anchor="end"))
        out.append(rect(bx0, by + 16, bw_max, 15, fill="#E2E8F0", stroke="none", sw=0, rx=2))
        bw = max(9.0, (val / 2000.0) * bw_max)
        out.append(rect(bx0, by + 16, bw, 15, fill=col, stroke="none", sw=0, rx=2))
        out.append(txt(bx0, by + 44, rtxt, size=7.5, fill=MUTED))

    out.append(rect(448, 298, 288, 40, fill=PURPLE_LIGHT, stroke=PURPLE, sw=0.9, rx=4))
    out.append(txt(458, 313, "Key implication for AI kernels:", size=8, fill=PURPLE, weight="bold"))
    out.append(txt(458, 327, "BF16/FP8 compute is so fast that non-GEMM ops are pure BW!", size=7.4, fill=SLATE))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 8: CUDA Thread-Level SIMT vs Triton Block-Level Tile Programming
# ---------------------------------------------------------------------------
def gen_fig08() -> str:
    w, h = 760, 320
    out = [svg_header(w, h)]

    # Left: CUDA SIMT
    out.append(rect(12, 10, 356, 300, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. CUDA C++: Thread-Level Control (Lab 4)", size=10.5, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "Programmer specifies every thread's scalar ops & sync", size=8, fill=MUTED))

    cuda_items = [
        ("Scalar thread code", "Each thread computes 1 index via threadIdx.x.", NAVY),
        ("Manual coalescing", "You guarantee adjacent threads hit adjacent bytes.", BLUE),
        ("Explicit SRAM & sync", "Declare __shared__, pad banks, call __syncthreads().", TEAL),
        ("Explicit warp shuffles", "Hand-write __shfl_down_sync reduction trees.", AMBER),
        ("Strength", "Full control over registers, PTX, and custom sync.", GREEN),
    ]
    for idx, (k, d, col) in enumerate(cuda_items):
        cy = 58 + idx * 48
        out.append(rect(24, cy, 332, 40, fill=WHITE, stroke=col, sw=1.0, rx=4))
        out.append(rect(24, cy, 5, 40, fill=col, stroke=col, sw=0, rx=1))
        out.append(txt(36, cy + 16, k, size=8.4, fill=col, weight="bold"))
        out.append(txt(36, cy + 31, d, size=7.7, fill=SLATE))

    # Bridge arrow
    out.append(line(368, 160, 390, 160, stroke=TEAL, sw=2.2, marker_end="arrow-teal"))

    # Right: Triton Tile Programming
    out.append(rect(392, 10, 356, 300, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(404, 30, "B. Triton: Block-Level Tile Programming (Lab 5)", size=10.5, fill=TEAL, weight="bold"))
    out.append(txt(404, 44, "Programmer writes block tile ops; compiler lowers to warps", size=8, fill=MUTED))

    triton_items = [
        ("Program = 1 Block", "pid = tl.program_id(0); operates on whole vectors/tiles.", TEAL),
        ("Masked tile I/O", "x = tl.load(ptr + offs, mask=offs < D) -> auto-coalesced.", BLUE),
        ("Block primitives", "tl.sum(x), tl.max(x), tl.dot(a, b) compile to shuffles/MMA.", GREEN),
        ("Auto SRAM & layout", "Triton MLIR compiler handles bank-free SRAM & pipelining.", PURPLE),
        ("Trade-off", "~5x less code & near-CUDA speed; less low-level control.", AMBER),
    ]
    for idx, (k, d, col) in enumerate(triton_items):
        cy = 58 + idx * 48
        out.append(rect(404, cy, 332, 40, fill=WHITE, stroke=col, sw=1.0, rx=4))
        out.append(rect(404, cy, 5, 40, fill=col, stroke=col, sw=0, rx=1))
        out.append(txt(416, cy + 16, k, size=8.4, fill=col, weight="bold"))
        out.append(txt(416, cy + 31, d, size=7.7, fill=SLATE))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 9: Nsight Systems Timeline & PMU-Free GPU Diagnosis Workflow
# ---------------------------------------------------------------------------
def gen_fig09() -> str:
    w, h = 760, 345
    out = [svg_header(w, h)]

    # Top panel: Reading an nsys timeline (CPU launch overhead vs GPU utilization)
    out.append(rect(12, 10, 736, 174, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 29, "A. Reading an Nsight Systems (nsys) Timeline: Finding GPU Idle Bubbles (Lab 6)", size=10.5, fill=NAVY, weight="bold"))

    tx0 = 96
    # CPU lane
    out.append(txt(tx0 - 8, 62, "CPU API", size=8.2, fill=NAVY, weight="bold", anchor="end"))
    out.append(rect(tx0, 48, 636, 22, fill=WHITE, stroke=BORDER, sw=0.8, rx=2))
    cpu_blocks = [
        (0, 44, BLUE, "launch"), (48, 44, BLUE, "launch"), (96, 44, BLUE, "launch"),
        (160, 96, RED, "cudaStreamSync!"),
        (264, 48, BLUE, "PyTorch"), (316, 44, BLUE, "launch"), (364, 44, BLUE, "launch"),
        (420, 178, TEAL, "CPU prepping next step (overlapped)"),
    ]
    for ox, ow, col, lab in cpu_blocks:
        out.append(rect(tx0 + ox, 50, ow, 18, fill=col, stroke=WHITE, sw=0.5, rx=2))
        out.append(txt(tx0 + ox + ow / 2, 62, lab, size=7, fill=WHITE, weight="bold", anchor="middle"))

    # GPU lane
    out.append(txt(tx0 - 8, 108, "GPU SMs", size=8.2, fill=TEAL, weight="bold", anchor="end"))
    out.append(rect(tx0, 94, 636, 26, fill=WHITE, stroke=BORDER, sw=0.8, rx=2))
    gpu_blocks = [
        (16, 62, TEAL, "GEMM (TC)"),
        (82, 22, AMBER, "Bias"),
        (108, 22, AMBER, "GELU"),
        (134, 24, AMBER, "LN"),
        # BIG IDLE BUBBLE from 158..290!
        (296, 98, TEAL, "Attn / GEMM"),
        (398, 36, GREEN, "Fused"),
        (438, 128, TEAL, "Backward GEMMs (dense)"),
    ]
    # Shade GPU idle bubble
    out.append(rect(tx0 + 160, 96, 134, 22, fill="url(#hatch-red)", stroke=RED, sw=0.9, rx=2))
    out.append(txt(tx0 + 227, 110, "GPU IDLE BUBBLE", size=7.6, fill=RED, weight="bold", anchor="middle"))

    for ox, ow, col, lab in gpu_blocks:
        out.append(rect(tx0 + ox, 96, ow, 22, fill=col, stroke=WHITE, sw=0.6, rx=2))
        out.append(txt(tx0 + ox + ow / 2, 110, lab, size=7.1, fill=WHITE, weight="bold", anchor="middle"))

    # Annotations under timeline
    out.append(txt(tx0 + 82, 138, "3 tiny unfused ops -> fuse", size=7.4, fill=AMBER, weight="bold", anchor="middle"))
    out.append(txt(tx0 + 252, 138, "Host sync (.item() / print) stalls GPU!", size=7.4, fill=RED, weight="bold", anchor="middle"))
    out.append(txt(tx0 + 515, 138, "Healthy: CPU queues ahead; GPU runs back-to-back", size=7.4, fill=GREEN, weight="bold", anchor="middle"))

    out.append(rect(24, 150, 712, 24, fill=NAVY_LIGHT, stroke=NAVY, sw=0.8, rx=3))
    out.append(txt(380, 165.5, "nsys works natively on this container (nsys profile --stats=true); ncu is blocked by ERR_NVGPUCTRPERM.", size=7.9, fill=NAVY, weight="bold", anchor="middle"))

    # Bottom panel: 4-tool GPU profiling stack on this machine
    out.append(rect(12, 194, 736, 141, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 213, "B. Complete GPU Profiling & Verification Toolkit Available on This H200 Node", size=10.5, fill=NAVY, weight="bold"))

    tools = [
        ("1. nsys + torch.profiler", BLUE, BLUE_LIGHT,
         "Timeline & top-kernel breakdown.",
         "Finds launch gaps, sync stalls,",
         "and dominant GPU kernels."),
        ("2. nvcc --ptxas-options=-v", TEAL, TEAL_LIGHT,
         "Compile-time resource audit.",
         "Reports regs/thread, smem B,",
         "and local-memory spills."),
        ("3. cudaEvent + Roofline", GREEN, GREEN_LIGHT,
         "Exact kernel wall time (ms).",
         "Compares GB/s vs 4.8 TB/s and",
         "TFLOP/s vs 67/989 TFLOP/s."),
        ("4. compute-sanitizer", RED, RED_LIGHT,
         "GPU Valgrind (--tool memcheck).",
         "Catches OOB accesses, racecheck",
         "hazards, and uninit SRAM."),
    ]
    cw = 171
    for idx, (tt, col, bg, l1, l2, l3) in enumerate(tools):
        cx = 24 + idx * (cw + 9)
        cy = 224
        out.append(rect(cx, cy, cw, 100, fill=WHITE, stroke=col, sw=1.1, rx=5))
        out.append(rect(cx, cy, cw, 22, fill=bg, stroke=col, sw=0.8, rx=4))
        out.append(txt(cx + cw / 2, cy + 14.5, tt, size=8.1, fill=col, weight="bold", anchor="middle"))
        out.append(txt(cx + 8, cy + 40, l1, size=7.7, fill=NAVY, weight="bold"))
        out.append(txt(cx + 8, cy + 56, l2, size=7.5, fill=SLATE))
        out.append(txt(cx + 8, cy + 70, l3, size=7.5, fill=SLATE))

    out.append("</svg>\n")
    return "".join(out)


def main() -> None:
    figs = {
        "fig01_cpu_vs_gpu_h200.svg": gen_fig01,
        "fig02_cuda_hierarchy_gridstride.svg": gen_fig02,
        "fig03_coalescing_bank_conflicts.svg": gen_fig03,
        "fig04_tiled_matmul_roofline.svg": gen_fig04,
        "fig05_warp_shuffle_reduction.svg": gen_fig05,
        "fig06_fusion_hbm_traffic.svg": gen_fig06,
        "fig07_streams_overlap_tensorcores.svg": gen_fig07,
        "fig08_cuda_vs_triton_model.svg": gen_fig08,
        "fig09_gpu_profiling_workflow.svg": gen_fig09,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, fn in figs.items():
        path = OUT_DIR / fname
        path.write_text(fn(), encoding="utf-8")
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
