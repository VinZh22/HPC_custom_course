#!/usr/bin/env python3
"""
Generate 8 publication-grade vector SVG figures for Module 2:
CPU Parallelism: Threads, SIMD, OpenMP.

Pure Python standard library only (no matplotlib/numpy dependency),
ensuring exact geometric precision, clean typography, and full
reproducibility.
"""

from __future__ import annotations
import math
import os
from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent

# Cohesive graduate-textbook color palette (matches module-02.typ)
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
FONT_SERIF = "Libertinus Serif, DejaVu Serif, Georgia, serif"
FONT_MONO = "DejaVu Sans Mono, Courier New, monospace"


def svg_header(w: float, h: float, extra_defs: str = "") -> str:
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
    <marker id="arrow-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{SLATE}"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{BLUE}"/>
    </marker>
    <pattern id="hatch-red" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="6" stroke="{RED}" stroke-width="1.2" stroke-opacity="0.35"/>
    </pattern>
    <pattern id="hatch-slate" width="6" height="6" patternTransform="rotate(-45 0 0)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="6" stroke="{MUTED}" stroke-width="1" stroke-opacity="0.28"/>
    </pattern>
    {extra_defs}
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="{WHITE}"/>
'''


def txt(x: float, y: float, s: str, size: float = 10, fill: str = SLATE,
        weight: str = "normal", anchor: str = "start", font: str = FONT_SANS,
        style: str = "normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" font-style="{style}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(s)}</text>\n')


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
# Figure 1: OpenMP Fork-Join Model & Synchronization Cost Hierarchy
# ---------------------------------------------------------------------------
def gen_fig01() -> str:
    w, h = 760, 420
    out = [svg_header(w, h)]

    # Panel A header
    out.append(rect(12, 10, 736, 178, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. OpenMP Fork-Join Execution Model & Shared-Memory Visibility", size=11.5, fill=NAVY, weight="bold"))

    # Serial left
    out.append(line(32, 92, 138, 92, stroke=NAVY, sw=2.6, marker_end="arrow-navy"))
    out.append(txt(85, 78, "Master thread", size=9.5, fill=NAVY, weight="bold", anchor="middle"))
    out.append(txt(85, 108, "Serial execution", size=8.5, fill=MUTED, anchor="middle"))

    # Fork node
    out.append(f'<circle cx="148" cy="92" r="9" fill="{NAVY}" stroke="{WHITE}" stroke-width="2"/>\n')
    out.append(txt(148, 72, "FORK", size=9, fill=NAVY, weight="bold", anchor="middle"))
    out.append(txt(110, 128, "#pragma omp parallel", size=8, fill=TEAL, font=FONT_MONO, anchor="middle"))

    # Parallel team lanes
    lane_ys = [52, 78, 106, 132]
    lane_labels = ["T0 (master)", "T1", "T2", "T(p-1)"]
    for idx, (ly, lab) in enumerate(zip(lane_ys, lane_labels)):
        out.append(f'<path d="M 157 92 C 178 92, 180 {ly}, 205 {ly}" fill="none" stroke="{TEAL}" stroke-width="1.6"/>\n')
        out.append(line(205, ly, 405, ly, stroke=TEAL, sw=2.0, marker_end="arrow-teal"))
        out.append(rect(225, ly - 9, 152, 18, fill=TEAL_LIGHT, stroke=TEAL, sw=0.9, rx=3))
        out.append(txt(301, ly + 3.2, f"{lab}: private stack & regs", size=8, fill=NAVY_DARK, anchor="middle"))
        out.append(f'<path d="M 410 {ly} C 430 {ly}, 432 92, 452 92" fill="none" stroke="{TEAL}" stroke-width="1.6"/>\n')

    # Dots between T2 and T(p-1)
    out.append(txt(192, 121, "...", size=11, fill=TEAL, weight="bold", anchor="middle"))

    # Implicit barrier line
    out.append(line(412, 42, 412, 144, stroke=AMBER, sw=1.8, dash="4,3"))
    out.append(txt(412, 158, "Implicit barrier", size=8.5, fill=AMBER, weight="bold", anchor="middle"))

    # Join node
    out.append(f'<circle cx="460" cy="92" r="9" fill="{NAVY}" stroke="{WHITE}" stroke-width="2"/>\n')
    out.append(txt(460, 74, "JOIN", size=9, fill=NAVY, weight="bold", anchor="middle"))
    out.append(line(470, 92, 540, 92, stroke=NAVY, sw=2.6, marker_end="arrow-navy"))
    out.append(txt(505, 108, "Serial", size=8.5, fill=MUTED, anchor="middle"))

    # Shared memory box on right of Panel A
    out.append(rect(558, 38, 178, 136, fill=WHITE, stroke=NAVY, sw=1.1, rx=5))
    out.append(rect(558, 38, 178, 22, fill=NAVY, stroke=NAVY, sw=1.0, rx=5))
    out.append(txt(647, 53, "Shared Address Space", size=9, fill=WHITE, weight="bold", anchor="middle"))
    out.append(rect(568, 68, 158, 30, fill=NAVY_LIGHT, stroke=NAVY, sw=0.8, rx=3))
    out.append(txt(647, 81, "Heap & Globals (shared)", size=8.5, fill=NAVY, weight="bold", anchor="middle"))
    out.append(txt(647, 92, "A[], B[], C[] — same pointers", size=7.8, fill=SLATE, font=FONT_MONO, anchor="middle"))
    out.append(rect(568, 106, 158, 28, fill=TEAL_LIGHT, stroke=TEAL, sw=0.8, rx=3))
    out.append(txt(647, 118, "Per-Thread Stacks (private)", size=8.5, fill=TEAL, weight="bold", anchor="middle"))
    out.append(txt(647, 129, "loop vars, locals, partials", size=7.8, fill=SLATE, font=FONT_MONO, anchor="middle"))
    out.append(txt(647, 154, "Use default(none) to declare", size=8, fill=AMBER, weight="bold", anchor="middle"))
    out.append(txt(647, 165, "sharing explicitly.", size=8, fill=AMBER, anchor="middle"))

    # Panel B: Write Coordination Hierarchy
    out.append(rect(12, 200, 736, 208, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 220, "B. Write-Coordination Patterns Ranked by Contention & Synchronization Cost", size=11.5, fill=NAVY, weight="bold"))

    # Cost arrow across top of cards
    out.append(line(52, 236, 708, 236, stroke=TEAL, sw=1.8, marker_end="arrow-teal"))
    out.append(txt(52, 232, "High contention / serialized", size=8, fill=RED, weight="bold"))
    out.append(txt(702, 232, "Zero runtime synchronization", size=8, fill=GREEN, weight="bold", anchor="end"))

    cards = [
        ("1. #pragma omp critical", RED, RED_LIGHT, "Mutex queue (1 thread active)",
         "Serializes hot loops;", "100% CPU spinning -> 0% work"),
        ("2. #pragma omp atomic", AMBER, AMBER_LIGHT, "Hardware RMW (LOCK XADD)",
         "No lock queue, but shared", "cache line still ping-pongs"),
        ("3. reduction(+:x)", BLUE, BLUE_LIGHT, "Private copies + merge",
         "Zero loop contention; fp", "reordering licensed by clause"),
        ("4. Output Ownership", GREEN, GREEN_LIGHT, "Disjoint tile partitions",
         "Zero sync cost; bit-identical", "to serial (fixed k-order)"),
    ]
    cw = 170
    gap = 10
    start_x = 24
    for i, (title, col, bg, sub, l1, l2) in enumerate(cards):
        cx = start_x + i * (cw + gap)
        cy = 246
        out.append(rect(cx, cy, cw, 150, fill=WHITE, stroke=col, sw=1.2, rx=5))
        out.append(rect(cx, cy, cw, 24, fill=bg, stroke=col, sw=0.8, rx=4))
        out.append(txt(cx + cw / 2, cy + 15.5, title, size=8.5, fill=col, weight="bold", anchor="middle", font=FONT_MONO if i < 3 else FONT_SANS))

        # Mini graphic inside each card (y = 278..348)
        gy = cy + 34
        if i == 0:
            # Queue of 4 threads waiting on 1 lock gate
            for k in range(4):
                out.append(rect(cx + 12 + k * 20, gy + 16, 15, 22, fill=RED_LIGHT, stroke=RED, sw=0.9, rx=2))
                out.append(txt(cx + 19.5 + k * 20, gy + 30, f"T{k}", size=7.5, fill=RED, anchor="middle"))
            out.append(line(cx + 92, gy + 27, cx + 114, gy + 27, stroke=RED, sw=1.5, marker_end="arrow-red"))
            out.append(rect(cx + 118, gy + 8, 40, 38, fill=RED, stroke=RED, sw=1.0, rx=3))
            out.append(txt(cx + 138, gy + 25, "LOCK", size=8, fill=WHITE, weight="bold", anchor="middle"))
            out.append(txt(cx + 138, gy + 37, "1 at a time", size=6.8, fill=WHITE, anchor="middle"))
        elif i == 1:
            # 4 threads hitting 1 shared variable
            for k in range(4):
                ty = gy + 4 + k * 14
                out.append(txt(cx + 22, ty + 6, f"T{k}", size=7.5, fill=AMBER, weight="bold", anchor="middle"))
                out.append(line(cx + 34, ty + 3, cx + 98, gy + 27, stroke=AMBER, sw=1.2, marker_end="arrow-amber"))
            out.append(rect(cx + 102, gy + 11, 56, 32, fill=AMBER_LIGHT, stroke=AMBER, sw=1.2, rx=3))
            out.append(txt(cx + 130, gy + 25, "sum", size=8.5, fill=AMBER, weight="bold", anchor="middle", font=FONT_MONO))
            out.append(txt(cx + 130, gy + 36, "64B fight", size=7, fill=SLATE, anchor="middle"))
        elif i == 2:
            # 4 private accumulators -> combine tree -> sum
            for k in range(4):
                ty = gy + 3 + k * 14
                out.append(rect(cx + 12, ty, 38, 11, fill=BLUE_LIGHT, stroke=BLUE, sw=0.8, rx=2))
                out.append(txt(cx + 31, ty + 8.5, f"p{k}", size=7.2, fill=BLUE, anchor="middle", font=FONT_MONO))
                out.append(line(cx + 52, ty + 5.5, cx + 102, gy + 27, stroke=BLUE, sw=1.1, marker_end="arrow-blue"))
            out.append(rect(cx + 106, gy + 12, 52, 30, fill=BLUE, stroke=BLUE, sw=1.0, rx=3))
            out.append(txt(cx + 132, gy + 25, "Merge", size=8, fill=WHITE, weight="bold", anchor="middle"))
            out.append(txt(cx + 132, gy + 36, "once", size=7.2, fill=WHITE, anchor="middle"))
        else:
            # 2x2 disjoint tile partition of matrix C
            cols_tile = ["#DCFCE7", "#D1FAE5", "#BBF7D0", "#A7F3D0"]
            ox, oy = cx + 44, gy + 2
            for r in range(2):
                for c in range(2):
                    idx_t = r * 2 + c
                    out.append(rect(ox + c * 42, oy + r * 25, 39, 22, fill=cols_tile[idx_t], stroke=GREEN, sw=1.0, rx=2))
                    out.append(txt(ox + c * 42 + 19.5, oy + r * 25 + 14, f"C[{r},{c}]: T{idx_t}", size=7, fill=NAVY_DARK, weight="bold", anchor="middle"))

        out.append(txt(cx + cw / 2, cy + 106, sub, size=8.2, fill=NAVY, weight="bold", anchor="middle"))
        out.append(txt(cx + cw / 2, cy + 123, l1, size=7.8, fill=SLATE, anchor="middle"))
        out.append(txt(cx + cw / 2, cy + 136, l2, size=7.8, fill=SLATE, anchor="middle"))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 2: OpenMP Schedules on Skewed Workloads & collapse(2) Granularity
# ---------------------------------------------------------------------------
def gen_fig02() -> str:
    w, h = 760, 424
    out = [svg_header(w, h)]

    # Left panel: Schedule Gantt on Lab 4 cubic doc lengths
    out.append(rect(12, 10, 456, 404, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. Loop Scheduling on Length-Sorted Corpus (Lab 4, p = 8)", size=11, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "Document length L(d) = 40 + floor(1200 * (d / (D-1))^3) — sorted ascending", size=8.5, fill=MUTED))

    # Simulate exact work for D=1024 docs, p=8 threads
    D = 1024
    P = 8
    work = [40 + int(1200 * ((d / (D - 1)) ** 3)) for d in range(D)]
    total_work = sum(work)

    # Static contiguous
    static_loads = [sum(work[t * (D // P):(t + 1) * (D // P)]) for t in range(P)]
    max_load = max(static_loads)

    # Dynamic chunk=16 (greedy earliest finish)
    dyn_loads = [0] * P
    chunk = 16
    for start in range(0, D, chunk):
        cw = sum(work[start:start + chunk])
        t_min = min(range(P), key=lambda t: dyn_loads[t])
        dyn_loads[t_min] += cw

    # Guided (min chunk 8)
    guided_loads = [0] * P
    rem = D
    pos = 0
    while rem > 0:
        c = max(8, rem // (2 * P))
        c = min(c, rem)
        cw = sum(work[pos:pos + c])
        t_min = min(range(P), key=lambda t: guided_loads[t])
        guided_loads[t_min] += cw
        pos += c
        rem -= c

    gx0 = 62
    gw = 382

    def draw_gantt(y0: float, title: str, loads: list[int], bar_col: str, badge_txt: str, badge_col: str) -> None:
        out.append(txt(24, y0 - 6, title, size=9.2, fill=NAVY, weight="bold"))
        out.append(txt(gx0 + gw, y0 - 6, badge_txt, size=8.3, fill=badge_col, weight="bold", anchor="end"))
        makespan = max(loads)
        ms_x = gx0 + (makespan / max_load) * gw
        for t in range(P):
            by = y0 + t * 10.5
            bw = (loads[t] / max_load) * gw
            out.append(txt(gx0 - 6, by + 7.5, f"T{t}", size=7.5, fill=SLATE, anchor="end", font=FONT_MONO))
            # Idle hatch up to makespan
            if bw < ms_x - gx0 - 1:
                out.append(rect(gx0 + bw, by, (ms_x - gx0) - bw, 8.2, fill="url(#hatch-red)", stroke="none", sw=0, rx=1))
            out.append(rect(gx0, by, bw, 8.2, fill=bar_col, stroke=WHITE, sw=0.5, rx=1.5))
        # Barrier line at makespan
        out.append(line(ms_x, y0 - 2, ms_x, y0 + P * 10.5 + 1, stroke=AMBER, sw=1.6, dash="3,2"))

    speed_static = total_work / max(static_loads)
    speed_dyn = total_work / max(dyn_loads)
    speed_guided = total_work / max(guided_loads)

    draw_gantt(74, "schedule(static) — contiguous blocks", static_loads, RED,
               f"Makespan = 3.10x mean | Speedup <= {speed_static:.1f}x", RED)
    # Annotate barrier wait on static
    out.append(txt(255, 114, "7 threads idle at barrier", size=8.5, fill=RED, weight="bold", anchor="middle"))
    out.append(txt(255, 125, "(imbalance acts like serial s)", size=7.8, fill=RED, anchor="middle"))

    draw_gantt(186, "schedule(dynamic, 16) — shared work queue", dyn_loads, TEAL,
               f"Near-uniform | Speedup = {speed_dyn:.2f}x", TEAL)

    draw_gantt(298, "schedule(guided) — shrinking chunks", guided_loads, BLUE,
               f"Low sync overhead | Speedup = {speed_guided:.2f}x", BLUE)

    # Time axis at bottom of Panel A
    out.append(line(gx0, 388, gx0 + gw, 388, stroke=SLATE, sw=1.0, marker_end="arrow-slate"))
    out.append(txt(gx0 + gw / 2, 397, "Relative wall time (normalized to static makespan)", size=8, fill=MUTED, anchor="middle"))

    # Right panel: collapse(2) granularity
    out.append(rect(480, 10, 268, 404, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(492, 30, "B. Granularity & collapse(2)", size=11, fill=NAVY, weight="bold"))
    out.append(txt(492, 44, "Matmul C tiles: n=2048, bs=96 -> 22 x 22", size=8.5, fill=MUTED))

    # Top grid: outer loop only (22 row strips)
    out.append(txt(492, 64, "Without collapse(2): 22 chunks", size=9, fill=RED, weight="bold"))
    gx, gy, gsize = 550, 72, 121
    cell = gsize / 11  # represent 22x22 cleanly as 11x11 visual blocks (each = 2x2 tiles)
    strip_cols = ["#FCA5A5", "#FDBA74", "#FDE047", "#86EFAC", "#93C5FD", "#C4B5FD"]
    for r in range(11):
        out.append(rect(gx, gy + r * cell, gsize, cell - 1, fill=strip_cols[r % len(strip_cols)], stroke=WHITE, sw=0.7, rx=1))
    out.append(rect(gx, gy, gsize, gsize, fill="none", stroke=NAVY, sw=1.2, rx=2))
    out.append(txt(gx + gsize / 2, gy + gsize + 14, "22 row-strips -> max 22 active cores", size=8.2, fill=RED, weight="bold", anchor="middle"))
    out.append(txt(gx + gsize / 2, gy + gsize + 26, "106 of 128 cores starve (cap <= 22x)", size=7.8, fill=SLATE, anchor="middle"))

    # Bottom grid: collapse(2) -> 484 tiles
    out.append(txt(492, 242, "With collapse(2): 22 x 22 = 484 chunks", size=9, fill=TEAL, weight="bold"))
    gy2 = 250
    tile_cols = [TEAL_LIGHT, BLUE_LIGHT, NAVY_LIGHT, GREEN_LIGHT, "#E0E7FF", "#CCFBF1"]
    for r in range(11):
        for c in range(11):
            col = tile_cols[(r * 11 + c) % len(tile_cols)]
            out.append(rect(gx + c * cell, gy2 + r * cell, cell - 0.8, cell - 0.8, fill=col, stroke=TEAL, sw=0.35, rx=0.5))
    out.append(rect(gx, gy2, gsize, gsize, fill="none", stroke=NAVY, sw=1.2, rx=2))
    out.append(txt(gx + gsize / 2, gy2 + gsize + 14, "484 independent C tiles (3.8/core at p=128)", size=8.2, fill=TEAL, weight="bold", anchor="middle"))
    out.append(txt(gx + gsize / 2, gy2 + gsize + 26, "Each tile owned by 1 thread -> bit-identical", size=7.8, fill=SLATE, anchor="middle"))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 3: MESI Coherence Protocol & False Sharing Layout Comparison
# ---------------------------------------------------------------------------
def gen_fig03() -> str:
    w, h = 760, 410
    out = [svg_header(w, h)]

    # Left panel: MESI state diagram
    out.append(rect(12, 10, 316, 390, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. MESI Per-Line Coherence Protocol", size=11, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "Hardware tracks ownership per 64-byte cache line", size=8.4, fill=MUTED))

    # 4 state nodes in diamond/square layout
    nodes = {
        "M": (100, 128, RED, RED_LIGHT, "Modified (M)", "Dirty, exclusive"),
        "E": (244, 128, GREEN, GREEN_LIGHT, "Exclusive (E)", "Clean, sole copy"),
        "S": (100, 268, BLUE, BLUE_LIGHT, "Shared (S)", "Clean, >=1 copies"),
        "I": (244, 268, SLATE, "#E2E8F0", "Invalid (I)", "Not present"),
    }

    # Curved transition arrows
    # I -> E (PrRd, no other copy)
    out.append(f'<path d="M 252 242 C 266 208, 266 186, 252 154" fill="none" stroke="{GREEN}" stroke-width="1.4" marker-end="url(#arrow-teal)"/>\n')
    out.append(txt(292, 198, "PrRd (sole)", size=7.5, fill=GREEN, anchor="middle"))
    # E -> M (PrWr, silent upgrade)
    out.append(f'<path d="M 206 116 C 180 100, 164 100, 138 116" fill="none" stroke="{RED}" stroke-width="1.4" marker-end="url(#arrow-red)"/>\n')
    out.append(txt(172, 98, "PrWr (silent)", size=7.5, fill=RED, weight="bold", anchor="middle"))
    # I -> S (PrRd, shared)
    out.append(f'<path d="M 208 282 C 180 298, 164 298, 136 282" fill="none" stroke="{BLUE}" stroke-width="1.4" marker-end="url(#arrow-blue)"/>\n')
    out.append(txt(172, 306, "PrRd (shared)", size=7.5, fill=BLUE, anchor="middle"))
    # S -> M (PrWr / BusRdX invalidate)
    out.append(f'<path d="M 86 242 C 70 208, 70 186, 86 154" fill="none" stroke="{RED}" stroke-width="1.6" marker-end="url(#arrow-red)"/>\n')
    out.append(txt(48, 194, "PrWr /", size=7.5, fill=RED, weight="bold", anchor="middle"))
    out.append(txt(48, 205, "BusRdX", size=7.5, fill=RED, weight="bold", anchor="middle"))
    # M -> I (Remote BusRdX — THE FALSE SHARING BOUNCE!)
    out.append(f'<path d="M 134 152 C 172 184, 184 208, 214 244" fill="none" stroke="{RED}" stroke-width="1.8" stroke-dasharray="4,2" marker-end="url(#arrow-red)"/>\n')
    out.append(rect(164, 174, 72, 34, fill=BG_SOFT, stroke="none", sw=0, rx=3))
    out.append(txt(200, 185, "Remote write", size=7.5, fill=RED, weight="bold", anchor="middle"))
    out.append(txt(200, 195, "(Invalidate +", size=7.1, fill=RED, anchor="middle"))
    out.append(txt(200, 204, "line transfer)", size=7.1, fill=RED, anchor="middle"))
    # I -> M (PrWr miss)
    out.append(f'<path d="M 208 250 C 166 220, 152 198, 126 156" fill="none" stroke="{AMBER}" stroke-width="1.5" marker-end="url(#arrow-amber)"/>\n')
    out.append(txt(144, 224, "PrWr miss", size=7.4, fill=AMBER, anchor="middle"))

    for key, (cx, cy, col, bg, title, sub) in nodes.items():
        out.append(rect(cx - 46, cy - 24, 92, 48, fill=bg, stroke=col, sw=1.6, rx=8))
        out.append(txt(cx, cy - 3, title, size=9, fill=col, weight="bold", anchor="middle"))
        out.append(txt(cx, cy + 12, sub, size=7.5, fill=SLATE, anchor="middle"))

    # Bottom explanation box in Panel A
    out.append(rect(24, 326, 292, 62, fill=RED_LIGHT, stroke=RED, sw=1.0, rx=4))
    out.append(txt(34, 342, "False-sharing ping-pong cycle (M -> I -> M):", size=8.4, fill=RED, weight="bold"))
    out.append(txt(34, 356, "Two cores writing distinct 8 B variables in the same", size=8, fill=SLATE))
    out.append(txt(34, 368, "64 B line trigger continuous BusRdX invalidations", size=8, fill=SLATE))
    out.append(txt(34, 380, "(~100+ cycles/bounce, invisible to single-thread runs).", size=8, fill=SLATE))

    # Right panel: Memory layout comparison (Lab 2)
    out.append(rect(340, 10, 408, 390, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(352, 30, "B. Lab 2 Memory Layout Experiment (hist.c, 64 B Lines)", size=11, fill=NAVY, weight="bold"))

    # Variant 1: hist_columns (BAD)
    out.append(rect(352, 44, 384, 114, fill=WHITE, stroke=RED, sw=1.1, rx=5))
    out.append(txt(362, 60, "1. hist_columns: counts[bin][tid]  —  FALSE SHARING", size=9, fill=RED, weight="bold"))
    # Single 64B cache line divided into 8 uint64_t slots
    lx, ly, lw = 368, 72, 352
    sw_slot = lw / 8
    out.append(rect(lx, ly, lw, 30, fill=RED_LIGHT, stroke=RED, sw=1.4, rx=3))
    for k in range(8):
        if k > 0:
            out.append(line(lx + k * sw_slot, ly, lx + k * sw_slot, ly + 30, stroke=RED, sw=0.8))
        out.append(txt(lx + (k + 0.5) * sw_slot, ly + 13, f"T{k}", size=8, fill=RED, weight="bold", anchor="middle"))
        out.append(txt(lx + (k + 0.5) * sw_slot, ly + 25, "8 B", size=7, fill=SLATE, anchor="middle"))
    out.append(txt(lx + lw / 2, ly + 44, "<--------- Single 64-byte cache line (8 threads fight!) --------->", size=8, fill=RED, weight="bold", anchor="middle"))
    # Ping-pong arrows
    out.append(line(lx + 24, ly + 56, lx + lw - 24, ly + 56, stroke=RED, sw=1.4, marker_start="arrow-red", marker_end="arrow-red"))
    out.append(txt(lx + lw / 2, ly + 72, "Core 0..7 bounce line M <-> I on every increment (~10x slower)", size=7.8, fill=SLATE, anchor="middle"))

    # Variant 2: hist_padded (GOOD - controlled layout fix)
    out.append(rect(352, 168, 384, 108, fill=WHITE, stroke=BLUE, sw=1.1, rx=5))
    out.append(txt(362, 184, "2. hist_padded: alignas(64) per-thread stride  —  ISOLATED", size=9, fill=BLUE, weight="bold"))
    for k in range(3):
        bx = 368 + k * 120
        out.append(rect(bx, 196, 110, 32, fill=BLUE_LIGHT, stroke=BLUE, sw=1.2, rx=3))
        out.append(rect(bx, 196, 36, 32, fill=BLUE, stroke=BLUE, sw=1.0, rx=2))
        out.append(txt(bx + 18, 215, f"T{k}", size=8.2, fill=WHITE, weight="bold", anchor="middle"))
        out.append(txt(bx + 73, 215, "pad (56 B)", size=7.4, fill=SLATE, anchor="middle"))
        out.append(txt(bx + 55, 240, f"Line {k} (64 B)", size=7.4, fill=BLUE, anchor="middle"))
    out.append(txt(544, 260, "Same algorithm, layout-only change -> proves coherence mechanism (>= 6x win)", size=7.8, fill=SLATE, anchor="middle"))

    # Variant 3: hist_private (BEST - idiomatic)
    out.append(rect(352, 286, 384, 102, fill=WHITE, stroke=GREEN, sw=1.2, rx=5))
    out.append(txt(362, 302, "3. hist_private: stack-local uint64_t local[16]  —  IDIOMATIC", size=9, fill=GREEN, weight="bold"))
    for k in range(3):
        bx = 368 + k * 84
        out.append(rect(bx, 314, 72, 34, fill=GREEN_LIGHT, stroke=GREEN, sw=1.1, rx=3))
        out.append(txt(bx + 36, 328, f"T{k} stack", size=8, fill=GREEN, weight="bold", anchor="middle"))
        out.append(txt(bx + 36, 341, "local[16]", size=7.3, fill=SLATE, font=FONT_MONO, anchor="middle"))
        out.append(line(bx + 72, 331, 636, 331, stroke=GREEN, sw=1.0, dash="2,2"))
    out.append(rect(638, 314, 86, 34, fill=GREEN, stroke=GREEN, sw=1.0, rx=3))
    out.append(txt(681, 329, "1x Merge", size=8.2, fill=WHITE, weight="bold", anchor="middle"))
    out.append(txt(681, 341, "critical/red.", size=7.2, fill=WHITE, anchor="middle"))
    out.append(txt(544, 368, "Private L1 lines by construction; zero shared array, zero padding math", size=7.8, fill=SLATE, anchor="middle"))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 4: AVX-512 SIMD Lanes, Dual-Port FMA & Vectorization Blockers
# ---------------------------------------------------------------------------
def gen_fig04() -> str:
    w, h = 760, 355
    out = [svg_header(w, h)]

    # Left panel: Scalar vs AVX-512 lane occupancy
    out.append(rect(12, 10, 444, 335, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. Per-Core SIMD Width: Intel Xeon Platinum 8558 (AVX-512)", size=11, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "Threads multiply SIMD — forfeiting vectorization loses ~8x on every core", size=8.4, fill=MUTED))

    # Scalar register (1 active, 7 wasted)
    out.append(txt(24, 70, "Scalar (-fno-tree-vectorize): 1 fp64 lane used (~10.1 GFLOP/s/core)", size=8.8, fill=RED, weight="bold"))
    rx0, rw = 24, 420
    lane_w = rw / 8
    for i in range(8):
        fill = RED if i == 0 else "#E2E8F0"
        tcol = WHITE if i == 0 else MUTED
        lab = "a[k]" if i == 0 else "idle"
        out.append(rect(rx0 + i * lane_w, 78, lane_w - 2, 26, fill=fill, stroke=SLATE if i > 0 else RED, sw=0.8, rx=2))
        out.append(txt(rx0 + (i + 0.5) * lane_w - 1, 95, lab, size=8, fill=tcol, weight="bold" if i == 0 else "normal", anchor="middle", font=FONT_MONO))
    out.append(txt(rx0 + rw / 2, 118, "7 of 8 vector lanes dark (87.5% of FMA silicon wasted per core)", size=7.8, fill=RED, anchor="middle"))

    # AVX-512 zmm registers + Dual FMA
    out.append(txt(24, 144, "Vectorized AVX-512 (zmm0..zmm31): 8 fp64 lanes x 2 FMA ports (~121 GFLOP/s)", size=8.8, fill=TEAL, weight="bold"))
    for row, (reg, expr, col, bg) in enumerate([
        ("zmm_a", "a[k+0..7]", NAVY, NAVY_LIGHT),
        ("zmm_b", "b[k+0..7]", BLUE, BLUE_LIGHT),
        ("zmm_c", "acc[0..7]", TEAL, TEAL_LIGHT),
    ]):
        ry = 152 + row * 34
        for i in range(8):
            out.append(rect(rx0 + i * lane_w, ry, lane_w - 2, 24, fill=bg, stroke=col, sw=0.9, rx=2))
            out.append(txt(rx0 + (i + 0.5) * lane_w - 1, ry + 15.5, f"f64[{i}]", size=7.4, fill=col, weight="bold", anchor="middle", font=FONT_MONO))

    # Arrows down to Dual FMA Ports
    for px, pname in [(128, "FMA Port 0 (16 FLOPs/cyc)"), (338, "FMA Port 1 (16 FLOPs/cyc)")]:
        out.append(line(px, 246, px, 266, stroke=TEAL, sw=1.8, marker_end="arrow-teal"))
        out.append(rect(px - 96, 270, 192, 34, fill=TEAL, stroke=NAVY_DARK, sw=1.0, rx=4))
        out.append(txt(px, 285, pname, size=8.5, fill=WHITE, weight="bold", anchor="middle"))
        out.append(txt(px, 297, "vfmadd231pd zmm, zmm, zmm", size=7.4, fill=TEAL_LIGHT, anchor="middle", font=FONT_MONO))

    out.append(txt(234, 326, "Peak = 8 lanes x 2 FLOPs/FMA x 2 ports = 32 fp64 FLOPs/cycle/core", size=8.5, fill=NAVY, weight="bold", anchor="middle"))
    out.append(txt(234, 338, "Latency ~4 cycles -> need >= 8 independent zmm accumulators (Little's Law)", size=7.8, fill=SLATE, anchor="middle"))

    # Right panel: 4 Auto-Vectorization Blockers & Compiler Checklist
    out.append(rect(468, 10, 280, 335, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(480, 30, "B. Auto-Vectorization Blockers", size=11, fill=NAVY, weight="bold"))
    out.append(txt(480, 44, "Inspect with -fopt-info-vec-missed", size=8.4, fill=TEAL, font=FONT_MONO))

    blockers = [
        ("1. Pointer Aliasing", AMBER, AMBER_LIGHT,
         "Compiler cannot prove C != A or B.",
         "Fix: qualify params with restrict."),
        ("2. Non-Unit Inner Stride", RED, RED_LIGHT,
         "Column-walk needs costly gather ops.",
         "Fix: reorder loops (i-k-j) -> stride-1."),
        ("3. FP Reductions", BLUE, BLUE_LIGHT,
         "SIMD reassociates a + b + c (IEEE-754).",
         "Fix: #pragma omp simd reduction(+:s)."),
        ("4. Data-Dependent Branches", PURPLE, PURPLE_LIGHT,
         "Branch inside hot loop blocks packing.",
         "Fix: branchless select / mask / hoist."),
    ]
    for idx, (bt, col, bg, desc, fix) in enumerate(blockers):
        by = 56 + idx * 69
        out.append(rect(480, by, 256, 60, fill=WHITE, stroke=col, sw=1.1, rx=4))
        out.append(rect(480, by, 5, 60, fill=col, stroke=col, sw=0, rx=1))
        out.append(txt(494, by + 16, bt, size=9, fill=col, weight="bold"))
        out.append(txt(494, by + 32, desc, size=8, fill=SLATE))
        out.append(txt(494, by + 48, fix, size=8, fill=NAVY, weight="bold"))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 5: Amdahl's Law, Gustafson's Law & Parallel Efficiency (Exact Math)
# ---------------------------------------------------------------------------
def gen_fig05() -> str:
    w, h = 760, 370
    out = [svg_header(w, h)]

    # Left plot: Amdahl's Law S(p) vs p (log2 x-axis, 1..128)
    lx0, ly0, lw, lh = 58, 42, 315, 255
    out.append(rect(10, 8, 376, 354, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 27, "A. Strong Scaling: Amdahl's Law S(p) = 1 / (s + (1-s)/p)", size=10.2, fill=NAVY, weight="bold"))
    out.append(rect(lx0, ly0, lw, lh, fill=WHITE, stroke=SLATE, sw=1.0, rx=0))

    p_ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    y_max = 128.0

    def map_x(p: float, x0: float, width: float) -> float:
        return x0 + (math.log2(p) / 7.0) * width

    def map_y_sp(val: float) -> float:
        return ly0 + lh - (min(val, y_max) / y_max) * lh

    # Grid lines left
    for p in p_ticks:
        xp = map_x(p, lx0, lw)
        out.append(line(xp, ly0, xp, ly0 + lh, stroke="#E2E8F0", sw=0.8))
        out.append(line(xp, ly0 + lh, xp, ly0 + lh + 4, stroke=SLATE, sw=1.0))
        out.append(txt(xp, ly0 + lh + 16, str(p), size=8, fill=SLATE, anchor="middle"))

    for yv in [0, 20, 40, 60, 80, 100, 120]:
        yp = map_y_sp(yv)
        out.append(line(lx0, yp, lx0 + lw, yp, stroke="#E2E8F0", sw=0.8))
        out.append(line(lx0 - 4, yp, lx0, yp, stroke=SLATE, sw=1.0))
        out.append(txt(lx0 - 8, yp + 3, f"{yv}x", size=8, fill=SLATE, anchor="end"))

    # Curves for s values
    ps = [2 ** (i * 7.0 / 120.0) for i in range(121)]
    curves = [
        (0.0, "#94A3B8", "3,3", "Ideal (s = 0%) / Gustafson"),
        (0.005, TEAL, "", "s = 0.5% (cap 200x)"),
        (0.01, BLUE, "", "s = 1% (cap 100x; 56x @128)"),
        (0.02, AMBER, "", "s = 2% (cap 50x; 36x @128)"),
        (0.05, RED, "", "s = 5% (cap 20x; 17x @128)"),
    ]
    for s_val, col, dash, label in curves:
        pts = []
        for p in ps:
            sp = 1.0 / (s_val + (1.0 - s_val) / p)
            pts.append(f"{map_x(p, lx0, lw):.1f},{map_y_sp(sp):.1f}")
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2.0"{d_attr}/>\n')
        # Asymptote for s=0.02 and s=0.05
        if s_val in (0.02, 0.05):
            ay = map_y_sp(1.0 / s_val)
            out.append(line(lx0, ay, lx0 + lw, ay, stroke=col, sw=0.9, dash="2,3"))

    # Mark Lab 1 gates: (16, 11) and (64, 24)
    for gp, gs, glab in [(16, 11, "Lab 1 gate >=11x"), (64, 24, "Lab 1 gate >=24x")]:
        gx, gy = map_x(gp, lx0, lw), map_y_sp(gs)
        out.append(f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="3.8" fill="{NAVY}" stroke="{WHITE}" stroke-width="1.2"/>\n')
        out.append(txt(gx - 4, gy + 14, glab, size=7.3, fill=NAVY, weight="bold", anchor="middle"))

    # Legend inside left plot (top-left)
    out.append(rect(lx0 + 6, ly0 + 6, 174, 82, fill=WHITE, stroke=BORDER, sw=0.8, rx=3))
    for idx, (s_val, col, dash, label) in enumerate(curves):
        ly_i = ly0 + 18 + idx * 15
        out.append(line(lx0 + 13, ly_i - 3, lx0 + 31, ly_i - 3, stroke=col, sw=2.0, dash=dash))
        out.append(txt(lx0 + 36, ly_i, label, size=7.4, fill=SLATE))

    out.append(txt(lx0 + lw / 2, ly0 + lh + 34, "Thread count p (log2 scale)", size=8.8, fill=NAVY, weight="bold", anchor="middle"))
    out.append(f'<text x="20" y="{ly0 + lh/2:.1f}" font-family="{FONT_SANS}" font-size="8.8" font-weight="bold" fill="{NAVY}" text-anchor="middle" transform="rotate(-90 20 {ly0 + lh/2:.1f})">Speedup S(p)</text>\n')

    # Right plot: Parallel Efficiency E(p) = S(p)/p
    rx0, ry0, rw, rh = 442, 42, 302, 255
    out.append(rect(396, 8, 354, 354, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(408, 27, "B. Parallel Efficiency E(p) = S(p) / p & Bandwidth Break", size=10.2, fill=NAVY, weight="bold"))
    out.append(rect(rx0, ry0, rw, rh, fill=WHITE, stroke=SLATE, sw=1.0, rx=0))

    def map_y_eff(e: float) -> float:
        return ry0 + rh - e * rh

    # Shaded efficiency zones
    out.append(rect(rx0, map_y_eff(1.0), rw, map_y_eff(0.8) - map_y_eff(1.0), fill=GREEN_LIGHT, stroke="none", sw=0, rx=0))
    out.append(rect(rx0, map_y_eff(0.5), rw, map_y_eff(0.0) - map_y_eff(0.5), fill=RED_LIGHT, stroke="none", sw=0, rx=0))
    out.append(line(rx0, map_y_eff(0.8), rx0 + rw, map_y_eff(0.8), stroke=GREEN, sw=0.9, dash="3,3"))
    out.append(line(rx0, map_y_eff(0.5), rx0 + rw, map_y_eff(0.5), stroke=RED, sw=0.9, dash="3,3"))
    out.append(txt(rx0 + rw - 6, map_y_eff(0.90) + 3, "Healthy (E > 0.8)", size=7.6, fill=GREEN, weight="bold", anchor="end"))
    out.append(txt(rx0 + 8, map_y_eff(0.06), "Diminishing / wasted cores (E < 0.5)", size=7.5, fill=RED, weight="bold", anchor="start"))

    for p in p_ticks:
        xp = map_x(p, rx0, rw)
        out.append(line(xp, ry0, xp, ry0 + rh, stroke="#E2E8F0", sw=0.7))
        out.append(line(xp, ry0 + rh, xp, ry0 + rh + 4, stroke=SLATE, sw=1.0))
        out.append(txt(xp, ry0 + rh + 16, str(p), size=8, fill=SLATE, anchor="middle"))

    for ev in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yp = map_y_eff(ev)
        out.append(line(rx0 - 4, yp, rx0, yp, stroke=SLATE, sw=1.0))
        out.append(txt(rx0 - 8, yp + 3, f"{ev:.1f}", size=8, fill=SLATE, anchor="end"))

    for s_val, col, label in [(0.005, TEAL, "s=0.5%"), (0.01, BLUE, "s=1%"), (0.02, AMBER, "s=2%"), (0.05, RED, "s=5%")]:
        pts = []
        for p in ps:
            ep = (1.0 / (s_val + (1.0 - s_val) / p)) / p
            pts.append(f"{map_x(p, rx0, rw):.1f},{map_y_eff(ep):.1f}")
        out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="1.9"/>\n')

    # Bandwidth-saturated workload curve (e.g. DRAM-bound STREAM hits 72.6/12.87 = 5.64x cap!)
    bw_pts = []
    for p in ps:
        sp_bw = min(p, 5.64 * (1.0 - math.exp(-p / 4.5)))
        ep_bw = sp_bw / p
        bw_pts.append(f"{map_x(p, rx0, rw):.1f},{map_y_eff(ep_bw):.1f}")
    out.append(f'<polyline points="{" ".join(bw_pts)}" fill="none" stroke="{PURPLE}" stroke-width="2.0" stroke-dasharray="5,3"/>\n')
    out.append(txt(map_x(5.2, rx0, rw), map_y_eff(0.32), "DRAM BW-bound", size=7.6, fill=PURPLE, weight="bold", anchor="end"))
    out.append(txt(map_x(5.2, rx0, rw), map_y_eff(0.26), "(72.6 GB/s wall)", size=7.3, fill=PURPLE, anchor="end"))

    # Labels on curves at p=64
    for s_val, col, lab, dy in [(0.005, TEAL, "s=0.5%", -6), (0.01, BLUE, "s=1%", -5), (0.02, AMBER, "s=2%", -5), (0.05, RED, "s=5%", 11)]:
        ep64 = (1.0 / (s_val + (1.0 - s_val) / 64.0)) / 64.0
        out.append(txt(map_x(64, rx0, rw) + 6, map_y_eff(ep64) + dy, lab, size=7.4, fill=col, weight="bold"))

    out.append(txt(rx0 + rw / 2, ry0 + rh + 34, "Thread count p (log2 scale)", size=8.8, fill=NAVY, weight="bold", anchor="middle"))
    out.append(f'<text x="408" y="{ry0 + rh/2:.1f}" font-family="{FONT_SANS}" font-size="8.8" font-weight="bold" fill="{NAVY}" text-anchor="middle" transform="rotate(-90 408 {ry0 + rh/2:.1f})">Efficiency E(p) = S(p)/p</text>\n')

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 6: Multi-Core Roofline (72.6 GB/s Ceiling) & Four Scaling Suspects
# ---------------------------------------------------------------------------
def gen_fig06() -> str:
    w, h = 760, 445
    out = [svg_header(w, h)]

    # Top panel: Multi-core Roofline on course Xeon Platinum 8558
    out.append(rect(12, 10, 736, 222, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 29, "A. Multi-Core Roofline on Xeon Platinum 8558: Why Bandwidth-Bound Kernels Stop Scaling", size=10.8, fill=NAVY, weight="bold"))

    px0, py0, pw, ph = 72, 42, 654, 152
    out.append(rect(px0, py0, pw, ph, fill=WHITE, stroke=SLATE, sw=1.0, rx=0))

    # Log10 axes: AI in [0.1, 1000] (4 decades), Perf in [1, 40000] GFLOP/s
    ai_min, ai_max = -1.0, 3.0
    pf_min, pf_max = 0.0, 4.65

    def mx(ai: float) -> float:
        return px0 + ((math.log10(ai) - ai_min) / (ai_max - ai_min)) * pw

    def my(pf: float) -> float:
        return py0 + ph - ((math.log10(pf) - pf_min) / (pf_max - pf_min)) * ph

    for exp in [-1, 0, 1, 2, 3]:
        val = 10 ** exp
        xp = mx(val)
        out.append(line(xp, py0, xp, py0 + ph, stroke="#E2E8F0", sw=0.8))
        out.append(txt(xp, py0 + ph + 13, f"{val:g}", size=7.8, fill=SLATE, anchor="middle"))

    for exp in [0, 1, 2, 3, 4]:
        val = 10 ** exp
        yp = my(val)
        out.append(line(px0, yp, px0 + pw, yp, stroke="#E2E8F0", sw=0.8))
        lab = f"{val:g}" if val < 1000 else f"{val//1000}k"
        out.append(txt(px0 - 6, yp + 3, lab, size=7.8, fill=SLATE, anchor="end"))

    bw_socket = 72.6  # GB/s
    peak_1 = 121.0    # GFLOP/s

    # Draw rooflines for p = 1, 16, 64, 128
    roofs = [
        (128, NAVY, "p=128 (15.5 TFLOP/s, ridge ~213)", -4.0),
        (64, TEAL, "p=64 (7.74 TFLOP/s, ridge ~107)", 8.5),
        (16, BLUE, "p=16 (1.94 TFLOP/s, ridge ~27)", -3.5),
        (1, SLATE, "p=1 (121 GFLOP/s)", -3.5),
    ]
    for p, col, label, dy in roofs:
        peak = p * peak_1
        ridge = peak / bw_socket
        x_start = mx(0.1)
        y_start = my(max(1.0, bw_socket * 0.1))
        x_ridge = mx(ridge)
        y_ridge = my(peak)
        x_end = mx(1000.0)
        out.append(f'<polyline points="{x_start:.1f},{y_start:.1f} {x_ridge:.1f},{y_ridge:.1f} {x_end:.1f},{y_ridge:.1f}" fill="none" stroke="{col}" stroke-width="1.8"/>\n')
        out.append(f'<circle cx="{x_ridge:.1f}" cy="{y_ridge:.1f}" r="2.6" fill="{col}"/>\n')
        out.append(txt(x_end - 5, y_ridge + dy, label, size=7.4, fill=col, weight="bold", anchor="end"))

    # Highlight shared DRAM slope cleanly below slope
    out.append(rect(mx(1.15), my(36) - 9, 178, 13, fill=WHITE, stroke="none", sw=0, rx=2))
    out.append(txt(mx(1.2), my(36), "Shared socket DRAM roof: 72.6 GB/s", size=7.8, fill=RED, weight="bold"))

    # Vertical markers for SAXPY (AI=0.25) vs Blocked Matmul (AI=170)
    xk_s = mx(0.25)
    out.append(line(xk_s, py0 + 6, xk_s, py0 + ph, stroke=RED, sw=1.3, dash="4,3"))
    out.append(txt(xk_s + 6, py0 + 18, "SAXPY / memcpy (AI ~ 0.1-0.25)", size=7.8, fill=RED, weight="bold", anchor="start"))
    out.append(txt(xk_s + 6, py0 + 29, "Pinned to 72.6 GB/s for all p >= 8", size=7.3, fill=SLATE, anchor="start"))

    xk_g = mx(170.0)
    out.append(line(xk_g, py0 + 6, xk_g, py0 + ph, stroke=GREEN, sw=1.3, dash="4,3"))
    out.append(txt(xk_g - 6, my(22), "Blocked DGEMM (n=2048, AI ~ 170+)", size=7.8, fill=GREEN, weight="bold", anchor="end"))
    out.append(txt(xk_g - 6, my(10), "Compute-bound: scales cleanly with p", size=7.3, fill=SLATE, anchor="end"))

    out.append(txt(px0 + pw / 2, py0 + ph + 28, "Arithmetic Intensity (FLOPs / Byte, log scale)", size=8.4, fill=NAVY, weight="bold", anchor="middle"))
    out.append(f'<text x="26" y="{py0 + ph/2:.1f}" font-family="{FONT_SANS}" font-size="8.4" font-weight="bold" fill="{NAVY}" text-anchor="middle" transform="rotate(-90 26 {py0 + ph/2:.1f})">GFLOP/s (log)</text>\n')

    # Bottom panel: The 4 Suspects Matrix
    out.append(rect(12, 242, 736, 194, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 262, "B. Diagnostic Triage: The Four Scaling Suspects (Convict with Evidence Before Fixing)", size=10.8, fill=NAVY, weight="bold"))

    suspects = [
        ("Suspect 1: Granularity", BLUE, BLUE_LIGHT,
         "Too few parallel chunks (chunks <= p).",
         "Evidence: count loop iterations vs p;",
         "plateau at p = #chunks (e.g. 22).",
         "Fix: collapse(2) or parallelize outer."),
        ("Suspect 2: Synchronization", RED, RED_LIGHT,
         "Locks, atomics, or false sharing.",
         "Evidence: gdb stacks in GOMP_critical;",
         "OMP_WAIT_POLICY=passive drops user.",
         "Fix: ownership, reduction, pad 64 B."),
        ("Suspect 3: Shared Pipe (BW)", PURPLE, PURPLE_LIGHT,
         "Aggregate demand saturates 72.6 GB/s.",
         "Evidence: bytes/s hits STREAM Triad;",
         "scales in L2/L3, flat on DRAM arrays.",
         "Fix: cache blocking / kernel fusion."),
        ("Suspect 4: Load Imbalance", AMBER, AMBER_LIGHT,
         "Unequal iteration cost -> straggler.",
         "Evidence: 1 thread in kernel, rest in",
         "barrier; callgrind per-thread instrs.",
         "Fix: schedule(dynamic, c) / guided."),
    ]
    cw = 171
    for i, (st, col, bg, s1, s2, s3, s4) in enumerate(suspects):
        cx = 24 + i * (cw + 9)
        cy = 274
        out.append(rect(cx, cy, cw, 150, fill=WHITE, stroke=col, sw=1.2, rx=5))
        out.append(rect(cx, cy, cw, 24, fill=bg, stroke=col, sw=0.8, rx=4))
        out.append(txt(cx + cw / 2, cy + 15.5, st, size=8.5, fill=col, weight="bold", anchor="middle"))
        out.append(txt(cx + 8, cy + 42, "Cause:", size=7.8, fill=NAVY, weight="bold"))
        out.append(txt(cx + 8, cy + 54, s1, size=7.6, fill=SLATE))
        out.append(txt(cx + 8, cy + 74, "How to convict:", size=7.8, fill=NAVY, weight="bold"))
        out.append(txt(cx + 8, cy + 86, s2, size=7.5, fill=SLATE))
        out.append(txt(cx + 8, cy + 98, s3, size=7.5, fill=SLATE))
        out.append(rect(cx + 6, cy + 114, cw - 12, 28, fill=bg, stroke="none", sw=0, rx=3))
        out.append(txt(cx + 11, cy + 125, "Remedy:", size=7.5, fill=col, weight="bold"))
        out.append(txt(cx + 11, cy + 137, s4, size=7.4, fill=NAVY_DARK))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 7: GotoBLAS / OpenBLAS Multi-Level Blocking & Gap Calibration
# ---------------------------------------------------------------------------
def gen_fig07() -> str:
    w, h = 760, 385
    out = [svg_header(w, h)]

    # Left panel: Goto & van de Geijn Packing + Register Microkernel
    out.append(rect(12, 10, 434, 365, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. GotoBLAS Architecture: Multi-Level Blocking + Packing", size=10.8, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "Why OpenBLAS reaches ~88% of AVX-512 peak per core (Goto & van de Geijn)", size=8.2, fill=MUTED))

    # DRAM matrices A, B, C schematic (top row — labels ABOVE so downward arrows stay clean)
    out.append(txt(72, 62, "A (m x k) — mc x kc", size=7.9, fill=NAVY, weight="bold", anchor="middle"))
    out.append(rect(34, 68, 76, 74, fill=WHITE, stroke=NAVY, sw=1.1, rx=2))
    out.append(rect(56, 84, 28, 34, fill=BLUE_LIGHT, stroke=BLUE, sw=1.2, rx=1))
    out.append(txt(70, 104, "A_i", size=8, fill=BLUE, weight="bold", anchor="middle"))

    out.append(txt(190, 62, "B (k x n) — kc x nc", size=7.9, fill=NAVY, weight="bold", anchor="middle"))
    out.append(rect(148, 68, 84, 74, fill=WHITE, stroke=NAVY, sw=1.1, rx=2))
    out.append(rect(158, 86, 64, 24, fill=TEAL_LIGHT, stroke=TEAL, sw=1.2, rx=1))
    out.append(txt(190, 101, "B_p (kc x nc)", size=7.6, fill=TEAL, weight="bold", anchor="middle"))

    out.append(txt(322, 62, "C (m x n) — mr x nr", size=7.9, fill=NAVY, weight="bold", anchor="middle"))
    out.append(rect(280, 68, 84, 74, fill=WHITE, stroke=NAVY, sw=1.1, rx=2))
    out.append(rect(296, 84, 52, 34, fill=AMBER_LIGHT, stroke=AMBER, sw=1.1, rx=1))
    out.append(rect(310, 92, 18, 14, fill=AMBER, stroke=NAVY_DARK, sw=1.0, rx=1))
    out.append(txt(322, 155, "mr x nr held in zmm", size=7.4, fill=AMBER, weight="bold", anchor="middle"))

    # Packing buffers (middle layer — clean downward arrows with zero label crossing)
    out.append(line(70, 142, 106, 190, stroke=BLUE, sw=1.4, marker_end="arrow-blue"))
    out.append(line(190, 142, 260, 190, stroke=TEAL, sw=1.4, marker_end="arrow-teal"))

    out.append(rect(30, 194, 168, 42, fill=BLUE_LIGHT, stroke=BLUE, sw=1.2, rx=4))
    out.append(txt(114, 210, "Packed A_tilde (L2 resident)", size=8.4, fill=BLUE, weight="bold", anchor="middle"))
    out.append(txt(114, 224, "Contiguous mr-row strips, stride-1", size=7.4, fill=SLATE, anchor="middle"))

    out.append(rect(212, 194, 218, 42, fill=TEAL_LIGHT, stroke=TEAL, sw=1.2, rx=4))
    out.append(txt(321, 210, "Packed B_tilde (L3 -> L1 stream)", size=8.4, fill=TEAL, weight="bold", anchor="middle"))
    out.append(txt(321, 224, "Contiguous nr-col panels, zero TLB miss", size=7.4, fill=SLATE, anchor="middle"))

    # Microkernel box (bottom layer)
    out.append(line(114, 236, 168, 266, stroke=BLUE, sw=1.5, marker_end="arrow-blue"))
    out.append(line(321, 236, 268, 266, stroke=TEAL, sw=1.5, marker_end="arrow-teal"))

    out.append(rect(36, 270, 386, 92, fill=NAVY, stroke=NAVY_DARK, sw=1.2, rx=6))
    out.append(txt(229, 289, "Register-Blocked Microkernel (mr x nr, e.g. 8 x 24 fp64)", size=9.2, fill=WHITE, weight="bold", anchor="middle"))
    out.append(txt(229, 305, "24 zmm accumulator registers hold C_micro across ENTIRE kc loop", size=8, fill=TEAL_LIGHT, anchor="middle"))
    out.append(txt(229, 320, "1 broadcast from A_tilde + 3 vector loads from B_tilde -> 24 FMAs/step", size=7.8, fill=WHITE, anchor="middle"))
    out.append(txt(229, 336, "Both AVX-512 FMA ports 100% saturated; C touched in DRAM only once!", size=7.8, fill="#FDE68A", weight="bold", anchor="middle"))
    out.append(txt(229, 352, "(Hand-tuned assembly per CPU microarchitecture, dispatched at runtime)", size=7.3, fill="#CBD5E1", anchor="middle"))

    # Right panel: Measured Calibration on Course Machine (Lab 3)
    out.append(rect(458, 10, 290, 365, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(470, 30, "B. Measured Gap on Course Machine", size=10.8, fill=NAVY, weight="bold"))
    out.append(txt(470, 44, "Xeon 8558, n = 2048 fp64 (Lab 3 calibration)", size=8.2, fill=MUTED))

    # Single-core comparison bars
    out.append(txt(470, 68, "Single-Core Throughput (T = 1)", size=9, fill=NAVY, weight="bold"))
    bars_1t = [
        ("AVX-512 HW Peak", 121.0, SLATE, "121 GFLOP/s (100%)"),
        ("OpenBLAS dgemm", 107.0, TEAL, "107 GFLOP/s (88%)"),
        ("Lab 1 Tiled C (vec)", 12.0, BLUE, "~12 GFLOP/s (10%)"),
        ("Scalar C (-fno-vec)", 1.5, RED, "~1.5-10 GFLOP/s"),
    ]
    bx0, bw_max = 472, 260
    for idx, (lab, val, col, vtxt) in enumerate(bars_1t):
        by = 78 + idx * 34
        out.append(txt(bx0, by + 10, lab, size=8, fill=SLATE, weight="bold"))
        out.append(txt(bx0 + bw_max, by + 10, vtxt, size=7.8, fill=col, weight="bold", anchor="end"))
        out.append(rect(bx0, by + 14, bw_max, 12, fill="#E2E8F0", stroke="none", sw=0, rx=2))
        out.append(rect(bx0, by + 14, (val / 125.0) * bw_max, 12, fill=col, stroke="none", sw=0, rx=2))

    # Ratio card (1T vs 16T)
    out.append(rect(470, 224, 264, 72, fill=WHITE, stroke=NAVY, sw=1.0, rx=5))
    out.append(txt(480, 240, "Your Kernel / OpenBLAS Ratio (Matched T)", size=8.6, fill=NAVY, weight="bold"))
    out.append(txt(480, 258, "T = 1:   ~0.11x  (12 vs 107 GFLOP/s)", size=8.2, fill=SLATE, font=FONT_MONO))
    out.append(txt(480, 274, "T = 16:  ~0.23x  (Lab 3 gate >= 0.10x)", size=8.2, fill=TEAL, weight="bold", font=FONT_MONO))
    out.append(txt(480, 289, "Why gap narrows: OpenBLAS eff. drops at n=2048", size=7.3, fill=MUTED))

    # Practical env var callout
    out.append(rect(470, 306, 264, 58, fill=AMBER_LIGHT, stroke=AMBER, sw=1.0, rx=5))
    out.append(txt(480, 321, "Pthread OpenBLAS Pitfall:", size=8.4, fill=AMBER, weight="bold"))
    out.append(txt(480, 335, "Ignores OMP_NUM_THREADS! Defaults to 64.", size=7.8, fill=SLATE))
    out.append(txt(480, 349, "Set OPENBLAS_NUM_THREADS explicitly.", size=7.8, fill=NAVY, weight="bold", font=FONT_MONO))

    out.append("</svg>\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Figure 8: Thread Profiling Without PMU (gdb Stack Samples & Wait-Policy Flip)
# ---------------------------------------------------------------------------
def gen_fig08() -> str:
    w, h = 760, 355
    out = [svg_header(w, h)]

    # Left panel: gdb stack-sample histograms (16 threads x 5 stops = 80 sightings)
    out.append(rect(12, 10, 424, 335, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(24, 30, "A. gdb Batch Stack Sampling (16 Threads x 5 SIGINT = 80 Samples)", size=10.5, fill=NAVY, weight="bold"))
    out.append(txt(24, 44, "Map where threads sit right now -> convict the exact scaling suspect", size=8.2, fill=MUTED))

    scenarios = [
        ("1. Healthy Parallel Compute", [76, 1, 2, 1], "95% in kernel -> cores making progress"),
        ("2. Contended Lock (Suspect 2)", [6, 73, 1, 0], "100% CPU in htop, but 91% spinning in GOMP_critical!"),
        ("3. Load Imbalance (Suspect 4)", [14, 0, 65, 1], "Straggler computing while 81% idle at loop barrier"),
        ("4. Tiny Dynamic Chunks", [24, 0, 4, 52], "65% inside gomp_iter_dynamic_next -> raise chunk"),
    ]
    seg_cols = [GREEN, RED, AMBER, PURPLE]
    seg_names = ["User kernel", "GOMP_critical / lock", "Barrier (libgomp ??)", "gomp_iter_dynamic"]

    # Legend
    lx = 24
    for col, nm in zip(seg_cols, seg_names):
        out.append(rect(lx, 54, 10, 10, fill=col, stroke="none", sw=0, rx=2))
        out.append(txt(lx + 14, 62.5, nm, size=7.4, fill=SLATE))
        lx += 100 if nm != "Barrier (libgomp ??)" else 112

    bar_x, bar_w = 24, 398
    for idx, (title, counts, note) in enumerate(scenarios):
        sy = 80 + idx * 64
        out.append(txt(bar_x, sy + 10, title, size=8.8, fill=NAVY, weight="bold"))
        cur_x = bar_x
        tot = sum(counts)
        for c, col in zip(counts, seg_cols):
            if c == 0:
                continue
            sw_c = (c / tot) * bar_w
            out.append(rect(cur_x, sy + 16, sw_c, 22, fill=col, stroke=WHITE, sw=0.8, rx=2))
            if sw_c > 26:
                out.append(txt(cur_x + sw_c / 2, sy + 30.5, f"{c}", size=8.2, fill=WHITE, weight="bold", anchor="middle"))
            cur_x += sw_c
        out.append(txt(bar_x, sy + 50, note, size=7.7, fill=SLATE))

    # Right panel: OMP_WAIT_POLICY=passive differential (measured on this VM)
    out.append(rect(448, 10, 300, 335, fill=BG_SOFT, stroke=BORDER, sw=1.0, rx=6))
    out.append(txt(460, 30, "B. Wait-Policy Flip (Measured on VM)", size=10.5, fill=NAVY, weight="bold"))
    out.append(txt(460, 44, "Separates spinning from real work (zero tools)", size=8.2, fill=MUTED))

    # Two grouped comparisons: Default (active spin) vs Passive (futex sleep)
    # Measured values from module-02/README.md §2.7:
    # Default: real 10.4s / user 132s / sys ~0.5s
    # Passive: real 2.9s / user 2.3s / sys 42s
    groups = [
        ("Default (OMP_WAIT_POLICY=active)", [("real", 10.4, NAVY), ("user", 132.0, RED), ("sys", 0.6, AMBER)],
         "user ~ 13x real -> looks busy, actually spinning!"),
        ("OMP_WAIT_POLICY=passive", [("real", 2.9, GREEN), ("user", 2.3, TEAL), ("sys", 42.0, AMBER)],
         "user collapses 57x; sys jumps (futex); 3.6x faster!"),
    ]
    gx, gw_max = 502, 228
    for gidx, (gtitle, vals, gnote) in enumerate(groups):
        gy = 66 + gidx * 116
        out.append(rect(460, gy - 8, 276, 104, fill=WHITE, stroke=BORDER, sw=0.9, rx=5))
        out.append(txt(470, gy + 7, gtitle, size=8.6, fill=NAVY, weight="bold"))
        for midx, (mlab, mval, mcol) in enumerate(vals):
            my_bar = gy + 16 + midx * 20
            out.append(txt(gx - 6, my_bar + 10, mlab, size=8, fill=SLATE, anchor="end", font=FONT_MONO))
            out.append(rect(gx, my_bar, gw_max - 44, 13, fill="#F1F5F9", stroke="none", sw=0, rx=2))
            bw = max(3.0, (mval / 140.0) * (gw_max - 44))
            out.append(rect(gx, my_bar, bw, 13, fill=mcol, stroke="none", sw=0, rx=2))
            out.append(txt(gx + bw + 5, my_bar + 10, f"{mval:.1f}s", size=8, fill=mcol, weight="bold"))
        out.append(txt(470, gy + 88, gnote, size=7.5, fill=RED if gidx == 0 else GREEN, weight="bold"))

    # Bottom rule of thumb
    out.append(rect(460, 294, 276, 42, fill=NAVY_LIGHT, stroke=NAVY, sw=0.9, rx=4))
    out.append(txt(470, 310, "Rule of thumb:", size=8.2, fill=NAVY, weight="bold"))
    out.append(txt(470, 323, "Healthy code keeps user ~ T * real under BOTH", size=7.6, fill=SLATE))
    out.append(txt(470, 333, "policies; passive collapse convicts spin-waiting.", size=7.6, fill=SLATE))

    out.append("</svg>\n")
    return "".join(out)


def main() -> None:
    figs = {
        "fig01_fork_join_ownership.svg": gen_fig01,
        "fig02_schedules_granularity.svg": gen_fig02,
        "fig03_mesi_false_sharing.svg": gen_fig03,
        "fig04_avx512_simd.svg": gen_fig04,
        "fig05_amdahl_gustafson.svg": gen_fig05,
        "fig06_four_suspects_roofline.svg": gen_fig06,
        "fig07_goto_blas_anatomy.svg": gen_fig07,
        "fig08_thread_profiling_map.svg": gen_fig08,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, fn in figs.items():
        path = OUT_DIR / fname
        path.write_text(fn(), encoding="utf-8")
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
