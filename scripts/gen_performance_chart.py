##############################################################################
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
##############################################################################

"""Regenerate performance_chart.png for the a16w16 optimization journey.

Bars = TFLOPS (left axis), red line = MFMA efficiency (right axis), one bar per
(version, config).  Configs: base / llir / llir+amdgcnas. From v7 on the kernels pin their MFMA
accumulators to AGPRs (cd_regclass) in every config; v0-v6 are unpinned.

Data: one MI355X at its 1400 W power cap, Triton gfx950-tutorial-v3.1, 4096x4096x8192, FP16,
timed with graph replay (0.25 s warm-up, then a 1 s window; docs/benchmarking.md), median of
three runs; MFMA efficiency from ATT on the dispatch in the middle of the window. Collected with:
    python scripts/run_perf_table.py --kernel a16w16 --versions 0 1 2 3 4 5 6 7 8 9 10 \
        --K 8192 --dtype fp16

Run:  python scripts/gen_performance_chart.py
      (writes kernels/gemm/intra_wave/a16w16/images/performance_chart.png)
"""

import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Config styling, in cumulative order.
CONFIGS = {
    "base": dict(color="#4E95D9", label="Base kernel", tag=""),
    "llir": dict(color="#E8973A", label="+ MFMA scheduler", tag="+llir"),
    "llir+amdgcnas": dict(color="#5BA85B", label="+ MFMA scheduler + amdgcnas", tag="+asm"),
}

# (version, config, TFLOPS, MFMA%) in plotting order.
DATA = [
    (0, "base", 542, 22.36),
    (1, "base", 552, 21.92),
    (2, "base", 673, 27.37),
    (3, "base", 776, 32.15),
    (4, "base", 1087, 49.05),
    (5, "base", 1095, 50.24),
    (5, "llir", 1177, 58.24),
    (6, "base", 218, 8.71),
    (6, "llir", 1154, 53.53),
    (7, "base", 1154, 55.97),
    (7, "llir", 1475, 91.57),
    (7, "llir+amdgcnas", 1476, 93.30),
    (8, "base", 1241, 69.87),
    (8, "llir", 1476, 91.27),
    (8, "llir+amdgcnas", 1485, 93.75),
    (9, "base", 1269, 71.73),
    (9, "llir", 1497, 93.68),
    (9, "llir+amdgcnas", 1521, 96.21),
    (10, "base", 1280, 71.61),
    (10, "llir", 1513, 93.86),
    (10, "llir+amdgcnas", 1528, 96.44),
]

x = list(range(len(DATA)))
tflops = [d[2] for d in DATA]
mfma = [d[3] for d in DATA]
colors = [CONFIGS[d[1]]["color"] for d in DATA]
labels = [f"v{d[0]}" + ("\n" + CONFIGS[d[1]]["tag"] if CONFIGS[d[1]]["tag"] else "") for d in DATA]

fig, ax1 = plt.subplots(figsize=(20, 9))

bars = ax1.bar(x, tflops, color=colors, width=0.8, zorder=2)
for xi, tf in zip(x, tflops):
    ax1.text(xi, tf + 12, f"{tf}", ha="center", va="bottom", fontsize=10, fontweight="bold")

ax1.set_ylabel("TFLOPS", fontsize=13)
ax1.set_xlabel("Kernel Version", fontsize=13)
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=9)
ax1.set_ylim(0, max(tflops) * 1.18)
ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

ax2 = ax1.twinx()
ax2.plot(x, mfma, color="#D62728", marker="s", markersize=6, linewidth=2, zorder=3)
for xi, mf in zip(x, mfma):
    ax2.text(xi, mf - 4, f"{mf:.0f}%", ha="center", va="top", color="#D62728", fontsize=9)
ax2.set_ylabel("MFMA Efficiency (%)", color="#D62728", fontsize=13)
ax2.tick_params(axis="y", labelcolor="#D62728")
ax2.set_ylim(0, 140)

legend_handles = [Patch(facecolor=c["color"], label=c["label"]) for c in CONFIGS.values()]
legend_handles.append(Line2D([0], [0], color="#D62728", marker="s", label="MFMA Efficiency"))
ax1.legend(handles=legend_handles, loc="upper left", fontsize=11)

ax1.set_title("FP16 GEMM Performance on MI355 (4096×4096×8192)", fontsize=15, fontweight="bold")
fig.tight_layout()

out = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "kernels",
        "gemm",
        "intra_wave",
        "a16w16",
        "images",
        "performance_chart.png",
    )
)
fig.savefig(out, dpi=120, bbox_inches="tight")
print(f"wrote {out}")
