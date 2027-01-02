#!/usr/bin/env python3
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

"""
Regenerate kernels/gemm/intra_wave/a16w16/v10_beyond_hotloop/images/v8_v9_tflops.svg: TFLOPS of
a16w16 v8 and v9 against K, on two grids.

The numbers are for bf16 with llir+amdgcnas on one MI355X at its 1400 W power cap, Triton
gfx950-tutorial-v3.1, timed with scripts/graph_timer.py (docs/benchmarking.md). Each is the median
of nine rounds, with v8 and v9 next to each other in every round. Edit the tables below when they
change.

    python scripts/plot_v8_v9.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

K = [512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 8192, 16384, 32768, 65536]
TFLOPS = {  # (version, M = N): one value per K
    ("v9", 4096): [1035, 1238, 1320, 1411, 1441, 1495, 1511, 1538, 1607, 1633, 1643, 1653],
    ("v8", 4096): [848, 1098, 1192, 1318, 1313, 1376, 1423, 1449, 1534, 1398, 1406, 1441],
    ("v9", 8192): [1021, 1275, 1355, 1447, 1467, 1514, 1526, 1568, 1628, 1649, 1645, 1648],
    ("v8", 8192): [925, 1181, 1272, 1405, 1420, 1483, 1509, 1538, 1616, 1589, 1590, 1515],
}
COLOR = {"v8": "#eb6834", "v9": "#2a78d6"}  # color = version
STYLE = {4096: dict(ls="-", marker="o"), 8192: dict(ls=(0, (4, 2)), marker="s", mfc="white")}
INK, DIM, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.size": 11, "svg.hashsalt": "v8_v9", "axes.edgecolor": "#c9c8c3"})
fig, ax = plt.subplots(figsize=(10, 5.6))
for (version, size), tflops in TFLOPS.items():
    ax.plot(
        K,
        tflops,
        color=COLOR[version],
        lw=2,
        ms=6,
        mew=1.6,
        label=f"{version}, {size} × {size}",
        zorder=4 if version == "v9" else 3,
        **STYLE[size],
    )

ax.set_xscale("log", base=2)
ax.set_xticks(K, minor=False)
ax.set_xticklabels(K, rotation=60, ha="right", rotation_mode="anchor", fontsize=10)
ax.minorticks_off()
ax.set_ylim(800, 1700)
ax.set_xlabel("K", color=INK)
ax.set_ylabel("TFLOPS (higher is better)", color=INK)
ax.tick_params(colors=DIM)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(title="version, M × N", loc="lower right", frameon=False, handlelength=3.2)
ax.set_title("bf16 GEMM on one MI355X: v8 and v9", loc="left", color=INK, fontsize=13)
fig.tight_layout()

out = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../kernels/gemm/intra_wave/a16w16/v10_beyond_hotloop/images/v8_v9_tflops.svg",
)
fig.savefig(out, facecolor="white", metadata={"Date": None})
print(f"wrote {os.path.normpath(out)}")
