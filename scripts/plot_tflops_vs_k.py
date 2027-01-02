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
Regenerate the charts of a16w16 v8, v9 and v10 over K (bf16), each next to the version before it:

    kernels/gemm/intra_wave/a16w16/v8_sliceMN/images/v7_v8_tflops.svg (with the in-loop efficiency)
    kernels/gemm/intra_wave/a16w16/v9_cache_reuse/images/v8_v9_tflops.svg
    kernels/gemm/intra_wave/a16w16/v10_beyond_hotloop/images/v9_v10_tflops.svg

The numbers are for bf16 with llir+amdgcnas on one MI355X at its 1400 W power cap, Triton
gfx950-tutorial-v3.1, timed with scripts/graph_timer.py (docs/benchmarking.md). Each is the median
of nine rounds (18 for v8 at M = N = 4096, which is in two charts), with the versions of a chart next
to each other in every round. The in-loop MFMA
efficiency is the median of 15 thread traces (scripts/run_perf_table.py). Edit the tables below when
they change.

    python scripts/plot_tflops_vs_k.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

K = [512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 8192, 16384, 32768, 65536]
TFLOPS = {  # (version, M = N): one value per K
    ("v7", 4096): [810, 1076, 1171, 1288, 1312, 1351, 1388, 1430, 1515, 1413, 1284, 1378],
    ("v8", 4096): [853, 1097, 1191, 1310, 1311, 1371, 1419, 1445, 1530, 1423, 1395, 1435],
    ("v9", 4096): [856, 1118, 1231, 1343, 1379, 1425, 1460, 1497, 1587, 1617, 1605, 1646],
    ("v10", 4096): [1031, 1234, 1313, 1407, 1438, 1493, 1506, 1533, 1603, 1626, 1637, 1650],
    ("v8", 8192): [924, 1181, 1287, 1400, 1419, 1482, 1497, 1534, 1613, 1583, 1601, 1539],
    ("v9", 8192): [897, 1190, 1300, 1397, 1437, 1492, 1511, 1545, 1620, 1630, 1604, 1639],
    ("v10", 8192): [1018, 1269, 1360, 1429, 1470, 1509, 1538, 1567, 1634, 1641, 1641, 1644],
}
EFFICIENCY = {  # in-loop MFMA efficiency in %, M = N = 4096
    "v7": [84.5, 85.6, 80.2, 89.0, 80.9, 87.4, 89.0, 92.5, 91.5, 73.8, 58.5, 63.7],
    "v8": [86.8, 89.0, 87.4, 95.2, 80.0, 93.1, 92.6, 93.5, 93.1, 77.4, 68.8, 71.1],
}
COLOR = {"v7": "#4a3aa7", "v8": "#eb6834", "v9": "#2a78d6", "v10": "#008300"}  # color = version
TINT = {"v7": "#c8c3e3", "v8": "#f8cdb9"}  # the same hue, light enough for a line on top of it
STYLE = {4096: dict(ls="-", marker="o"), 8192: dict(ls=(0, (4, 2)), marker="s", mfc="white")}
INK, DIM, GRID = "#0b0b0b", "#52514e", "#e4e3df"
A16W16 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../kernels/gemm/intra_wave/a16w16"
)


def style_k_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(K, minor=False)
    ax.set_xticklabels(K, rotation=60, ha="right", rotation_mode="anchor", fontsize=10)
    ax.minorticks_off()
    ax.set_xlabel("K", color=INK)
    ax.tick_params(colors=DIM)


def save(fig, out, bottom=0):
    fig.tight_layout(rect=(0, bottom, 1, 1))
    out = os.path.normpath(os.path.join(A16W16, out))
    fig.savefig(out, facecolor="white", metadata={"Date": None})
    plt.close(fig)
    print(f"wrote {out}")


def chart_with_efficiency(before, after, out):
    """TFLOPS as bars on the left axis, in-loop efficiency as lines on the right one. Both axes start
    at zero and have the same number of steps, so that they share the grid lines."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    right = ax.twinx()
    width = 0.38
    for side, version in ((-1, before), (1, after)):
        x = [i + side * (width + 0.03) / 2 for i in range(len(K))]
        label = f"{version} TFLOPS (left axis)"
        ax.bar(x, TFLOPS[version, 4096], width, color=TINT[version], label=label)
        right.plot(
            EFFICIENCY[version],
            color=COLOR[version],
            lw=2.2,
            marker="o",
            ms=7,
            mec="white",
            mew=1.4,
            label=f"{version} in-loop MFMA efficiency (right axis)",
        )
    ax.set_xticks(range(len(K)), K)
    ax.set_xlabel("K", color=INK)
    ax.set_ylim(0, 2000)
    ax.set_yticks(range(0, 2001, 400))
    ax.set_ylabel("TFLOPS", color=INK)
    right.set_ylim(0, 100)
    right.set_yticks(range(0, 101, 20), [f"{t}%" for t in range(0, 101, 20)])
    right.set_ylabel("In-loop MFMA efficiency", color=INK)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for a in (ax, right):
        a.tick_params(colors=DIM, length=0)
        a.spines[["top", "left", "right"]].set_visible(False)
    handles, labels = (b + r for b, r in zip(*(a.get_legend_handles_labels() for a in (ax, right))))
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, columnspacing=3)
    ax.set_title(
        f"bf16 GEMM on one MI355X, M = N = 4096: {before} and {after}",
        loc="left",
        color=INK,
        fontsize=13,
        pad=12,
    )
    save(fig, out, bottom=0.1)


def chart(before, after, out):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for size in (4096, 8192):
        for version in (after, before):
            ax.plot(
                K,
                TFLOPS[version, size],
                color=COLOR[version],
                lw=2,
                ms=6,
                mew=1.6,
                label=f"{version}, {size} × {size}",
                zorder=4 if version == after else 3,
                **STYLE[size],
            )
    style_k_axis(ax)
    ax.set_ylim(800, 1700)
    ax.set_ylabel("TFLOPS (higher is better)", color=INK)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="version, M × N", loc="lower right", frameon=False, handlelength=3.2)
    ax.set_title(
        f"bf16 GEMM on one MI355X: {before} and {after}", loc="left", color=INK, fontsize=13
    )
    save(fig, out)


def main():
    plt.rcParams.update({"font.size": 11, "svg.hashsalt": "tflops", "axes.edgecolor": "#c9c8c3"})
    chart_with_efficiency("v7", "v8", "v8_sliceMN/images/v7_v8_tflops.svg")
    chart("v8", "v9", "v9_cache_reuse/images/v8_v9_tflops.svg")
    chart("v9", "v10", "v10_beyond_hotloop/images/v9_v10_tflops.svg")


if __name__ == "__main__":
    main()
