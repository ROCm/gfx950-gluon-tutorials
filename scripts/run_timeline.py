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

"""Each dispatch's time over a run: the raw data behind a kernel-time number.

``graph_timer.measure`` reports one mean over a window that starts after a warm-up. Timeline mode
shows the whole run instead: ``bench.py --timeline`` replays the same graph from an idle GPU for
about 2 s with no CUDA event, ``rocprofv3 --kernel-trace`` records every dispatch's start and end,
and this script writes them out against time since the run's first dispatch, so the start-up
transient and the settled level (docs/benchmarking.md section 4) show as they happen.

    # One kernel: --cwd is the bench.py's directory; everything after -- is its command line.
    python scripts/run_timeline.py run --cwd kernels/gemm/intra_wave/a16w16 --name a16w16_v9 \\
        -- python bench.py --version 9 --K 8192 --dtype fp16

    # Several runs on one plot: each dispatch's time over its run's last 0.5 s median, or
    # --absolute for microseconds.
    python scripts/run_timeline.py plot timeline/*.csv -o timeline/all.png

``run`` writes ``<out>/<name>.csv`` (one row per dispatch: start_ms from the run's first
dispatch, duration_us, gap_us since the previous dispatch ended, kernel, start_ns, end_ns),
``<out>/<name>.json`` (the bench.py TIMELINE record and a summary) and ``<out>/<name>.png``.
These are kernel-trace times: a profiler is attached, so use the timed run
(``graph_timer.measure``) for the number and the timeline for its shape.

Unless ``run --no-pm``, the run also keeps every 1 ms firmware metrics table from just before to
just after it (``graph_timer.PmSampler``, MI300X and MI350/MI355X) in ``<out>/<name>_pm.csv``: each tick's
GFX clock (mean, lowest and highest XCD), clock limit, power, busy and power-limiter time, on the
trace's time axis; the plot then shows them under the dispatch times, each moved by its publishing
delay (``estimate_alignment``). ``plot --overlay`` draws one run's dispatch time, clock and power
on one axis, each as the change from its settled level, in a few time windows (``--windows``).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graph_timer  # noqa: E402

SETTLED_S = 0.5  # the "settled level" is the median over the run's last this many seconds
# Categorical slots, in this fixed order (validated for adjacent-pair color-vision separation).
COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


# ----------------------------------------------------------------------------------- run


def find_trace_csv(trace_dir: str) -> str | None:
    files = glob.glob(os.path.join(trace_dir, "**", "*kernel_trace.csv"), recursive=True)
    return max(files, key=os.path.getmtime) if files else None


def read_dispatches(csv_path: str, t0_ns: int, t1_ns: int) -> list[dict]:
    """Every dispatch in the trace that starts in [t0, t1], in start order."""
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            start, end = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            if t0_ns <= start <= t1_ns:
                rows.append({"start_ns": start, "end_ns": end, "kernel": r["Kernel_Name"]})
    rows.sort(key=lambda r: r["start_ns"])
    return rows


def write_timeline(path: str, rows: list[dict]) -> None:
    first = rows[0]["start_ns"]
    prev_end = None
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_ms", "duration_us", "gap_us", "kernel", "start_ns", "end_ns"])
        for r in rows:
            gap = "" if prev_end is None else f"{(r['start_ns'] - prev_end) / 1e3:.3f}"
            w.writerow(
                [
                    f"{(r['start_ns'] - first) / 1e6:.6f}",
                    f"{(r['end_ns'] - r['start_ns']) / 1e3:.3f}",
                    gap,
                    r["kernel"],
                    r["start_ns"],
                    r["end_ns"],
                ]
            )
            prev_end = r["end_ns"]


PM_COLUMNS = ["t_start_ms", "t_end_ms", "ticks", "clock_mhz", "clock_min_mhz", "clock_max_mhz"]
PM_COLUMNS += ["limit_mhz", "power_w", "busy_pct", "ppt_pct", "temp_c"]


def write_pm(path: str, ticks: dict, first_ns: int) -> None:
    """The firmware's 1 ms ticks (graph_timer.PmSampler) on the dispatches' time axis."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PM_COLUMNS)
        for i in range(len(ticks["t_start_ns"])):
            row = [
                f"{(ticks['t_start_ns'][i] - first_ns) / 1e6:.4f}",
                f"{(ticks['t_end_ns'][i] - first_ns) / 1e6:.4f}",
            ]
            row += ["" if ticks[k][i] is None else ticks[k][i] for k in PM_COLUMNS[2:]]
            w.writerow(row)


# The firmware publishes each 1 ms table late, and not all of it by the same amount. Measured on
# MI355X (PMFW 4.86.11.2) with a16w16 v9 at K = 1024, 2048 and 8192 against the kernel trace: a
# table's energy and busy time cover the tick that ended about 0.5 ms before the table appeared,
# its clock accumulator the tick before that (about 1 ms), and its clock limit is the one the
# power controller set for the next tick. ``run`` estimates the first two for every run
# (``estimate_alignment``) and falls back to these values; the plot moves each quantity by its
# delay. The CSV keeps the tables where they were published.
PM_DELAY_MS = 0.5  # energy (power), busy time, power-limiter residency
CLOCK_DELAY_MS = 1.0  # GFX clock accumulator
LIMIT_DELAY_MS = -1.0  # clock limit: in force one tick after its table


def dispatch_cycles(start_ms, end_ms, pm, delay_ms) -> list[float]:
    """Thousands of GFX clock cycles in each dispatch: its time x the 1 ms clock, moved earlier
    by ``delay_ms``."""
    a = [t - delay_ms for t in pm["t_start_ms"]]
    b = [t - delay_ms for t in pm["t_end_ms"]]
    out = []
    for x0, x1 in zip(start_ms, end_ms):
        i, c = max(0, bisect.bisect_right(a, x0) - 1), 0.0
        while i < len(a) and a[i] < x1:
            c += pm["clock_mhz"][i] * max(0.0, min(x1, b[i]) - max(x0, a[i]))
            i += 1
        out.append(c)  # MHz x ms = thousands of cycles
    return out


def estimate_alignment(start_ms, end_ms, pm) -> dict:
    """Each quantity's delay (ms) in this run, from the dispatches and the tables.

    Power and busy: the run starts and ends at idle, so the busy fraction of the tick in which
    the load starts (ends) says where that tick really was. Clock: the delay that makes the
    cycles per dispatch most constant (a kernel at one shape needs about the same cycles at any
    clock when it is compute-bound); kept only if it is clearly better than the others.
    """
    end = max(end_ms)
    found = []
    for a, b, u in zip(pm["t_start_ms"], pm["t_end_ms"], pm["busy_pct"]):
        u /= 100
        if not 0.02 < u < 0.98 or b - a > 1.5:
            continue
        if a - 1.5 < 0 < b + 1.5:  # the load starts in this tick: (b - d) of it is busy
            found.append(b - u * (b - a))
        elif a - 1.5 < end < b + 1.5:  # it ends here: end - (a - d) is busy
            found.append(u * (b - a) - end + a)
    power = statistics.fmean(found) if found else PM_DELAY_MS
    step = max(1, len(start_ms) // 4000)
    s, e = start_ms[::step], end_ms[::step]
    grid = [i * 0.05 for i in range(41)]
    cv = []
    for d in grid:
        c = dispatch_cycles(s, e, pm, d)
        cv.append(statistics.pstdev(c) / statistics.fmean(c))
    best = min(range(len(grid)), key=cv.__getitem__)
    fitted = cv[best] < 0.8 * statistics.median(cv)
    return {
        "power_ms": round(power, 3),
        "power_from_edges": len(found),
        "clock_ms": round(grid[best], 2) if fitted else CLOCK_DELAY_MS,
        "clock_fitted": fitted,
        "cycles_cv_pct": round(100 * cv[best], 2),
        "limit_ms": LIMIT_DELAY_MS,
    }


def summarize(rows: list[dict]) -> dict:
    first = rows[0]["start_ns"]
    t_ms = [(r["start_ns"] - first) / 1e6 for r in rows]
    dur = [(r["end_ns"] - r["start_ns"]) / 1e3 for r in rows]
    gaps = [(b["start_ns"] - a["end_ns"]) / 1e3 for a, b in zip(rows, rows[1:])]
    span_ms = (rows[-1]["end_ns"] - first) / 1e6
    tail = [d for t, d in zip(t_ms, dur) if t >= span_ms - SETTLED_S * 1e3] or dur
    i_max = max(range(len(dur)), key=dur.__getitem__)
    return {
        "dispatches": len(rows),
        "kernels": sorted({r["kernel"] for r in rows}),
        "span_ms": span_ms,
        "first_us": dur[0],
        "max_us": dur[i_max],
        "max_at_ms": t_ms[i_max],
        "settled_us": statistics.median(tail),
        "settled_s": SETTLED_S,
        "mean_us": statistics.fmean(dur),
        "gap_median_us": statistics.median(gaps) if gaps else None,
        "gap_max_us": max(gaps) if gaps else None,
    }


def cmd_run(args) -> None:
    rocprof = shutil.which("rocprofv3")
    if not rocprof:
        sys.exit("rocprofv3 not found on PATH")
    bench = list(args.bench)
    if bench and bench[0] == "--":
        bench = bench[1:]
    if not bench:
        sys.exit("give the bench.py command after --")
    if "--timeline" not in bench:
        bench += ["--timeline", str(args.seconds)]
    os.makedirs(args.out, exist_ok=True)
    trace_dir = tempfile.mkdtemp(prefix="timeline_trace_", dir=args.out)
    cmd = [rocprof, "--kernel-trace", "-f", "csv", "-d", trace_dir, "--", *bench]
    print("+ " + " ".join(cmd), flush=True)
    env = dict(os.environ, TIMELINE_PM="0") if args.no_pm else None
    proc = subprocess.run(cmd, cwd=args.cwd, capture_output=True, text=True, env=env)
    for line in proc.stdout.splitlines():
        if "match" in line or "differ" in line or "timeline:" in line:
            print("  " + line.strip())
    records = graph_timer.parse_timelines(proc.stdout)
    csv_path = find_trace_csv(trace_dir)
    if proc.returncode != 0 or not records or not csv_path:
        print(
            f"FAILED (exit code {proc.returncode}, {len(records)} TIMELINE lines, trace {csv_path})"
        )
        print("\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-15:]))
        sys.exit(1)
    for i, rec in enumerate(records):
        name = args.name if len(records) == 1 else f"{args.name}_{i}"
        rows = read_dispatches(csv_path, *rec["run_trace_ns"])
        if not rows:
            sys.exit(f"{name}: no dispatch in the trace inside the run's bounds")
        base = os.path.join(args.out, name)
        write_timeline(base + ".csv", rows)
        ticks = rec.pop("pm_ticks", None)  # into its own CSV, not the JSON
        align = None
        if ticks:
            write_pm(base + "_pm.csv", ticks, rows[0]["start_ns"])
            first = rows[0]["start_ns"]
            align = estimate_alignment(
                [(r["start_ns"] - first) / 1e6 for r in rows],
                [(r["end_ns"] - first) / 1e6 for r in rows],
                load_pm(base + ".csv"),
            )
            rec["pm_align"] = align
        summary = summarize(rows)
        label = args.label or rec.get("label") or name
        with open(base + ".json", "w") as f:
            json.dump(
                {"name": name, "label": label, "summary": summary, "timeline": rec},
                f,
                indent=1,
            )
        print(
            f"  {name}: {summary['dispatches']} dispatches in {summary['span_ms']:.0f} ms; first "
            f"{summary['first_us']:.1f} us, max {summary['max_us']:.1f} us at "
            f"{summary['max_at_ms']:.1f} ms, last {SETTLED_S:g} s median {summary['settled_us']:.1f} "
            f"us; gaps median {summary['gap_median_us']:.2f} us"
        )
        if rec.get("clock_mhz") is not None:
            print(
                f"    run average: {rec['clock_mhz']:.0f} MHz, {rec['power_w']:.0f} W, busy "
                f"{rec['busy_pct']:.0f}%, power-limited {rec['power_limited_pct']:.0f}%"
            )
        if ticks:
            print(
                f"    firmware tables: {len(ticks['ticks'])} ticks of 1 ms, "
                f"{ticks['missed_ticks']} missed, placed to +-{ticks['placement_us']:.0f} us; "
                f"delays: power/busy {align['power_ms']:.2f} ms ({align['power_from_edges']} "
                f"load edges), clock {align['clock_ms']:.2f} ms ("
                + (
                    f"fitted, cycles CV {align['cycles_cv_pct']:.2f}%"
                    if align["clock_fitted"]
                    else "default"
                )
                + ")"
            )
        plot([base + ".csv"], base + ".png", absolute=True, title=label)
        print(f"  wrote {base}.csv" + (", _pm.csv" if ticks else "") + ", .json, .png")
    if args.keep_trace:
        print(f"  trace kept in {trace_dir}")
    else:
        shutil.rmtree(trace_dir, ignore_errors=True)


# ----------------------------------------------------------------------------------- plot


def load(csv_path: str):
    """(end_ms, duration_us, meta): each dispatch is placed at its end, so that the first one,
    which starts at 0, also shows on a log time axis."""
    t_ms, dur = [], []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            t_ms.append(float(r["start_ms"]) + float(r["duration_us"]) / 1e3)
            dur.append(float(r["duration_us"]))
    meta = {}
    side = os.path.splitext(csv_path)[0] + ".json"
    if os.path.exists(side):
        with open(side) as f:
            meta = json.load(f)
    return t_ms, dur, meta


def load_pm(csv_path: str) -> dict | None:
    """The run's ``<name>_pm.csv`` (firmware ticks), if it was written."""
    path = os.path.splitext(csv_path)[0] + "_pm.csv"
    if not os.path.exists(path):
        return None
    cols = {k: [] for k in PM_COLUMNS}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in PM_COLUMNS:
                cols[k].append(float(r[k]) if r[k] != "" else float("nan"))
    return cols


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(colors=TEXT_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot(csv_paths, out, *, absolute=False, labels=None, title=None, until=None) -> None:
    """Dispatch time against time since each run's start, on linear and log time axes.

    ``until`` (seconds) shows only the start of each run; the relative level still comes from the
    end of the whole run. A single run with a ``_pm.csv`` also gets the firmware's 1 ms GFX clock
    (each XCD's range, and the power controller's clock limit) and power under it.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(csv_paths) > len(COLORS):
        sys.exit(f"at most {len(COLORS)} runs on one plot (got {len(csv_paths)}); split them")
    runs = []
    for i, p in enumerate(csv_paths):
        t_ms, dur, meta = load(p)
        label = (labels[i] if labels and i < len(labels) else None) or meta.get("label") or p
        tail = [d for t, d in zip(t_ms, dur) if t >= t_ms[-1] - SETTLED_S * 1e3] or dur
        level = statistics.median(tail)
        if absolute:
            y = dur
        else:
            y = [d / level * 100 for d in dur]
            label += f" ({level:.0f} us)"
        if until is not None:
            keep = [i for i, t in enumerate(t_ms) if t <= until * 1e3]
            t_ms, y = [t_ms[i] for i in keep], [y[i] for i in keep]
        runs.append((t_ms, y, label, level, meta))
    single = len(runs) == 1
    pm = load_pm(csv_paths[0]) if single else None
    span_ms = until * 1e3 if until is not None else max(r[0][-1] for r in runs)
    in_ms = span_ms <= 1e3  # a short view reads better in milliseconds
    scale = 1.0 if in_ms else 1e-3

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT})
    nrows = 4 if pm else 1
    fig, axes = plt.subplots(
        nrows,
        2,
        figsize=(13, 5.5 if nrows == 1 else 12.5),
        sharey="row",
        sharex="col",
        layout="constrained",
        squeeze=False,
        height_ratios=None if nrows == 1 else [2, 1.3, 1, 1],
    )
    for col, log in enumerate((False, True)):
        ax = axes[0][col]
        for (t_ms, y, label, _, _), color in zip(runs, COLORS):
            x = t_ms if log else [t * scale for t in t_ms]
            if single:
                ax.plot(x, y, ".", ms=2, color=color, label=label)
            else:
                ax.plot(x, y, "-", lw=1, color=color, label=label)
        if pm:
            _plot_pm(axes[1:, col], pm, log, scale, span_ms, runs[0][4], csv_paths[0])
        bottom = axes[nrows - 1][col]
        if log:
            bottom.set_xscale("log")
            bottom.set_xlabel("time from the run's start (ms, log)")
            ax.set_title("start-up: the same data on a log time axis", color=TEXT_2, fontsize=9)
        else:
            bottom.set_xlabel(f"time from the run's start ({'ms' if in_ms else 's'})")
            panel = "whole run" if until is None else f"first {until:g} s of the run"
            if absolute and single:
                panel += (
                    f"; dashed: settled level {runs[0][3]:.1f} us "
                    f"(median of the run's last {SETTLED_S:g} s)"
                )
            ax.set_title(panel, color=TEXT_2, fontsize=9)
            left = -0.03 * span_ms * scale if pm else 0  # the idle ticks before the run
            bottom.set_xlim(left, span_ms * scale)
        for row in axes:
            _style(row[col])
    dispatch_note = (
        "dispatches at their end" if nrows == 1 else "each dot: one dispatch, at its end"
    )
    if absolute:
        axes[0][0].set_ylabel(f"dispatch time (us, kernel trace)\n{dispatch_note}")
        levels = [r[3] for r in runs]
        if max(levels) > 3 * min(levels):  # e.g. GEMMs and attention together
            axes[0][0].set_yscale("log")
        if single:  # the settled level as a reference
            for ax in axes[0]:
                ax.axhline(levels[0], color=TEXT_2, lw=0.6, ls="--")
    else:
        axes[0][0].set_ylabel(
            f"dispatch time (% of the run's last {SETTLED_S:g} s median)\n{dispatch_note}"
        )
        for ax in axes[0]:
            ax.axhline(100, color=TEXT_2, lw=0.6, ls="--")
    if not single or pm:
        handles, names = [], []
        for ax in axes[:, 0] if pm else [axes[0][0]]:
            h, n = ax.get_legend_handles_labels()
            handles += h
            names += n
        fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(
        title or "Dispatch time over the run (rocprofv3 --kernel-trace, graph replay from idle)",
        color=TEXT,
        fontsize=10,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_pm(axs, pm, log, scale, span_ms, meta, csv_path) -> None:
    """The firmware's 1 ms ticks as steps, each moved by its delay (``estimate_alignment``): GFX
    clock (XCD range, mean, the controller's limit), cycles per dispatch, socket power."""
    ax_clk, ax_cyc, ax_pw = axs
    align = (meta.get("timeline") or {}).get("pm_align") or {}
    delays = {
        "power": align.get("power_ms", PM_DELAY_MS),
        "clock": align.get("clock_ms", CLOCK_DELAY_MS),
        "limit": align.get("limit_ms", LIMIT_DELAY_MS),
    }

    def steps(delay):
        a = [t - delay for t in pm["t_start_ms"]]
        b = [t - delay for t in pm["t_end_ms"]]
        idx = [i for i in range(len(a)) if a[i] <= span_ms and (not log or b[i] > 0)]
        if not idx:
            return [], []
        x = [a[i] for i in idx] + [b[idx[-1]]]
        if log:
            x[0] = max(x[0], 0.05)
        return idx, [t * (1.0 if log else scale) for t in x]

    idx, edges = steps(delays["clock"])
    if idx:
        ax_clk.stairs(
            [pm["clock_max_mhz"][i] for i in idx],
            edges,
            baseline=[pm["clock_min_mhz"][i] for i in idx],
            fill=True,
            color=COLORS[0],
            alpha=0.25,
            lw=0,
            label="GFX clock, range over the 8 XCDs (1 ms average)",
        )
        ax_clk.stairs(
            [pm["clock_mhz"][i] for i in idx], edges, baseline=None, color=COLORS[0], lw=1.2
        )
    idx, edges = steps(delays["limit"])
    if idx:
        ax_clk.stairs(
            [pm["limit_mhz"][i] for i in idx],
            edges,
            baseline=None,
            color=COLORS[1],
            lw=1.2,
            label="power controller's clock limit",
        )
    ax_clk.set_ylabel("GFX clock, MHz\n(firmware, 1 ms)")

    t_ms, dur, _ = load(csv_path)  # dispatch end times and durations
    end = t_ms
    start = [t - d / 1e3 for t, d in zip(t_ms, dur)]
    cyc = dispatch_cycles(start, end, pm, delays["clock"])
    keep = [i for i, t in enumerate(end) if t <= span_ms]
    ax_cyc.plot(
        [end[i] * (1.0 if log else scale) for i in keep],
        [cyc[i] for i in keep],
        ".",
        ms=2,
        color=COLORS[2],
        label="cycles per dispatch: its time x the 1 ms clock",
    )
    ax_cyc.set_ylabel("thousands of cycles\nper dispatch")

    idx, edges = steps(delays["power"])
    if idx:
        ax_pw.stairs(
            [pm["power_w"][i] for i in idx],
            edges,
            baseline=None,
            color=COLORS[0],
            lw=1.2,
            label="socket power",
        )
    cap = (meta.get("timeline") or {}).get("gpu", {}).get("power_cap_w")
    if cap:
        ax_pw.axhline(cap, color=TEXT_2, lw=0.6, ls="--")
        ax_pw.annotate(
            f"power cap {cap:.0f} W",
            (0.01, cap),
            xycoords=("axes fraction", "data"),
            va="bottom",
            color=TEXT_2,
            fontsize=8,
        )
    ax_pw.set_ylabel("socket power, W\n(firmware, 1 ms)")
    ax_pw.annotate(
        f"firmware values moved earlier by their delays: clock {delays['clock']:.2f} ms, power "
        f"{delays['power']:.2f} ms; limit shown {-delays['limit']:.0f} ms later",
        (0.99, 0.02),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        color=TEXT_2,
        fontsize=7,
    )


OVERLAY_WINDOWS_MS = ((-3.0, 20.0), (-5.0, 200.0), (1000.0, 1020.0))


def plot_overlay(csv_path, out, *, windows=OVERLAY_WINDOWS_MS, title=None) -> None:
    """One run's dispatch time, GFX clock and socket power on one axis, each as its change from
    its settled value, with the firmware's values moved earlier by their measured delays
    (``estimate_alignment``). One panel per time window (ms from the run's start)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    end, dur, meta = load(csv_path)
    pm = load_pm(csv_path)
    if pm is None:
        sys.exit(f"{csv_path}: no _pm.csv next to it (run it with run_timeline.py run)")
    align = (meta.get("timeline") or {}).get("pm_align") or {}
    d_clk = align.get("clock_ms", CLOCK_DELAY_MS)
    d_pw = align.get("power_ms", PM_DELAY_MS)
    mid = [e - d / 2e3 for e, d in zip(end, dur)]  # a dispatch at its midpoint
    span = max(end)

    # settled values: the run's last SETTLED_S
    lo = span - 1e3 * SETTLED_S
    t_set = statistics.median(d for e, d in zip(end, dur) if e >= lo)

    def settled(key, delay):
        v = [
            pm[key][i]
            for i in range(len(pm[key]))
            if pm["t_start_ms"][i] - delay >= lo and pm["t_end_ms"][i] - delay <= span
        ]
        return statistics.fmean(v)

    f_set, p_set = settled("clock_mhz", d_clk), settled("power_w", d_pw)
    rel_t = [100 * (d / t_set - 1) for d in dur]

    fig, axes = plt.subplots(len(windows), 1, figsize=(12, 3.6 * len(windows)), squeeze=False)
    for k, (a, b) in enumerate(windows):
        ax = axes[k][0]
        _style(ax)
        ax.axhline(0, color=TEXT_2, lw=0.8, ls="--", zorder=1)
        for key, delay, ref, color, name in (
            ("power_w", d_pw, p_set, COLORS[2], f"socket power (settled {p_set:.0f} W)"),
            (
                "clock_mhz",
                d_clk,
                f_set,
                COLORS[1],
                f"GFX clock, XCD mean (settled {f_set:.0f} MHz)",
            ),
        ):
            idx = [
                i
                for i in range(len(pm[key]))
                if pm["t_end_ms"][i] - delay > a and pm["t_start_ms"][i] - delay < b
            ]
            if idx:
                edges = [pm["t_start_ms"][i] - delay for i in idx]
                edges.append(pm["t_end_ms"][idx[-1]] - delay)
                ax.stairs(
                    [100 * (pm[key][i] / ref - 1) for i in idx],
                    edges,
                    baseline=None,
                    color=color,
                    lw=1.8,
                    zorder=2,
                    label=name if k == 0 else None,
                )
        keep = [i for i, m in enumerate(mid) if a <= m <= b]
        n = len(keep)
        ax.plot(
            [mid[i] for i in keep],
            [rel_t[i] for i in keep],
            "o",
            ms=3.2 if n < 400 else 1.6,
            color=COLORS[0],
            mec="white" if n < 400 else COLORS[0],
            mew=0.4 if n < 400 else 0,
            zorder=3,
            label=f"kernel time, one dot per dispatch (settled {t_set:.1f} us)" if k == 0 else None,
        )
        ax.set_xlim(a, b)
        ax.set_ylabel("change from settled (%)", color=TEXT)
        what = "start-up from idle" if a < 0 else "settled"
        ax.set_title(
            f"{a:g} to {b:g} ms from the run's start ({what}; {n} dispatches)",
            color=TEXT_2,
            fontsize=10,
            loc="left",
        )
        if k == len(windows) - 1:
            ax.set_xlabel("time from the run's start (ms); dispatches placed at their midpoints")
        if k == 0:  # direct labels where the three are apart: the idle ticks before the load
            x = a + 0.02 * (b - a)
            for key, delay, ref, name, va in (
                ("clock_mhz", d_clk, f_set, "GFX clock", "bottom"),
                ("power_w", d_pw, p_set, "socket power", "top"),
            ):
                i = max(
                    (i for i in range(len(pm[key])) if pm["t_start_ms"][i] - delay <= x),
                    key=lambda i: pm["t_start_ms"][i],
                    default=None,
                )
                if i is not None:
                    y = 100 * (pm[key][i] / ref - 1)
                    ax.annotate(
                        name,
                        (x, y),
                        xytext=(0, 4 if va == "bottom" else -4),
                        textcoords="offset points",
                        va=va,
                        color=TEXT,
                        fontsize=9,
                    )
            if keep:
                j = max(keep, key=lambda i: rel_t[i])
                ax.annotate(
                    "kernel time",
                    (mid[j], rel_t[j]),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    color=TEXT,
                    fontsize=9,
                )
    fig.suptitle(
        (title or meta.get("label") or os.path.basename(csv_path))
        + f"\nall three as % change from their settled values (last {SETTLED_S:g} s); firmware "
        f"values moved earlier by their measured delays: clock {d_clk:.2f} ms, power {d_pw:.2f} ms",
        color=TEXT,
        fontsize=11,
    )
    fig.legend(loc="outside lower center", ncol=3, frameon=False, labelcolor=TEXT, fontsize=9)
    fig.set_layout_engine("constrained")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def cmd_plot(args) -> None:
    if args.overlay:
        if len(args.csv) != 1:
            sys.exit("--overlay draws one run")
        windows = [tuple(float(x) for x in w.split(":")) for w in args.windows]
        plot_overlay(args.csv[0], args.output, windows=windows, title=args.title)
        print(f"wrote {args.output}")
        return
    plot(
        args.csv,
        args.output,
        absolute=args.absolute,
        labels=args.labels,
        title=args.title,
        until=args.until,
    )
    print(f"wrote {args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one bench.py --timeline under rocprofv3 --kernel-trace")
    r.add_argument("--cwd", default=".", help="the bench.py's directory")
    r.add_argument("--name", default="timeline", help="output file name (no extension)")
    r.add_argument("--label", default=None, help="plot label (default: the bench.py's label)")
    r.add_argument("--out", default="timeline", help="output directory")
    r.add_argument(
        "--seconds",
        type=float,
        default=graph_timer.TIMELINE_S,
        help="run length (--timeline)",
    )
    r.add_argument(
        "--no-pm",
        action="store_true",
        help="kernel time only: do not poll the firmware's 1 ms tables (no _pm.csv)",
    )
    r.add_argument("--keep-trace", action="store_true", help="keep the rocprofv3 output")
    r.add_argument("bench", nargs=argparse.REMAINDER, help="-- python bench.py ...")
    q = sub.add_parser("plot", help="several timelines on one plot")
    q.add_argument("csv", nargs="+", help="CSV files written by run")
    q.add_argument("-o", "--output", default="timeline.png")
    q.add_argument(
        "--absolute",
        action="store_true",
        help="microseconds instead of relative (log axis if the runs differ by over 3x)",
    )
    q.add_argument("--labels", nargs="+", default=None, help="one label per CSV")
    q.add_argument("--title", default=None)
    q.add_argument(
        "--until",
        type=float,
        default=None,
        metavar="SECONDS",
        help="show only the first SECONDS of each run (relative levels still come from its end)",
    )
    q.add_argument(
        "--overlay",
        action="store_true",
        help="one run: dispatch time, GFX clock and power on one axis (%% change from settled), "
        "the firmware values aligned to the trace; one panel per --windows",
    )
    q.add_argument(
        "--windows",
        nargs="+",
        default=[f"{a:g}:{b:g}" for a, b in OVERLAY_WINDOWS_MS],
        metavar="A:B",
        help="--overlay time windows in ms from the run's start (default: %(default)s)",
    )
    args = p.parse_args()
    if args.cmd == "run":
        args.out = os.path.abspath(args.out)
        cmd_run(args)
    else:
        cmd_plot(args)


if __name__ == "__main__":
    main()
