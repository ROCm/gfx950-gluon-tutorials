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

"""Time ROCm/FlyDSL's flash attention with the protocol `fa_kernel_time.py` uses.

The comparison in `kernels/attention/README.md` §8 is only meaningful if both sides are
measured the same way, and the default FlyDSL benchmark is not: a shallower averaging
window leaves the kernel in its thermal transient, so the reported number depends on how
hot the die was when the run started. Six consecutive runs of one config measured 1236.9,
1242.8, 1165.9, 1167.7, 1159.3 and 1157.5 TFLOPS. This script instead uses the tutorial's
protocol (`scripts/graph_timer.py`, `docs/benchmarking.md`): back-to-back dispatches over
rotating inputs for a warm-up time, then a measurement window, quick (1 s + 4 s) or
sustained (60 s + 30 s). FlyDSL's launcher is not known to be capturable in a CUDA graph, so
the dispatches are issued eagerly (at ~ms per FA dispatch the launch is hidden by the queue)
and timed by `rocprofv3 --kernel-trace`, without serialization: the result is the median
kernel time of the dispatches that start inside the window.

Needs a FlyDSL checkout; pass `--flydsl-root` or set `FLYDSL_ROOT`. Numbers in the README
were taken at ROCm/FlyDSL `63eb891` (v0.2.4-26-g63eb891).

    python scripts/fly_kernel_time.py --seqlen 16384
    python scripts/fly_kernel_time.py --seqlen 16384 --causal 1     # ~half the FLOPs

`--eager-rescale` selects the fmha_v3-equivalent path; the remaining flags expose the
builder's other performance knobs, all of which default to FlyDSL's own tuned values (see
`FLASH_ATTN_FUNC_KERNEL_CONFIG` in its `tests/kernels/test_flash_attn_fwd.py`).
"""

import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = "flash_attn_dualwave_swp"
sys.path.insert(0, HERE)
import graph_timer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--flydsl-root", default=os.environ.get("FLYDSL_ROOT", "/root/FlyDSL"))
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--hq", type=int, default=64)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=16384)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument(
        "--sets", type=int, default=None, help="rotating sets (default: graph_timer's rule)"
    )
    p.add_argument("--causal", type=int, default=0)
    p.add_argument(
        "--eager-rescale",
        action="store_true",
        help="dualwave_swp_lazy_rescale=False, the fmha_v3-equivalent path",
    )
    p.add_argument("--setprio", type=int, default=1)
    p.add_argument("--stagger", type=int, default=1)
    p.add_argument("--waves-per-eu", type=int, default=2)
    p.add_argument("--daz", type=int, default=1)
    p.add_argument("--_inner", action="store_true", help=argparse.SUPPRESS)
    graph_timer.add_timing_args(p)
    return p.parse_args()


def dispatch_loop(a):
    """The part that runs under rocprofv3."""
    import torch

    sys.path.insert(0, a.flydsl_root)
    from kernels.attention.flash_attn_gfx950 import build_flash_attn_dualwave_swp_module

    dt = torch.float16 if a.dtype == "fp16" else torch.bfloat16
    launch = build_flash_attn_dualwave_swp_module(
        num_heads=a.hq,
        head_dim=a.d,
        causal=bool(a.causal),
        dtype_str="f16" if a.dtype == "fp16" else "bf16",
        waves_per_eu=a.waves_per_eu,
        daz=bool(a.daz),
        dualwave_swp_lazy_rescale=not a.eager_rescale,
        dualwave_swp_setprio=bool(a.setprio),
        dualwave_swp_enable_stagger=bool(a.stagger),
    )

    # Same rule as bench.py (graph_timer.make_sets): enough (q, k, v, o) sets to be cold, at least 8.
    elem = torch.empty(0, dtype=dt).element_size()
    per_set = 4 * a.batch * a.hq * a.seqlen * a.d * elem
    n_sets = a.sets or max(graph_timer.MIN_SETS, graph_timer.cold_sets(per_set))
    sets = []

    def mk():
        return torch.randn(a.batch, a.seqlen, a.hq, a.d, dtype=dt, device="cuda")

    for _ in range(n_sets):
        q, k, v = mk(), mk(), mk()
        sets.append((q, k, v, torch.empty_like(q)))

    # Check correctness once, so a fast-but-wrong build cannot be reported as a result.
    q, k, v, o = sets[0]
    launch(q, k, v, o, a.batch, a.seqlen)
    torch.cuda.synchronize()
    qr, kr, vr = (t.transpose(1, 2) for t in (q, k, v))
    ref = torch.nn.functional.scaled_dot_product_attention(
        qr.float(), kr.float(), vr.float(), is_causal=bool(a.causal), scale=a.d**-0.5
    )
    err = (o.transpose(1, 2).float() - ref).abs().max().item()
    print(
        f"[FlyDSL] causal={bool(a.causal)} lazy={not a.eager_rescale} "
        f"max_err={err:.2e} {'OK' if err < 1e-2 else 'MISMATCH'}",
        flush=True,
    )
    del ref, qr, kr, vr
    torch.cuda.empty_cache()

    # Back to back for the warm-up, then the window; the host stays a few dispatches ahead so
    # the queue never drains. The window's host-clock bounds select its dispatches in the trace.
    import time

    protocol = graph_timer.protocol_from_args(a)
    pending, i = [], 0

    def issue():
        nonlocal i
        q, k, v, o = sets[i % n_sets]
        launch(q, k, v, o, a.batch, a.seqlen)
        ev = torch.cuda.Event()
        ev.record()
        pending.append(ev)
        if len(pending) > 4:
            pending.pop(0).synchronize()
        i += 1

    t0 = time.monotonic()
    while time.monotonic() - t0 < protocol.warmup_s:
        issue()
    w0 = time.monotonic_ns()
    while (time.monotonic_ns() - w0) / 1e9 < protocol.window_s:
        issue()
    w1 = time.monotonic_ns()
    torch.cuda.synchronize()
    print(f"WINDOW {w0} {w1} {protocol.name} {protocol.warmup_s} {protocol.window_s}", flush=True)


def main():
    a = parse_args()
    if a._inner:
        dispatch_loop(a)
        return

    from run_perf_table import find_kernel_trace_csv

    trace = os.path.join(HERE, f".fly_kt_{os.getpid()}")
    shutil.rmtree(trace, ignore_errors=True)
    cmd = [
        "rocprofv3",
        "--kernel-trace",
        "-f",
        "csv",
        "--kernel-include-regex",
        KERNEL,
        "-d",
        trace,
        "--",
        sys.executable,
        os.path.abspath(__file__),
        "--_inner",
    ]
    cmd += [x for x in sys.argv[1:] if x != "--_inner"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if "[FlyDSL]" in line:
            print("   ", line.strip())

    csv = find_kernel_trace_csv(trace)
    if not csv:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-5:]
        sys.exit("fly_kernel_time: no kernel trace produced:\n  " + "\n  ".join(tail))
    window = [line.split() for line in proc.stdout.splitlines() if line.startswith("WINDOW ")]
    if not window:
        sys.exit("fly_kernel_time: the dispatch loop reported no window")
    _, _, _, name, warmup_s, window_s = window[-1]
    # The window on the GPU's own timeline: from warmup_s after the first dispatch starts, for
    # window_s. (FlyDSL may launch on a stream the loop's events do not throttle, so the host
    # clock need not track the GPU's.)
    import csv as csv_mod

    with open(csv) as f:
        starts = [
            int(r["Start_Timestamp"]) for r in csv_mod.DictReader(f) if KERNEL in r["Kernel_Name"]
        ]
    w0 = min(starts) + int(float(warmup_s) * 1e9)
    w1 = w0 + int(float(window_s) * 1e9)
    mean_us, med_us, count = graph_timer.trace_window_stats(csv, KERNEL, w0, w1)
    shutil.rmtree(trace, ignore_errors=True)
    if mean_us is None:
        sys.exit("fly_kernel_time: no dispatch inside the measurement window")

    # Causal skips roughly half the tiles, so charge it half the FLOPs.
    flops = 2 * (2.0 * a.batch * a.hq * a.seqlen * a.seqlen * a.d)
    if a.causal:
        flops *= 0.5
    tflops = flops / mean_us * 1e-6
    print(
        f"    mean {mean_us:.2f} us (median {med_us:.2f}) over the {count} dispatches of a "
        f"{float(window_s):g} s window "
        f"after {float(warmup_s):g} s warm-up ({name}) -> {tflops:.1f} TFLOPS"
    )
    if a.result_json:
        import json

        with open(a.result_json, "a") as f:
            f.write(
                json.dumps(
                    dict(
                        label=KERNEL,
                        protocol=name,
                        warmup_s=float(warmup_s),
                        window_s=float(window_s),
                        time_us=mean_us,
                        median_us=med_us,
                        dispatches=count,
                        flops=flops,
                        tflops=tflops,
                        causal=bool(a.causal),
                        seqlen=a.seqlen,
                    )
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
