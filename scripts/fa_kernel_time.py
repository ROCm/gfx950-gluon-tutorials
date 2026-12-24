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
# copies of the Software, and to permit passthrough of the same, subject to the
# following conditions:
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

"""Kernel-time TFLOPS for the flash-attention kernels, timed like every GEMM.

This script runs ``kernels/attention/bench.py`` at the FA shape and prints the result with the
FA FLOP count (2 GEMMs of B*HQ*M*N*D). The timing is ``bench.py``'s (``scripts/graph_timer.py``,
``docs/benchmarking.md``): a CUDA graph of back-to-back dispatches over rotating (q, k, v, o,
softmax statistics) sets is replayed for a 0.25 s warm-up and then a 1 s window, and the result is
the mean time per dispatch from one event pair around the window. ``--kernel-trace`` adds a
second run under ``rocprofv3 --kernel-trace`` (no serialization) as a cross-check. ``--att``
adds an ATT run of the same command that traces the dispatch in the middle of the window and
reports the in-loop MFMA efficiency per SIMD (two waves share a SIMD), the fraction of the kernel
spent in the loop and the cycles per loop iteration (``docs/benchmarking.md`` §5.1).

It used to average the last 100 of 1000 dispatches of a ``rocprofv3`` trace with
``AMD_SERIALIZE_KERNEL=3``, which puts an idle gap before every dispatch and so measures the
kernel at a different clock than back to back.

Example (fmha_v4 at the tutorial shape, plugin stack enabled):

    FA_MODULE=fmha_v4 \\
    DISABLE_LLVM_OPT=disable-machine-sink \\
    LLVM_PASS_PLUGIN_PATH=$PWD/plugins/llir_scheduler/libLlirSched.so \\
    python scripts/fa_kernel_time.py --batch 32 --hq 8 --hk 8 --seqlen 8192
"""

import argparse
import os
import sys

KERNEL_NAME = "gluon_attn_fwd"
WAVES_PER_SIMD = 2  # waves_per_eu=2: process_json.py measures one wave's MFMA-cycle fraction
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTENTION_DIR = os.path.join(REPO_ROOT, "kernels", "attention")

# Share the GEMM path's timing driver, so FA and GEMM numbers mean the same thing. Neither
# module imports torch/triton at import time, so this stays a light driver.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graph_timer  # noqa: E402
from run_perf_table import run_att_steady, run_timing  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Kernel-time TFLOPS for FA (gfx950)")
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--layout", choices=["bhsd", "bshd"], default="bhsd")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--hq", type=int, default=64)
    p.add_argument("--hk", type=int, default=64)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=16320)
    p.add_argument(
        "--scale-on-q",
        type=int,
        default=1,
        choices=[0, 1],
        help="0 applies qk_scale per element inside VEC1 instead of pre-scaling Q",
    )
    graph_timer.add_window_args(p)
    p.add_argument(
        "--kernel-trace",
        action="store_true",
        help="cross-check: a second run under rocprofv3 --kernel-trace, mean over its window",
    )
    p.add_argument(
        "--trace-dir",
        default=None,
        help="directory for the rocprofv3 trace; it goes in a fa_kernel_time_trace subdirectory, "
        "which is replaced (default: kernels/attention)",
    )
    p.add_argument("--keep-trace", action="store_true")
    p.add_argument(
        "--att",
        action="store_true",
        help="an ATT run of the same command on the dispatch in the middle of the window: "
        "in-loop MFMA efficiency, loop fraction, cycles per iteration (needs the ATT decoder)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    bench_args = [
        "--dtype",
        args.dtype,
        "--layout",
        args.layout,
        "--batch",
        str(args.batch),
        "--hq",
        str(args.hq),
        "--hk",
        str(args.hk),
        "--d",
        str(args.d),
        "--seqlen",
        str(args.seqlen),
        "--scale-on-q",
        str(args.scale_on_q),
    ]
    # A subdirectory of its own: run_timing replaces the trace directory it is given.
    trace_dir = os.path.join(args.trace_dir or ATTENTION_DIR, "fa_kernel_time_trace")

    print(
        f"FA kernel-time TFLOPS | module={os.environ.get('FA_MODULE', 'fmha_v3')} "
        f"B={args.batch} HQ={args.hq} HK={args.hk} N={args.seqlen} D={args.d} "
        f"{args.dtype} {args.layout} non-causal"
    )
    result, trace_us = run_timing(
        ATTENTION_DIR,
        bench_args,
        os.environ.copy(),
        graph_timer.window_cli(args),
        trace_kernel=KERNEL_NAME if args.kernel_trace else None,
        trace_dir=trace_dir,
        keep_trace=args.keep_trace,
    )
    if result is None:
        sys.exit(1)

    print(f"\n  {'source':<14} {'us/dispatch':>12} {'TFLOPS':>9}")
    print(f"  {'graph replay':<14} {result['time_us']:>12.2f} {result['tflops']:>9.1f}")
    if trace_us:
        tf = result["flops"] / trace_us * 1e-6
        print(f"  {'kernel trace':<14} {trace_us:>12.2f} {tf:>9.1f}")
    gpu = result["gpu"]
    cond = f"{result['warmup_s']:g} s warm-up + {result['window_s']:g} s window, GPU {gpu['bdf']}"
    if result["power_w"] is not None:
        cond += f", {result['power_w']:.0f} W, {result['clock_mhz']:.0f} MHz in the window"
    print(f"  measured under: {cond}")
    if args.kernel_trace and args.keep_trace:
        print(f"  kernel trace kept in {trace_dir}")
    if args.att:
        att = run_att_steady(
            ATTENTION_DIR,
            KERNEL_NAME,
            bench_args,
            os.environ.copy(),
            result,
            "fa",
            graph_timer.window_cli(args),
            summary=True,
        )
        if att is None:
            sys.exit(1)
        per_wave = float(att["mfma efficiency"].rstrip("%"))
        print(
            f"  ATT, dispatch {att['dispatch']}: in-loop MFMA efficiency "
            f"{per_wave * WAVES_PER_SIMD:.1f}% per SIMD (per wave {per_wave:.2f}% x "
            f"{WAVES_PER_SIMD}), {att['loop_ratio']} of the kernel in the loop, "
            f"{att['average_iteration_duration']:.0f} cycles per iteration"
        )


if __name__ == "__main__":
    main()
