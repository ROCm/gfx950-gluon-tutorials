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

"""Time ROCm/FlyDSL's flash attention the way `fa_kernel_time.py` times ours.

The comparison in `kernels/attention/README.md` §8 is only meaningful if both sides are
measured the same way, and the default FlyDSL benchmark is not: a shallower averaging
window leaves the kernel in its start-up transient, so the reported number depends on the
state the GPU was in when the run started. This script uses the tutorial's rules
(`scripts/graph_timer.py`, `docs/benchmarking.md`): back-to-back dispatches over rotating
inputs for a 0.25 s warm-up, then a 1 s window. FlyDSL's launcher is not known to be
capturable in a CUDA graph, so the dispatches are issued eagerly (at ~ms per FA dispatch the
launch is hidden by the queue) and timed by `rocprofv3 --kernel-trace`, without
serialization: the result is the mean kernel time of the dispatches that start inside the
window.

Needs a FlyDSL checkout; pass `--flydsl-root` or set `FLYDSL_ROOT`. Numbers in the README
were taken at ROCm/FlyDSL `63eb891` (v0.2.4-26-g63eb891).

    python scripts/fly_kernel_time.py --seqlen 16384
    python scripts/fly_kernel_time.py --seqlen 16384 --causal 1     # ~half the FLOPs

`--att` adds an ATT run of the same dispatch loop that traces the dispatch in the middle of the
window, for the in-loop MFMA efficiency, loop fraction and cycles per iteration
(`fa_kernel_time.py --att` reports the same for ours).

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
    p.add_argument(
        "--att",
        action="store_true",
        help="also trace the dispatch in the middle of the window with ATT (needs the decoder)",
    )
    p.add_argument("--_inner", action="store_true", help=argparse.SUPPRESS)
    graph_timer.add_timing_args(p, timeline=False)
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

    # Same sets as bench.py: enough (q, k, v, o) sets to be cold, at least 8, within free memory.
    def mk():
        return torch.randn(a.batch, a.seqlen, a.hq, a.d, dtype=dt, device="cuda")

    def make_set():
        q, k, v = mk(), mk(), mk()
        return (q, k, v, torch.empty_like(q))

    sets = graph_timer.make_sets(make_set, fill="randn", n=a.sets)
    n_sets = len(sets)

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
    # the queue never drains. The parent places the window on the trace's own timeline.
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
    while time.monotonic() - t0 < protocol.warmup_s + protocol.window_s:
        issue()
    torch.cuda.synchronize()
    # The last field: dispatches before the loop (the correctness check), skipped by the parent.
    print(f"WINDOW {protocol.warmup_s} {protocol.window_s} 1", flush=True)


def run_att(inner, before_loop, warmup_s, window_s, mean_us):
    """ATT on the dispatch in the middle of the window, in a run of the same dispatch loop.

    The loop is paced by the host clock, so the dispatch that falls mid-window follows from the
    mean kernel time just measured (as ``graph_timer.att_dispatch`` does for bench.py). Only that
    dispatch is serialized; read its cycle counts, not its duration.
    """
    import json
    import math

    from run_perf_table import parse_att_summary

    dispatch = before_loop + math.ceil((warmup_s + window_s / 2) * 1e6 / mean_us) + 1
    work = os.path.join(HERE, f".fly_att_{os.getpid()}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    job = {
        "kernel_include_regex": KERNEL,
        "kernel_exclude_regex": "",
        "kernel_iteration_range": f"[{dispatch}]",
        "advanced_thread_trace": True,
        "att_target_cu": 0,
        "att_shader_engine_mask": "0xF",
        "att_simd_select": "0xF",
        "att_buffer_size": "0x60000000",
    }
    with open(os.path.join(work, "att_matmul.json"), "w") as f:
        json.dump({"jobs": [job]}, f, indent=4)
    cmd = [sys.executable, os.path.join(HERE, "run_att.py"), "--att-output", "tmp", *inner]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=work)
    att = parse_att_summary(proc.stdout + "\n" + proc.stderr)
    shutil.rmtree(work, ignore_errors=True)
    if proc.returncode != 0 or att is None:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-5:]
        sys.exit("fly_kernel_time: ATT run failed:\n  " + "\n  ".join(tail))
    per_wave = float(att["mfma efficiency"].rstrip("%"))
    print(
        f"    ATT, dispatch {dispatch}: in-loop MFMA efficiency {per_wave * 2:.1f}% per SIMD "
        f"(per wave {per_wave:.2f}% x 2), {att['loop_ratio']} of the kernel in the loop, "
        f"{att['average_iteration_duration']:.0f} cycles per iteration"
    )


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
    ]
    inner = [sys.executable, os.path.abspath(__file__), "--_inner"]
    inner += [x for x in sys.argv[1:] if x not in ("--_inner", "--att")]
    inner += ["--flydsl-root", os.path.abspath(a.flydsl_root)]  # the ATT run has its own cwd
    cmd += inner[1:]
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
    _, warmup_s, window_s, before_loop = window[-1]
    # The window on the GPU's own timeline: from warmup_s after the loop's first dispatch starts
    # (the correctness check before it is skipped), for window_s. (FlyDSL may launch on a stream
    # the loop's events do not throttle, so the host clock need not track the GPU's.)
    import csv as csv_mod

    with open(csv) as f:
        starts = sorted(
            int(r["Start_Timestamp"]) for r in csv_mod.DictReader(f) if KERNEL in r["Kernel_Name"]
        )
    if len(starts) <= int(before_loop):
        sys.exit("fly_kernel_time: the trace has no dispatch of the loop")
    w0 = starts[int(before_loop)] + int(float(warmup_s) * 1e9)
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
        f"after {float(warmup_s):g} s warm-up -> {tflops:.1f} TFLOPS"
    )
    if a.att:
        run_att(inner, int(before_loop), float(warmup_s), float(window_s), mean_us)
    if a.result_json:
        import json

        with open(a.result_json, "a") as f:
            f.write(
                json.dumps(
                    dict(
                        label=KERNEL,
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
