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
"""Baseline benchmark for the FMHA (rotated 4-cluster) Gluon flash-attention
kernel, ported from AMD-Triton/gluon-kernels (kernels/cdna4/fa).

Mirrors the GEMM tutorial bench.py: correctness vs a torch reference, TFLOPS from the
tutorial's timing protocol (scripts/graph_timer.py: graph replay of back-to-back dispatches
over rotating inputs, a warm-up time, then a measurement window), a --rocprof profiler mode,
and the out-of-tree plugin hooks so the same harness can measure base / llir / llir+plugins.
"""

import argparse
import os
import sys

import torch

# The out-of-tree LLIR scheduler ships as an LLVM pass plugin. Loaded via
# LLVM_PASS_PLUGIN_PATH, it resolves LLVM symbols from libtriton at dlopen time,
# which requires libtriton in the *global* symbol scope. CPython loads
# C-extensions RTLD_LOCAL by default, so opt into RTLD_GLOBAL before the first
# `import triton`. Only takes effect when the plugin is in use.
if os.environ.get("LLVM_PASS_PLUGIN_PATH"):
    sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL)

import triton  # noqa: E402

# Out-of-tree amdgcnas peephole (post-assembly): install the amdgcn-stage hook
# when TRITON_AMDGCNAS_PLUGIN is set. Pure-Python text transform, no rebuild.
if os.environ.get("TRITON_AMDGCNAS_PLUGIN"):
    sys.path.insert(
        0,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "plugins", "amdgcnas"),
    )
    import amdgcnas_plugin  # noqa: E402
    from triton import knobs  # noqa: E402

    knobs.runtime.add_stages_inspection_hook = amdgcnas_plugin.inspect_stages_hook

# Ported FMHA kernel + shared helpers live alongside this file.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# scripts/graph_timer.py: the tutorial's timing rules (docs/benchmarking.md).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
# Select the kernel implementation: FA_MODULE=fmha_v3 (default, eager rescale) or
# fmha_v4 (lazy-rescale variant). Both expose run_gluon_attention.
import importlib  # noqa: E402

import graph_timer  # noqa: E402
from common import (
    _check_output,
    compute_flops,
    input_helper,
    sdpa_reference,
)  # noqa: E402

_FA_MODULE = os.environ.get("FA_MODULE", "fmha_v3")
run_gluon_attention = importlib.import_module(_FA_MODULE).run_gluon_attention  # noqa: E402

# Where the softmax scale is applied (SCALE_ON_Q: pre-scale Q outside the loop, so
# VEC1's per-element fma becomes a sub). Both kernels take it, but forward it only
# when the selected kernel's launcher actually accepts the parameter.
import inspect  # noqa: E402

_SCALE_ON_Q_ARG = "scale_on_q" in inspect.signature(run_gluon_attention).parameters
_LSE_ARG = "M" in inspect.signature(run_gluon_attention).parameters
_SCALE_ON_Q = True


def launch_attention(q, k, v, o, md, lse=None):
    """One dispatch. ``lse`` is the softmax-statistics buffer; without it the module allocates one
    per call, which inside a CUDA graph makes every dispatch write the same buffer."""
    kw = {"scale_on_q": _SCALE_ON_Q} if _SCALE_ON_Q_ARG else {}
    if lse is not None and _LSE_ARG:
        kw["M"] = lse
    run_gluon_attention(q, k, v, o, md, **kw)


DEVICE = triton.runtime.driver.active.get_active_torch_device()

name_to_torch_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}


# Sequence-length sweep (Q == K), the classic FA scaling axis.
SEQLENS = [1024, 2048, 4096, 8192, 16384]


def parse_args():
    p = argparse.ArgumentParser(description="FMHA rotated-4cluster attention benchmark (gfx950)")
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--layout", choices=["bhsd", "bshd"], default="bhsd")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--hq", type=int, default=64, help="number of query heads")
    p.add_argument(
        "--hk", type=int, default=64, help="number of kv heads (hq%%hk==0; hq==hk is MHA)"
    )
    p.add_argument("--d", type=int, default=128, help="head dimension")
    p.add_argument("--seqlen", type=int, default=8192, help="sequence length (default: 8192)")
    p.add_argument("--sweep", action="store_true", help="sweep all seqlens instead of a single one")
    p.add_argument(
        "--rocprof",
        action="store_true",
        help="profiler mode: instead of timing, issue --warmup-dispatches + --iters dispatches "
        "back to back for an external profiler (rocprofv3 --kernel-trace / --pmc / --att)",
    )
    p.add_argument(
        "--iters", "--n-iters", dest="iters", type=int, default=1000, help="profiler mode"
    )
    p.add_argument(
        "--warmup-dispatches",
        "--n-warmup",
        dest="warmup_dispatches",
        type=int,
        default=0,
        help="profiler mode: dispatches before --iters",
    )
    p.add_argument(
        "--scale-on-q",
        type=int,
        default=1,
        choices=[0, 1],
        help="1 (default) pre-scales Q before the loop so VEC1 does a sub; "
        "0 applies qk_scale per element inside VEC1 as an fma",
    )
    graph_timer.add_timing_args(p)
    return p.parse_args()


def make_inputs(B, HQ, HK, N_CTX, D, dtype, layout):
    q, k, v, md = input_helper(B, HQ, HK, N_CTX, N_CTX, D, dtype, layout)
    o = torch.empty_like(q)
    return q, k, v, o, md


def test_correctness(B, HQ, HK, N_CTX, D, dtype, layout):
    q, k, v, o, md = make_inputs(B, HQ, HK, N_CTX, D, dtype, layout)
    launch_attention(q, k, v, o, md)
    # sdpa_reference computes attention over the last two axes, i.e. it assumes a
    # bhsd [B, H, S, D] layout. For bshd [B, S, H, D] we must swap the H and S axes
    # before building the reference (and compare the kernel output in the same
    # frame), otherwise the reference attends over the wrong dims and every bshd
    # run spuriously reports a mismatch even though the kernel is correct.
    if layout == "bshd":
        q_ref, k_ref, v_ref = (t.transpose(1, 2) for t in (q, k, v))
        o_cmp = o.transpose(1, 2)
    else:
        q_ref, k_ref, v_ref, o_cmp = q, k, v, o
    o_ref = sdpa_reference(q_ref, k_ref, v_ref, causal=False, sm_scale=md.sm_scale)
    ok, max_diff, mean_diff = _check_output(o_cmp, o_ref)
    tag = "✅ match" if ok else "❌ MISMATCH"
    print(
        f"[FMHA] B={B} HQ={HQ} HK={HK} N={N_CTX} D={D} non-causal {layout} "
        f"{q.dtype}: {tag}  (max={max_diff:.2e} mean={mean_diff:.2e})"
    )
    return ok


def attention_sets(args, torch_dtype, N_CTX):
    """Rotating sets (graph_timer.make_sets picks the count): q, k, v from randn, the output o
    and the softmax statistics, i.e. every tensor one dispatch touches."""

    def make_set():
        q, k, v, o, md = make_inputs(
            args.batch, args.hq, args.hk, N_CTX, args.d, torch_dtype, args.layout
        )
        lse = torch.empty((args.batch, args.hq, N_CTX), device=q.device, dtype=torch.float32)
        return dict(q=q, k=k, v=v, o=o, md=md, lse=lse)

    return graph_timer.make_sets(make_set, fill="randn", n=args.sets)


def launch_set(s):
    launch_attention(s["q"], s["k"], s["v"], s["o"], s["md"], s["lse"])


def run_rocprof_iterations(args, torch_dtype, seqlens):
    for N_CTX in seqlens:
        sets = attention_sets(args, torch_dtype, N_CTX)
        # The correctness check compiled the kernel: dispatch W + 2 is the first after the warm-up.
        graph_timer.profile(sets, launch_set, args.warmup_dispatches, args.iters)
        print(
            f"[FMHA] N={N_CTX}: {args.warmup_dispatches} + {args.iters} dispatches done "
            f"({len(sets)} rotating set(s))"
        )


def main():
    args = parse_args()
    global _SCALE_ON_Q
    _SCALE_ON_Q = bool(args.scale_on_q)
    if not _SCALE_ON_Q and not _SCALE_ON_Q_ARG:
        print(f"Error: {_FA_MODULE} has no scale_on_q parameter")
        sys.exit(2)
    torch_dtype = name_to_torch_dtype[args.dtype]
    seqlens = SEQLENS if args.sweep else [args.seqlen]

    # 1) Correctness vs the memory-efficient torch SDPA reference (non-causal).
    for N_CTX in seqlens:
        test_correctness(args.batch, args.hq, args.hk, N_CTX, args.d, torch_dtype, args.layout)

    # 2) Rocprof mode: cold, external timing.
    if args.rocprof:
        run_rocprof_iterations(args, torch_dtype, seqlens)
        return

    # 3) Timing (non-causal): graph replay, warm-up, measurement window.
    protocol = graph_timer.protocol_from_args(args)
    print(
        f"\nFMHA rotated-4cluster attention | module={_FA_MODULE} B={args.batch} HQ={args.hq} "
        f"HK={args.hk} D={args.d} layout={args.layout} dtype={args.dtype} non-causal"
    )
    for N_CTX in seqlens:
        sets = attention_sets(args, torch_dtype, N_CTX)
        result = graph_timer.measure(
            sets,
            launch_set,
            protocol,
            flops=compute_flops(args.batch, args.hq, N_CTX, N_CTX, args.d, False),
            dtype=args.dtype,
            label=f"{_FA_MODULE} N={N_CTX}",
        )
        result.update(
            kernel="gluon_attn_fwd",
            module=_FA_MODULE,
            batch=args.batch,
            hq=args.hq,
            hk=args.hk,
            seqlen=N_CTX,
            d=args.d,
            layout=args.layout,
        )
        graph_timer.print_result(result, args.result_json)
        sets = None  # free the sets
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
