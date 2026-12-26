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

import argparse
import functools
import os
import sys

import torch
import triton

# Out-of-tree amdgcnas peephole (post-assembly): install the amdgcn-stage hook
# when TRITON_AMDGCNAS_PLUGIN is set. Pure-Python text transform, no rebuild.
if os.environ.get("TRITON_AMDGCNAS_PLUGIN"):
    sys.path.insert(
        0,
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "..",
            "..",
            "plugins",
            "amdgcnas",
        ),
    )
    import amdgcnas_plugin
    from triton import knobs

    knobs.runtime.add_stages_inspection_hook = amdgcnas_plugin.inspect_stages_hook

# Put the shared kernels/gemm/utils/ on the path so the kernel's
# `from common import get_pids` resolves to the shared helper.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils"))
# scripts/graph_timer.py: the tutorial's timing rules (docs/benchmarking.md).
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "scripts")
)
import graph_timer  # noqa: E402
from matmul_kernel import matmul as _matmul  # noqa: E402

DEVICE = triton.runtime.driver.active.get_active_torch_device()

name_to_torch_type = {"fp16": torch.float16, "bf16": torch.bfloat16}


def get_x_vals():
    return [
        (4096, 4096, 1024),
        (4096, 4096, 2048),
        (4096, 4096, 3072),
        (4096, 4096, 4096),
        (4096, 4096, 8192),
        (4096, 4096, 16384),
        (4096, 4096, 32768),
    ]


def get_gemm_sizes(selected_k=None):
    sizes = get_x_vals()

    if selected_k is None:
        return sizes

    filtered = [s for s in sizes if s[2] == selected_k]

    if not filtered:
        raise ValueError(
            f"No GEMM size found with K={selected_k}. "
            f"Available K values: {[k for _, _, k in sizes]}"
        )

    return filtered


def parse_args():

    parser = argparse.ArgumentParser(description="GEMM benchmark")
    parser.add_argument("--K", type=int, default=None, help="Select GEMM problem size with given K")
    parser.add_argument(
        "--dtype",
        nargs="+",
        choices=["fp16", "bf16"],
        default=None,
        help="Data type(s) to benchmark (default: fp16 bf16)",
    )
    parser.add_argument(
        "--rocprof",
        action="store_true",
        help="Profiler mode: instead of timing, issue --warmup-dispatches + --iters eager dispatches "
        "back to back for an external profiler (rocprofv3 --pmc / --att / --kernel-trace).",
    )
    parser.add_argument(
        "--iters", type=int, default=1000, help="profiler mode: dispatches after the warm-up"
    )
    parser.add_argument(
        "--warmup-dispatches",
        type=int,
        default=0,
        help="profiler mode: dispatches before the --iters ones (see graph_timer.profile)",
    )
    parser.add_argument(
        "--schedule-hint",
        default=None,
        help='Triton schedule_hint compile option for the kernel ("" turns the MFMA scheduler '
        "off; default: the kernel's own choice, see matmul() in matmul_kernel.py)",
    )
    graph_timer.add_timing_args(parser)
    return parser.parse_args()


def test_correctness(matmul, gemm_sizes):
    torch_dtype = torch.float16

    for M, N, K in gemm_sizes:
        a = torch.rand((M, K), device=DEVICE, dtype=torch_dtype) - 0.5
        b = torch.rand((N, K), device=DEVICE, dtype=torch_dtype).T - 0.5
        a = a.to(torch.float8_e5m2)
        b = b.to(torch.float8_e5m2)
        triton_output = matmul(a, b)
        torch_output = torch.matmul(a.to(torch.float16), b.to(torch.float16))
        if torch.allclose(triton_output, torch_output, atol=1e-1, rtol=0):
            print(f"[a8w8] {M=} {N=} {K=} dtype=f8: ✅ Triton and Torch match")
        else:
            print(f"[a8w8] {M=} {N=} {K=} dtype=f8: ❌ Triton and Torch differ")


def set_maker(M, N, K):
    """One rotating set: BF8 (e5m2) a and b from randn, and the fp16 output."""

    def make_set():
        return dict(
            a=torch.randn((M, K), device=DEVICE, dtype=torch.float16).to(torch.float8_e5m2),
            b=torch.randn((N, K), device=DEVICE, dtype=torch.float16).T.to(torch.float8_e5m2),
            c=torch.empty((M, N), device=DEVICE, dtype=torch.float16),
        )

    return make_set


def main():
    args = parse_args()
    matmul = _matmul
    if args.schedule_hint is not None:
        matmul = functools.partial(matmul, schedule_hint=args.schedule_hint)

    gemm_sizes = get_gemm_sizes(args.K)

    test_correctness(matmul, gemm_sizes)

    protocol = graph_timer.protocol_from_args(args)
    for M, N, K in gemm_sizes:
        sets = graph_timer.make_sets(set_maker(M, N, K), fill="randn->e5m2", n=args.sets)

        def launch(s):
            matmul(s["a"], s["b"], c=s["c"])

        label = f"a8w8_kernel {M}x{N}x{K} f8"
        if args.rocprof:
            graph_timer.profile(sets, launch, args.warmup_dispatches, args.iters)
            print(
                f"[{label}] profiler mode: {args.warmup_dispatches} + {args.iters} dispatches "
                f"over {len(sets)} rotating sets done"
            )
        else:
            result = graph_timer.measure(
                sets, launch, protocol, flops=2 * M * N * K, dtype="fp8", label=label
            )
            result.update(kernel="a8w8_kernel", M=M, N=N, K=K)
            graph_timer.print_result(result, args.result_json)
        sets = None  # free the sets before the next shape
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
