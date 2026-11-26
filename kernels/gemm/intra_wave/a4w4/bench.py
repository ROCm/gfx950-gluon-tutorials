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
import importlib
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

# Put the shared kernels/gemm/utils/ on the path so each version's
# `from common import get_pids` resolves to the shared helper.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "utils"))
# scripts/graph_timer.py: the tutorial's timing rules (docs/benchmarking.md).
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "scripts")
)
import graph_timer  # noqa: E402

# Map --version flag to subdirectory name. Each version directory exports a
# `matmul(a_fp4, b_fp4, a_scales, b_scales)` callable from `matmul_kernel`.
VERSION_MAP = {
    0: "v0_sliceN",
    1: "v1_sliceMN",
}

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# Note this is specified by the HW and cannot be changed.
SCALE_GROUP_SIZE = 32


def mxfp4_to_f32(x):
    """Unpack MXFP4 (e2m1) values from packed uint8 to float32."""
    # Each uint8 holds 2 FP4 values: low nibble and high nibble
    x = x.repeat_interleave(2, dim=1)
    x[:, ::2] = x[:, ::2] & 0xF
    x[:, 1::2] = x[:, 1::2] >> 4
    mxfp4_list = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
    mxfp4_in_f32 = torch.tensor(mxfp4_list, dtype=torch.float32, device=x.device)
    return mxfp4_in_f32[x.long()]


def e8m0_to_f32(x):
    """Convert e8m0 scale values to float32."""
    x_fp32 = 2 ** (x.to(torch.float32) - 127)
    x_fp32[x == 255] = float("nan")  # 255 in E8M0 is reserved for NaNs
    return x_fp32


FILL = "uniform fp4 codes, e8m0 scales 2^-3..2^0"


def generate_mxfp4_inputs(M, N, K):
    """Generate random MXFP4 packed tensors and e8m0 scales.

    Returns:
        a_fp4: (M, K//2) uint8 — packed MXFP4 activations
        b_fp4: (N, K//2) uint8 — packed MXFP4 weights (N,K//2 layout)
        a_scales: (M, K//32) uint8 — e8m0 scales for A
        b_scales: (N, K//32) uint8 — e8m0 scales for B
    """
    torch.manual_seed(42)

    # Generate random FP4 values packed in uint8
    # Each uint8 = (high_nibble << 4) | low_nibble, nibble values 0-15
    a_low = torch.randint(0, 16, (M, K // 2), dtype=torch.uint8)
    a_high = torch.randint(0, 16, (M, K // 2), dtype=torch.uint8)
    a_fp4 = (a_high << 4 | a_low).to(device=DEVICE)

    b_low = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8, device=DEVICE)
    b_high = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8, device=DEVICE)
    b_fp4 = b_low | b_high << 4

    # Generate e8m0 scales: values near 127 (=1.0 with bias 127)
    # Range [124, 128) gives scales 2^(-3) to 2^(0)
    M_pad = (M + 255) // 256 * 256
    a_scales = torch.randint(
        124, 128, (K // SCALE_GROUP_SIZE, M_pad), dtype=torch.uint8, device=DEVICE
    ).T[:M]
    b_scales = torch.randint(
        124, 128, (K // SCALE_GROUP_SIZE, N), dtype=torch.uint8, device=DEVICE
    ).T

    return a_fp4, b_fp4, a_scales, b_scales


def torch_reference(a_fp4, b_fp4, a_scales, b_scales, dtype=torch.bfloat16):
    """Compute reference GEMM by dequantizing MXFP4 to float32."""
    # Dequantize A and B
    a_f32 = mxfp4_to_f32(a_fp4)
    b_f32 = mxfp4_to_f32(b_fp4)

    # Expand scales: (M, K//32) -> (M, K) via repeat_interleave
    a_scales_f32 = e8m0_to_f32(a_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=1))
    b_scales_f32 = e8m0_to_f32(b_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=1))

    # Scale the dequantized values
    a_f32 = a_f32 * a_scales_f32
    b_f32 = b_f32 * b_scales_f32

    # Compute GEMM: A(M,K) @ B(N,K).T = C(M,N)
    return torch.mm(a_f32, b_f32.T).to(dtype)


def get_x_vals():
    return [
        (4096, 4096, 1024),
        (4096, 4096, 2048),
        (4096, 4096, 3072),
        (4096, 4096, 4096),
        (4096, 4096, 8192),
        (4096, 4096, 16384),
        (4096, 4096, 32768),
        (4096, 4096, 65536),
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
    parser = argparse.ArgumentParser(description="MXFP4 GEMM benchmark")
    parser.add_argument("--K", type=int, default=None, help="Select GEMM problem size with given K")
    parser.add_argument(
        "--version",
        type=int,
        default=max(VERSION_MAP),
        choices=sorted(VERSION_MAP),
        help=f"Kernel version to benchmark (default: {max(VERSION_MAP)})",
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


def test_correctness(matmul, gemm_sizes, version_dir):
    for M, N, K in gemm_sizes:
        a_fp4, b_fp4, a_scales, b_scales = generate_mxfp4_inputs(M, N, K)

        # Kernel expects B as (N, K//2) row-major (K-contiguous)
        triton_output = matmul(a_fp4, b_fp4, a_scales, b_scales)

        # Reference: dequantize and compute in float32
        torch_output = torch_reference(a_fp4, b_fp4, a_scales, b_scales, dtype=torch.bfloat16)

        if torch.allclose(triton_output, torch_output, atol=1e-1, rtol=0):
            print(f"[{version_dir}] {M=} {N=} {K=}: Triton and Torch match")
        else:
            max_diff = (triton_output - torch_output).abs().max().item()
            print(
                f"[{version_dir}] {M=} {N=} {K=}: Triton and Torch differ (max_diff={max_diff:.4f})"
            )


def set_maker(M, N, K):
    """One rotating set: MXFP4 a and b with their e8m0 scales, and the bf16 output."""

    def make_set():
        a_fp4, b_fp4, a_scales, b_scales = generate_mxfp4_inputs(M, N, K)
        c = torch.empty((M, N), device=DEVICE, dtype=torch.bfloat16)
        return dict(a=a_fp4, b=b_fp4, a_scales=a_scales, b_scales=b_scales, c=c)

    return make_set


def main():
    args = parse_args()

    version_dir = VERSION_MAP[args.version]
    module = importlib.import_module(f"{version_dir}.matmul_kernel")
    matmul = module.matmul
    if args.schedule_hint is not None:
        matmul = functools.partial(matmul, schedule_hint=args.schedule_hint)

    gemm_sizes = get_gemm_sizes(args.K)

    test_correctness(matmul, gemm_sizes, version_dir)

    protocol = graph_timer.protocol_from_args(args)
    for M, N, K in gemm_sizes:
        sets = graph_timer.make_sets(set_maker(M, N, K), fill=FILL, n=args.sets)

        def launch(s):
            matmul(s["a"], s["b"], s["a_scales"], s["b_scales"], c=s["c"])

        label = f"{version_dir} {M}x{N}x{K} mxfp4"
        if args.rocprof:
            graph_timer.profile(sets, launch, args.warmup_dispatches, args.iters)
            print(
                f"[{label}] profiler mode: {args.warmup_dispatches} + {args.iters} dispatches "
                f"over {len(sets)} rotating sets done"
            )
        else:
            result = graph_timer.measure(
                sets, launch, protocol, flops=2 * M * N * K, dtype="fp4", label=label
            )
            result.update(kernel=version_dir, M=M, N=N, K=K)
            graph_timer.print_result(result, args.result_json)
        sets = None  # free the sets before the next shape
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
