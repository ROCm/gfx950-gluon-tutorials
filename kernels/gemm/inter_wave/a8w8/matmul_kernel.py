##############################################################################
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
##############################################################################

"""
a8w8_kernel -- 8-wave warp-pipeline BF8 (e5m2) GEMM, M/N-sliced (sliceMN, BLOCK_K=128).

This is the a8w8 (8-bit) analogue of inter_wave/a16w16. The
structure -- 8 warps ([2,4] = 2 waves/SIMD), the 2x2 [128x128] quadrant slicing
with four separate double-buffered LDS allocations, the warp_pipeline_stage
wave-level schedule, no-AGPR, and the quadrant-major epilogue with direct
stores -- is copied verbatim from the fp16 8-wave kernel. Only the numerics
change from 16-bit to 8-bit:

  * operands are BF8 (float8_e5m2), 1 byte each;
  * BLOCK_K = 128 (vs 64 for fp16), so the K-step packs the same 128 bytes /
    row into LDS;
  * MFMA is `mfma_scaled(..., "e5m2", ..., "e5m2")` with instr_shape
    [16,16,128] and k_width=32 (vs mfma / [16,16,32] / k_width=8 for fp16);
    scales are None (plain BF8 GEMM, no per-block scale);
  * output C is fp16.

The 8-wave global-load layouts are the 4-wave a8w8 layouts with one register
base promoted to a third warp base (the extra warp dim, since warpsPerCTA goes
[2,2] -> [2,4]). The padded shared layouts are warp-independent and reused
verbatim from the 4-wave a8w8 kernel.
"""

import torch
import triton
import triton.language as tl
from common import (
    get_half_starts,
    get_pids,
    get_pids_blocks,
    get_pids_magic,
    group_div_magic,
    tile_block,
    tile_mapping,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import warp_pipeline_stage
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 128

NUM_WARPS = 8
WARPS_M = 2
WARPS_N = 4

NUM_XCDS = 8

MIN_K = 4 * BLOCK_K
KERNEL_NAME = "a8w8_kernel"


@gluon.jit
def _unpermute_n(x, layout: gl.constexpr):
    """Undo the B-column permutation sigma on a 128-column accumulator quadrant: T[m, n] -> T[m, sigma(n)].

    With warps_per_cta=[2, 4] the MFMA accumulator's only column register bit above n2 is n64.
    sigma moves n64 to bit 2 and n4 n8 n16 n32 up one place: (n32 n16 n8 n4 n64 n2 n1). Splitting N
    into its 7 bits and permuting them only renames registers, so together with `layout` (the MFMA
    accumulator layout with its N bits relabeled the same way) this compiles to no instructions.
    """
    BM: gl.constexpr = x.shape[0]
    gl.static_assert(x.shape[1] == 128, "sigma is defined for 128-column quadrants")
    y = gl.reshape(x, [BM, 2, 2, 2, 2, 2, 2, 2])
    y = gl.permute(y, [0, 2, 3, 4, 5, 1, 6, 7])
    y = gl.reshape(y, [BM, 128])
    return gl.convert_layout(y, layout)


@gluon.jit
def a8w8_kernel(
    a_ptr,
    b_ptr,
    c_ptr,  #
    M,
    N,
    K,  #
    stride_am,
    stride_ak,  #
    stride_bk,
    stride_bn,  #
    stride_cm,
    stride_cn,  #
    MAGIC,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,  #
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,  #
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    USE_MAGIC: gl.constexpr,
    TILE_BLOCK: gl.constexpr,
    SPLIT_A: gl.constexpr,
    SPLIT_B: gl.constexpr,
):
    if TILE_BLOCK is not None:
        pid_m, pid_n = get_pids_blocks(N, MAGIC, BLOCK_N, NUM_XCDS, GROUP_SIZE_M, TILE_BLOCK)
    elif USE_MAGIC:
        pid_m, pid_n = get_pids_magic(N, MAGIC, BLOCK_M, BLOCK_N, GRID_MN, NUM_XCDS, GROUP_SIZE_M)
    else:
        pid_m, pid_n = get_pids(M, N, BLOCK_M, BLOCK_N, GRID_MN, NUM_XCDS, GROUP_SIZE_M)
    # Which half of A and of B this workgroup loads first: "top" and "left" below mean the first half,
    # which is the tile's second one for some workgroups (a16w16/v9 README section 4).
    m_top, m_bot, n_left, n_right = get_half_starts(
        pid_m, pid_n, BLOCK_M, BLOCK_N, SPLIT_A, SPLIT_B
    )

    # ---- 8-wave global-load layouts (4-wave a8w8 + 1 extra warp dim) ----
    # A half-M tile [BLOCK_M//2, BLOCK_K] = [128, 128]; warps tile M (3 bits = 8 warps).
    gLoadLayoutA: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [8, 0]],
        lane_bases=[[0, 16], [0, 32], [0, 64], [16, 0], [32, 0], [64, 0]],
        warp_bases=[[1, 0], [2, 0], [4, 0]],
        block_bases=[],
        shape=[BLOCK_M // 2, BLOCK_K],
    )
    # B half-N tile [BLOCK_K, BLOCK_N//2] = [128, 128]; warps tile N (3 bits = 8 warps).
    gLoadLayoutB: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [0, 16], [0, 32], [0, 64]],
        warp_bases=[[0, 1], [0, 2], [0, 4]],
        block_bases=[],
        shape=[BLOCK_K, BLOCK_N // 2],
    )

    # ---- padded shared layouts (storage pattern; warp-independent, reused from 4-wave a8w8) ----
    sharedLayoutA: gl.constexpr = gl.PaddedSharedLayout(
        [[1024, 16], [2048, 32]],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [64, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [],
        [BLOCK_M // 2, BLOCK_K],
    )
    sharedLayoutB: gl.constexpr = gl.PaddedSharedLayout(
        [[1024, 16], [2048, 32]],
        [
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [32, 0],
            [64, 0],
            [0, 16],
            [0, 32],
            [0, 64],
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
        ],
        [],
        [BLOCK_K, BLOCK_N // 2],
    )

    mfmaLayout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dotOpLayoutA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfmaLayout, k_width=32)
    dotOpLayoutB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfmaLayout, k_width=32)

    nBuffers: gl.constexpr = 2
    smemA_top = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [nBuffers, BLOCK_M // 2, BLOCK_K], sharedLayoutA
    )
    smemA_bot = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [nBuffers, BLOCK_M // 2, BLOCK_K], sharedLayoutA
    )
    smemB_left = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [nBuffers, BLOCK_K, BLOCK_N // 2], sharedLayoutB
    )
    smemB_right = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [nBuffers, BLOCK_K, BLOCK_N // 2], sharedLayoutB
    )

    offs_am = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, gLoadLayoutA))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gLoadLayoutA))
    offs_bn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, gLoadLayoutB))
    # Load B's columns in the order sigma(n) = bits (n32 n16 n8 n4 n64 n2 n1) of n: after the epilogue
    # undoes sigma (_unpermute_n) each lane holds 8 consecutive C columns (one 16 B store).
    offs_bn = (offs_bn & 0b0000011) | ((offs_bn & 0b0111100) << 1) | ((offs_bn & 0b1000000) >> 4)
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gLoadLayoutB))

    a_base = a_ptr + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + pid_n * BLOCK_N * stride_bn

    a_offsets = offs_am[:, None] * stride_am + offs_ak[None, :] * stride_ak
    a_top_offsets = a_offsets + m_top * stride_am
    a_bot_offsets = a_offsets + m_bot * stride_am
    b_offsets = offs_bk[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    b_left_offsets = b_offsets + n_left * stride_bn
    b_right_offsets = b_offsets + n_right * stride_bn

    a_top_offsets_next = a_top_offsets + BLOCK_K * stride_ak
    a_bot_offsets_next = a_bot_offsets + BLOCK_K * stride_ak
    b_left_offsets_next = b_left_offsets + BLOCK_K * stride_bk
    b_right_offsets_next = b_right_offsets + BLOCK_K * stride_bk

    acc_tl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_bl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_tr = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_br = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)

    iterMax = gl.cdiv(K, BLOCK_K)

    # ---- Prologue: prefetch K-steps 0,1 into buffers 0,1 (8 commits) ----
    cdna4_async.buffer_load_to_shared(smemB_left.index(0), b_base, b_left_offsets)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(smemA_top.index(0), a_base, a_top_offsets)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(smemA_bot.index(0), a_base, a_bot_offsets)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(smemB_right.index(0), b_base, b_right_offsets)
    cdna4_async.commit_group()

    cdna4_async.buffer_load_to_shared(smemB_left.index(1), b_base, b_left_offsets_next)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(smemA_top.index(1), a_base, a_top_offsets_next)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(smemA_bot.index(1), a_base, a_bot_offsets_next)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(smemB_right.index(1), b_base, b_right_offsets_next)
    cdna4_async.commit_group()

    a_base += BLOCK_K * stride_ak * 2
    b_base += BLOCK_K * stride_bk * 2

    cdna4_async.wait_group(6)
    b_left = smemB_left.index(0).load(dotOpLayoutB)
    a_top = smemA_top.index(0).load(dotOpLayoutA)

    gl.assume(iterMax > 3)

    # ---- Main loop (2x unrolled): 8 (mfma + LR + AC) regions ----
    for k in tl.range(0, iterMax - 2, 2):
        # --- sub-iter 0 (buffer 0) ---
        cdna4_async.wait_group(5)
        with warp_pipeline_stage("mfma", priority=0):
            acc_tl = gl.amd.cdna4.mfma_scaled(a_top, None, "e5m2", b_left, None, "e5m2", acc_tl)
        with warp_pipeline_stage("mem", priority=1):
            a_bot = smemA_bot.index(0).load(dotOpLayoutA)
            cdna4_async.buffer_load_to_shared(smemB_left.index(0), b_base, b_left_offsets)
            cdna4_async.commit_group()

        cdna4_async.wait_group(5)
        with warp_pipeline_stage("mfma", priority=0):
            acc_bl = gl.amd.cdna4.mfma_scaled(a_bot, None, "e5m2", b_left, None, "e5m2", acc_bl)
        with warp_pipeline_stage("mem", priority=1):
            b_right = smemB_right.index(0).load(dotOpLayoutB)
            cdna4_async.buffer_load_to_shared(smemA_top.index(0), a_base, a_top_offsets)
            cdna4_async.commit_group()

        cdna4_async.wait_group(5)
        with warp_pipeline_stage("mfma", priority=0):
            acc_tr = gl.amd.cdna4.mfma_scaled(a_top, None, "e5m2", b_right, None, "e5m2", acc_tr)
        with warp_pipeline_stage("mem", priority=1):
            b_left = smemB_left.index(1).load(dotOpLayoutB)
            cdna4_async.buffer_load_to_shared(smemA_bot.index(0), a_base, a_bot_offsets)
            cdna4_async.commit_group()

        cdna4_async.wait_group(5)
        with warp_pipeline_stage("mfma", priority=0):
            acc_br = gl.amd.cdna4.mfma_scaled(a_bot, None, "e5m2", b_right, None, "e5m2", acc_br)
        with warp_pipeline_stage("mem", priority=1):
            a_top = smemA_top.index(1).load(dotOpLayoutA)
            cdna4_async.buffer_load_to_shared(smemB_right.index(0), b_base, b_right_offsets)
            cdna4_async.commit_group()

        # --- sub-iter 1 (buffer 1, _next offsets) ---
        cdna4_async.wait_group(5)
        with warp_pipeline_stage("mfma", priority=0):
            acc_tl = gl.amd.cdna4.mfma_scaled(a_top, None, "e5m2", b_left, None, "e5m2", acc_tl)
        with warp_pipeline_stage("mem", priority=1):
            a_bot = smemA_bot.index(1).load(dotOpLayoutA)
            cdna4_async.buffer_load_to_shared(smemB_left.index(1), b_base, b_left_offsets_next)
            cdna4_async.commit_group()

        cdna4_async.wait_group(5)
        with warp_pipeline_stage("mfma", priority=0):
            acc_bl = gl.amd.cdna4.mfma_scaled(a_bot, None, "e5m2", b_left, None, "e5m2", acc_bl)
        with warp_pipeline_stage("mem", priority=1):
            b_right = smemB_right.index(1).load(dotOpLayoutB)
            cdna4_async.buffer_load_to_shared(smemA_top.index(1), a_base, a_top_offsets_next)
            cdna4_async.commit_group()

        cdna4_async.wait_group(5)
        with warp_pipeline_stage("mfma", priority=0):
            acc_tr = gl.amd.cdna4.mfma_scaled(a_top, None, "e5m2", b_right, None, "e5m2", acc_tr)
        with warp_pipeline_stage("mem", priority=1):
            b_left = smemB_left.index(0).load(dotOpLayoutB)
            cdna4_async.buffer_load_to_shared(smemA_bot.index(1), a_base, a_bot_offsets_next)
            cdna4_async.commit_group()

        cdna4_async.wait_group(5)
        with warp_pipeline_stage("mfma", priority=0):
            acc_br = gl.amd.cdna4.mfma_scaled(a_bot, None, "e5m2", b_right, None, "e5m2", acc_br)
        with warp_pipeline_stage("mem", priority=1):
            a_top = smemA_top.index(0).load(dotOpLayoutA)
            cdna4_async.buffer_load_to_shared(smemB_right.index(1), b_base, b_right_offsets_next)
            cdna4_async.commit_group()
            a_base += BLOCK_K * stride_ak * 2
            b_base += BLOCK_K * stride_bk * 2

    # ---- Epilogue: last 2 K-steps, quadrant-major, direct stores ----
    # Store layout: the MFMA accumulator layout with its N bits relabeled by sigma, so each lane holds
    # 8 consecutive C columns and stores them as one 16 B write; no LDS round trip.
    gStoreLayoutC: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [32, 0], [64, 0]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8], [0, 16]],
        warp_bases=[[0, 32], [0, 64], [16, 0]],
        block_bases=[],
        shape=[BLOCK_M // 2, BLOCK_N // 2],
    )
    offs_cm = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, gStoreLayoutC))
    offs_cn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, gStoreLayoutC))
    # One shared within-quadrant offset tensor + four scalar base pointers (keeps VGPRs free).
    c_quad_offsets = stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_base = c_ptr + pid_m * BLOCK_M * stride_cm + pid_n * BLOCK_N * stride_cn
    c_tl_base = c_base + (m_top * stride_cm + n_left * stride_cn)
    c_tr_base = c_base + (m_top * stride_cm + n_right * stride_cn)
    c_bl_base = c_base + (m_bot * stride_cm + n_left * stride_cn)
    c_br_base = c_base + (m_bot * stride_cm + n_right * stride_cn)

    # Iterations iterMax-2 and iterMax-1, quadrant-major (a16w16/v10 README section 4): each quadrant
    # runs both K steps and is stored before the next quadrant starts, so the stores overlap the
    # remaining MFMAs. Order tl, tr, bl, br. C is stored write-through (".wt").
    l_idx = (iterMax - 2) % 2
    g_idx = 1 - l_idx

    acc_tl = gl.amd.cdna4.mfma_scaled(a_top, None, "e5m2", b_left, None, "e5m2", acc_tl)
    cdna4_async.wait_group(2)
    a_top_g = smemA_top.index(g_idx).load(dotOpLayoutA)
    b_left_g = smemB_left.index(g_idx).load(dotOpLayoutB)
    acc_tl = gl.amd.cdna4.mfma_scaled(a_top_g, None, "e5m2", b_left_g, None, "e5m2", acc_tl)
    b_right = smemB_right.index(l_idx).load(dotOpLayoutB)

    c_tl = _unpermute_n(acc_tl.to(c_ptr.dtype.element_ty), layout=gStoreLayoutC)
    gl.amd.cdna4.buffer_store(ptr=c_tl_base, offsets=c_quad_offsets, stored_value=c_tl, cache=".wt")

    acc_tr = gl.amd.cdna4.mfma_scaled(a_top, None, "e5m2", b_right, None, "e5m2", acc_tr)
    cdna4_async.wait_group(0)
    b_right_g = smemB_right.index(g_idx).load(dotOpLayoutB)
    acc_tr = gl.amd.cdna4.mfma_scaled(a_top_g, None, "e5m2", b_right_g, None, "e5m2", acc_tr)
    a_bot = smemA_bot.index(l_idx).load(dotOpLayoutA)

    c_tr = _unpermute_n(acc_tr.to(c_ptr.dtype.element_ty), layout=gStoreLayoutC)
    gl.amd.cdna4.buffer_store(ptr=c_tr_base, offsets=c_quad_offsets, stored_value=c_tr, cache=".wt")

    acc_bl = gl.amd.cdna4.mfma_scaled(a_bot, None, "e5m2", b_left, None, "e5m2", acc_bl)
    a_bot_g = smemA_bot.index(g_idx).load(dotOpLayoutA)
    acc_bl = gl.amd.cdna4.mfma_scaled(a_bot_g, None, "e5m2", b_left_g, None, "e5m2", acc_bl)

    c_bl = _unpermute_n(acc_bl.to(c_ptr.dtype.element_ty), layout=gStoreLayoutC)
    gl.amd.cdna4.buffer_store(ptr=c_bl_base, offsets=c_quad_offsets, stored_value=c_bl, cache=".wt")

    acc_br = gl.amd.cdna4.mfma_scaled(a_bot, None, "e5m2", b_right, None, "e5m2", acc_br)
    acc_br = gl.amd.cdna4.mfma_scaled(a_bot_g, None, "e5m2", b_right_g, None, "e5m2", acc_br)

    c_br = _unpermute_n(acc_br.to(c_ptr.dtype.element_ty), layout=gStoreLayoutC)
    gl.amd.cdna4.buffer_store(ptr=c_br_base, offsets=c_quad_offsets, stored_value=c_br, cache=".wt")


def matmul_kernel_only(a: torch.Tensor, b_t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Kernel-only entry (b_t pre-transposed (N,K) contiguous, c pre-allocated fp16).
    The kernel sees B as logical (K,N) with K contiguous via the strides below."""
    M, K = a.shape
    N = b_t.shape[0]
    grid_m = triton.cdiv(M, BLOCK_M)
    grid_n = triton.cdiv(N, BLOCK_N)
    GRID_MN = grid_m * grid_n
    # Rows of tiles per group, and which XCDs start on which half of a tile (v9 README, sections 3.6
    # and 4.3). At M = N = 4096: 4, bit 0 of the XCD number for A and bit 1 for B.
    GROUP_SIZE_M, SPLIT_A, SPLIT_B = tile_mapping(M, N, BLOCK_M, BLOCK_N)
    # Tile mapping without a runtime division when every GROUP_SIZE_M group is full.
    # Grids with more than 16 rows of tiles are handed out in blocks of 16x16 tiles.
    TILE_BLOCK = tile_block(M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)
    MAGIC = group_div_magic(M, N, BLOCK_M, BLOCK_N, TILE_BLOCK or GROUP_SIZE_M)
    a8w8_kernel[(GRID_MN,)](
        a,
        b_t,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b_t.stride(1),
        b_t.stride(0),  # stride_bk=1 (K contiguous), stride_bn=K
        c.stride(0),
        c.stride(1),
        MAGIC or 0,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        WARPS_M=WARPS_M,
        WARPS_N=WARPS_N,
        GRID_MN=GRID_MN,
        NUM_XCDS=NUM_XCDS,
        GROUP_SIZE_M=GROUP_SIZE_M,
        USE_MAGIC=MAGIC is not None,
        TILE_BLOCK=TILE_BLOCK,
        SPLIT_A=SPLIT_A,
        SPLIT_B=SPLIT_B,
        num_warps=NUM_WARPS,
        # Forbid AGPRs: f32 accumulators write VGPRs directly (packs tighter, no spills).
        llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
    )
    return c


def matmul(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor = None) -> torch.Tensor:
    """C = A @ B. `a`,`b` are BF8 (e5m2); `b` is (K, N), transposed to (N, K)
    contiguous for the kernel. Output C is fp16."""
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    M, K = a.shape
    N = b.shape[1]
    b_t = b.t().contiguous()
    if c is None:
        c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    return matmul_kernel_only(a, b_t, c)
