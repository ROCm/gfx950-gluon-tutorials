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

import torch
import triton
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


@gluon.jit
def _unpermute_n(x, layout: gl.constexpr):
    """Undo the B-column permutation tau on a 128-column accumulator quadrant: T[m, n] -> T[m, tau(n)].

    The column index n has bits (n64 n32 n16 n8 n4 n2 n1); tau moves n32 to bit 2 and n16 n8 n4 up
    one place: (n64 n16 n8 n4 n32 n2 n1). Splitting N into its 7 bits and permuting them only renames
    registers, so together with `layout` (the MFMA accumulator layout with its N bits relabeled the
    same way) this compiles to no instructions.
    """
    BM: gl.constexpr = x.shape[0]
    gl.static_assert(x.shape[1] == 128, "tau is defined for 128-column quadrants")
    y = gl.reshape(x, [BM, 2, 2, 2, 2, 2, 2, 2])
    y = gl.permute(y, [0, 1, 3, 4, 5, 2, 6, 7])
    y = gl.reshape(y, [BM, 128])
    return gl.convert_layout(y, layout)


@gluon.jit
def a8w8_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    # K is a runtime argument: a constexpr K lets LLVM straight-line the kernel at the shortest K
    # (K = 512), and the register allocation then spills.
    K,
    stride_am,
    stride_ak,  #
    stride_bk,
    stride_bn,  #
    stride_cm,
    stride_cn,
    MAGIC,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,  #
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,  #
    USE_MAGIC: gl.constexpr,
    TILE_BLOCK: gl.constexpr,
    SPLIT_A: gl.constexpr,
    SPLIT_B: gl.constexpr,
):
    """
    Slice both M and N with loop unrolling (factor 2). Same structure as
    a16w16/v8_sliceMN but with BF8 (e5m2) numerics and a16w16/v9-style
    XCD-aware PID remapping.

    The output tile is split into a 2x2 grid of quadrants:

        C_tl  C_tr
        C_bl  C_br

    A is sliced along M into a_top / a_bot, B is sliced along N into
    b_left / b_right. Each K-step runs four regions (one MFMA + one LR +
    one AC each). The loop is unrolled by 2 so buffer indices alternate
    naturally without runtime computation.

    Address optimization: pre-compute two sets of offsets — base for even
    K-steps and _next (shifted by BLOCK_K) for odd K-steps. a_base/b_base
    advance by 2*BLOCK_K once per unrolled iteration.
    """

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

    # Half-M global load layout: drop the [128, 0] register base.
    gLoadLayoutA: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [4, 0], [8, 0]],
        lane_bases=[[0, 16], [0, 32], [0, 64], [16, 0], [32, 0], [64, 0]],
        warp_bases=[[1, 0], [2, 0]],
        block_bases=[],
        shape=[BLOCK_M // 2, BLOCK_K],
    )
    gLoadLayoutB: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [0, 16], [0, 32], [0, 64]],
        warp_bases=[[0, 1], [0, 2]],
        block_bases=[],
        shape=[BLOCK_K, BLOCK_N // 2],
    )

    # Half-M padded shared layout: drop the [128, 0] base.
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
    # B columns in the order tau(n) = bits (n64 n16 n8 n4 n32 n2 n1) of n, as in a16w16/v10: after the
    # epilogue undoes tau (_unpermute_n) each lane holds 8 consecutive C columns (one 16 B store).
    offs_bn = (offs_bn & 0b1000011) | ((offs_bn & 0b0011100) << 1) | ((offs_bn & 0b0100000) >> 3)
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gLoadLayoutB))

    a_base = a_ptr + pid_m * BLOCK_M * stride_am
    b_base = b_ptr + pid_n * BLOCK_N * stride_bn

    # Two sets of offsets: base (even K-steps) and _next (odd K-steps).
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

    mfmaLayout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[2, 2]
    )

    dotOpLayoutA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfmaLayout, k_width=32)
    dotOpLayoutB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfmaLayout, k_width=32)

    acc_tl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_bl = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_tr = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)
    acc_br = gl.zeros((BLOCK_M // 2, BLOCK_N // 2), gl.float32, mfmaLayout)

    iterMax = gl.cdiv(K, BLOCK_K)

    ## Prologue
    ## AC iter 0 --> buffer 0 (base offsets)
    g_idx = 0
    gl.amd.cdna4.async_copy.buffer_load_to_shared(smemB_left.index(g_idx), b_base, b_left_offsets)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(smemA_top.index(g_idx), a_base, a_top_offsets)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(smemA_bot.index(g_idx), a_base, a_bot_offsets)
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(smemB_right.index(g_idx), b_base, b_right_offsets)
    gl.amd.cdna4.async_copy.commit_group()

    ## AC iter 1 --> buffer 1 (_next offsets)
    g_idx = 1
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemB_left.index(g_idx), b_base, b_left_offsets_next
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemA_top.index(g_idx), a_base, a_top_offsets_next
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemA_bot.index(g_idx), a_base, a_bot_offsets_next
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smemB_right.index(g_idx), b_base, b_right_offsets_next
    )
    gl.amd.cdna4.async_copy.commit_group()

    a_base += BLOCK_K * stride_ak * 2
    b_base += BLOCK_K * stride_bk * 2

    ## Wait until B0[0] and A0[0] are retired (6 groups still in flight),
    ## then load registers for the very first MFMA.
    gl.amd.cdna4.async_copy.wait_group(6)
    b_left = smemB_left.index(0).load(dotOpLayoutB)
    a_top = smemA_top.index(0).load(dotOpLayoutA)

    gl.assume(iterMax > 3)

    for k in range(0, iterMax - 2, 2):

        ## =============================================================
        ## Sub-iteration 0: consume buffer 0, prefetch into buffer 0
        ## =============================================================
        ## AC uses base offsets (even K-step targets buffer 0)

        ########################################
        ## Region 0: C_tl = DOT(a_top, b_left)
        ########################################
        acc_tl = gl.amd.cdna4.mfma_scaled(
            a_top, None, "e5m2", b_left, None, "e5m2", acc_tl, cd_regclass="a"
        )

        gl.amd.cdna4.async_copy.wait_group(5)
        a_bot = smemA_bot.index(0).load(dotOpLayoutA)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(smemB_left.index(0), b_base, b_left_offsets)
        gl.amd.cdna4.async_copy.commit_group()

        ########################################
        ## Region 1: C_bl = DOT(a_bot, b_left)
        ########################################
        acc_bl = gl.amd.cdna4.mfma_scaled(
            a_bot, None, "e5m2", b_left, None, "e5m2", acc_bl, cd_regclass="a"
        )

        gl.amd.cdna4.async_copy.wait_group(5)
        b_right = smemB_right.index(0).load(dotOpLayoutB)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(smemA_top.index(0), a_base, a_top_offsets)
        gl.amd.cdna4.async_copy.commit_group()

        ########################################
        ## Region 2: C_tr = DOT(a_top, b_right)
        ########################################
        acc_tr = gl.amd.cdna4.mfma_scaled(
            a_top, None, "e5m2", b_right, None, "e5m2", acc_tr, cd_regclass="a"
        )

        gl.amd.cdna4.async_copy.wait_group(5)
        b_left = smemB_left.index(1).load(dotOpLayoutB)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(smemA_bot.index(0), a_base, a_bot_offsets)
        gl.amd.cdna4.async_copy.commit_group()

        ########################################
        ## Region 3: C_br = DOT(a_bot, b_right)
        ########################################
        acc_br = gl.amd.cdna4.mfma_scaled(
            a_bot, None, "e5m2", b_right, None, "e5m2", acc_br, cd_regclass="a"
        )

        gl.amd.cdna4.async_copy.wait_group(5)
        a_top = smemA_top.index(1).load(dotOpLayoutA)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(smemB_right.index(0), b_base, b_right_offsets)
        gl.amd.cdna4.async_copy.commit_group()

        ## =============================================================
        ## Loop unroll: Sub-iteration 1: consume buffer 1, prefetch
        ## into buffer 1. AC uses _next offsets (odd K-step).
        ## =============================================================

        ########################################
        ## Region 0: C_tl = DOT(a_top, b_left)
        ########################################
        acc_tl = gl.amd.cdna4.mfma_scaled(
            a_top, None, "e5m2", b_left, None, "e5m2", acc_tl, cd_regclass="a"
        )

        gl.amd.cdna4.async_copy.wait_group(5)
        a_bot = smemA_bot.index(1).load(dotOpLayoutA)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemB_left.index(1), b_base, b_left_offsets_next
        )
        gl.amd.cdna4.async_copy.commit_group()

        ########################################
        ## Region 1: C_bl = DOT(a_bot, b_left)
        ########################################
        acc_bl = gl.amd.cdna4.mfma_scaled(
            a_bot, None, "e5m2", b_left, None, "e5m2", acc_bl, cd_regclass="a"
        )

        gl.amd.cdna4.async_copy.wait_group(5)
        b_right = smemB_right.index(1).load(dotOpLayoutB)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemA_top.index(1), a_base, a_top_offsets_next
        )
        gl.amd.cdna4.async_copy.commit_group()

        ########################################
        ## Region 2: C_tr = DOT(a_top, b_right)
        ########################################
        acc_tr = gl.amd.cdna4.mfma_scaled(
            a_top, None, "e5m2", b_right, None, "e5m2", acc_tr, cd_regclass="a"
        )

        gl.amd.cdna4.async_copy.wait_group(5)
        b_left = smemB_left.index(0).load(dotOpLayoutB)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemA_bot.index(1), a_base, a_bot_offsets_next
        )
        gl.amd.cdna4.async_copy.commit_group()

        ########################################
        ## Region 3: C_br = DOT(a_bot, b_right)
        ########################################
        acc_br = gl.amd.cdna4.mfma_scaled(
            a_bot, None, "e5m2", b_right, None, "e5m2", acc_br, cd_regclass="a"
        )

        gl.amd.cdna4.async_copy.wait_group(5)
        a_top = smemA_top.index(0).load(dotOpLayoutA)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smemB_right.index(1), b_base, b_right_offsets_next
        )
        gl.amd.cdna4.async_copy.commit_group()

        a_base += BLOCK_K * stride_ak * 2
        b_base += BLOCK_K * stride_bk * 2

    ## Epilogue
    ## After the loop, registers hold:
    ##   a_top=A_top[iM-2], a_bot=A_bot[iM-3],
    ##   b_left=B_left[iM-2], b_right=B_right[iM-3].
    ## In flight (6 groups, oldest first):
    ##   A_bot[iM-2], B_right[iM-2], B_left[iM-1], A_top[iM-1],
    ##   A_bot[iM-1], B_right[iM-1]

    gStoreLayoutC: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 64], [32, 0], [64, 0]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8], [0, 16]],
        warp_bases=[[0, 32], [16, 0]],
        block_bases=[],
        shape=[BLOCK_M // 2, BLOCK_N // 2],
    )

    offs_cm = gl.arange(0, BLOCK_M // 2, gl.SliceLayout(1, gStoreLayoutC))
    offs_cn = gl.arange(0, BLOCK_N // 2, gl.SliceLayout(0, gStoreLayoutC))
    c_base = c_ptr + pid_m * BLOCK_M * stride_cm + pid_n * BLOCK_N * stride_cn
    # One offset tensor within a quadrant, plus one pointer per quadrant, computed right before its
    # store (a16w16/v10 README section 4).
    c_offsets = stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]

    ## Iterations iterMax - 2 and iterMax - 1, quadrant-major: each quadrant runs both K steps and
    ## is stored before the next quadrant starts, so the first store issues after 32 of the 128
    ## epilogue MFMAs instead of 96 and the stores overlap the remaining MFMAs. Order tl, tr, bl, br:
    ## consecutive quadrants share an A operand. The last K step's MFMAs write VGPRs
    ## (cd_regclass="v"), so the results are ready to convert and store without AGPR->VGPR copies.
    ## C is stored write-through (".wt"): its lines reach memory during the epilogue instead of
    ## staying dirty in L2 until the end-of-kernel writeback.
    l_idx = (iterMax - 2) % 2
    g_idx = 1 - l_idx

    acc_tl = gl.amd.cdna4.mfma_scaled(
        a_top, None, "e5m2", b_left, None, "e5m2", acc_tl, cd_regclass="a"
    )
    gl.amd.cdna4.async_copy.wait_group(2)
    a_top_g = smemA_top.index(g_idx).load(dotOpLayoutA)
    b_left_g = smemB_left.index(g_idx).load(dotOpLayoutB)
    acc_tl = gl.amd.cdna4.mfma_scaled(
        a_top_g, None, "e5m2", b_left_g, None, "e5m2", acc_tl, cd_regclass="v"
    )
    b_right = smemB_right.index(l_idx).load(dotOpLayoutB)

    c_tl = acc_tl.to(gl.float16)
    c_tl = _unpermute_n(c_tl, layout=gStoreLayoutC)
    c_tl_base = c_base + (m_top * stride_cm + n_left * stride_cn)
    gl.amd.cdna3.buffer_store(ptr=c_tl_base, offsets=c_offsets, stored_value=c_tl, cache=".wt")

    acc_tr = gl.amd.cdna4.mfma_scaled(
        a_top, None, "e5m2", b_right, None, "e5m2", acc_tr, cd_regclass="a"
    )
    gl.amd.cdna4.async_copy.wait_group(0)
    b_right_g = smemB_right.index(g_idx).load(dotOpLayoutB)
    acc_tr = gl.amd.cdna4.mfma_scaled(
        a_top_g, None, "e5m2", b_right_g, None, "e5m2", acc_tr, cd_regclass="v"
    )
    a_bot = smemA_bot.index(l_idx).load(dotOpLayoutA)

    c_tr = acc_tr.to(gl.float16)
    c_tr = _unpermute_n(c_tr, layout=gStoreLayoutC)
    c_tr_base = c_base + (m_top * stride_cm + n_right * stride_cn)
    gl.amd.cdna3.buffer_store(ptr=c_tr_base, offsets=c_offsets, stored_value=c_tr, cache=".wt")

    acc_bl = gl.amd.cdna4.mfma_scaled(
        a_bot, None, "e5m2", b_left, None, "e5m2", acc_bl, cd_regclass="a"
    )
    a_bot_g = smemA_bot.index(g_idx).load(dotOpLayoutA)
    acc_bl = gl.amd.cdna4.mfma_scaled(
        a_bot_g, None, "e5m2", b_left_g, None, "e5m2", acc_bl, cd_regclass="v"
    )

    c_bl = acc_bl.to(gl.float16)
    c_bl = _unpermute_n(c_bl, layout=gStoreLayoutC)
    c_bl_base = c_base + (m_bot * stride_cm + n_left * stride_cn)
    gl.amd.cdna3.buffer_store(ptr=c_bl_base, offsets=c_offsets, stored_value=c_bl, cache=".wt")

    acc_br = gl.amd.cdna4.mfma_scaled(
        a_bot, None, "e5m2", b_right, None, "e5m2", acc_br, cd_regclass="a"
    )
    acc_br = gl.amd.cdna4.mfma_scaled(
        a_bot_g, None, "e5m2", b_right_g, None, "e5m2", acc_br, cd_regclass="v"
    )

    c_br = acc_br.to(gl.float16)
    c_br = _unpermute_n(c_br, layout=gStoreLayoutC)
    c_br_base = c_base + (m_bot * stride_cm + n_right * stride_cn)
    gl.amd.cdna3.buffer_store(ptr=c_br_base, offsets=c_offsets, stored_value=c_br, cache=".wt")


def matmul(a, b, schedule_hint="mfma-schedule", c=None):
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.is_contiguous(), "Matrix A must be contiguous"
    M, K = a.shape
    K, N = b.shape
    BLOCK_M, BLOCK_N, BLOCK_K = 256, 256, 128
    num_warps = 4
    if c is None:  # pass c to reuse an output buffer (bench.py rotates them)
        c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    GRID_MN = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (GRID_MN, 1)
    NUM_XCDS = 8
    # Rows of tiles per group, and which XCDs start on which half of a tile (v9 README, sections 3.6
    # and 4.3). At M = N = 4096: 4, bit 0 of the XCD number for A and bit 1 for B.
    GROUP_SIZE_M, SPLIT_A, SPLIT_B = tile_mapping(M, N, BLOCK_M, BLOCK_N)
    # Tile mapping without a runtime division when every GROUP_SIZE_M group is full.
    # Grids with more than 16 rows of tiles are handed out in blocks of 16x16 tiles.
    TILE_BLOCK = tile_block(M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)
    MAGIC = group_div_magic(M, N, BLOCK_M, BLOCK_N, TILE_BLOCK or GROUP_SIZE_M)
    a8w8_kernel[grid](
        a,
        b,
        c,  #
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        b.stride(0),
        b.stride(1),  #
        c.stride(0),
        c.stride(1),  #
        MAGIC or 0,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GRID_MN=GRID_MN,
        NUM_XCDS=NUM_XCDS,
        GROUP_SIZE_M=GROUP_SIZE_M,
        USE_MAGIC=MAGIC is not None,
        TILE_BLOCK=TILE_BLOCK,
        SPLIT_A=SPLIT_A,
        SPLIT_B=SPLIT_B,
        num_warps=num_warps,
        schedule_hint=schedule_hint,
    )
    return c
