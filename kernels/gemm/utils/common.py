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
Shared Gluon device helpers for the gemm kernels.

`get_pids` (XCD-aware PID remap + GROUP_SIZE_M swizzle) is used by both the
4-wave (`intra_wave/`) and 8-wave (`inter_wave/`) kernels. Each kernel's
`bench.py` puts this directory on `sys.path`, so a kernel can simply
`from common import get_pids`.

`get_pids_magic` computes the same mapping without a runtime integer division,
using a magic number from `group_div_magic` on the host (hipBLASLt's approach).

`get_pids_blocks` is the mapping for grids with more than 16 rows of tiles: it hands
out the tiles in blocks of 16x16, so that 256 workgroups that run together cover one
block, as on a 4096x4096 grid.
"""

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def get_pids(
    M,
    N,
    BM: gl.constexpr,
    BN: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
    """XCD-aware PID remapping + GROUP_SIZE_M swizzle. Active at any grid_mn."""
    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BM)
    num_pid_n = gl.cdiv(N, BN)

    if NUM_XCDS != 1:
        ## pid remapping on xcds
        # Number of pids per XCD in the new arrangement
        pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
        # When GRID_MN cannot divide NUM_XCDS, some xcds will have
        # pids_per_xcd pids, the other will have pids_per_xcd - 1 pids.
        # We calculate the number of xcds that have pids_per_xcd pids as
        # tall_xcds
        tall_xcds = GRID_MN % NUM_XCDS
        tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
        # Compute current XCD and local pid within the XCD
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        # Calculate new pid based on the new grouping
        if xcd < tall_xcds:
            pid = xcd * pids_per_xcd + local_pid
        else:
            pid = tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1) + local_pid

    if GROUP_SIZE_M == 1:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    return pid_m, pid_n


def group_div_magic(M, N, BM, BN, GROUP_SIZE_M):
    """Host side of `get_pids_magic`: the magic number for pid // (GROUP_SIZE_M * cdiv(N, BN)).

    Returns None when `get_pids_magic` does not apply, i.e. when cdiv(M, BM) is not a multiple of
    GROUP_SIZE_M (the last group would be shorter, and `get_pids` handles that case).

    magic = ceil(2^32 / d). For every pid with pid * d < 2^32, (pid * magic) >> 32 == pid // d:
    magic * d = 2^32 + e with 0 <= e < d, so pid * magic / 2^32 = pid / d + pid * e / (d * 2^32),
    and pid * e < 2^32 keeps the second term below 1 / d.
    """
    num_pid_m, num_pid_n = triton.cdiv(M, BM), triton.cdiv(N, BN)
    if num_pid_m % GROUP_SIZE_M != 0:
        return None
    d = GROUP_SIZE_M * num_pid_n
    assert num_pid_m * num_pid_n * d < (1 << 32), "grid too large for a 32-bit magic number"
    return -(-(1 << 32) // d)


@gluon.jit
def get_pids_magic(
    N,
    MAGIC,
    BM: gl.constexpr,
    BN: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
    """`get_pids` for grids where cdiv(M, BM) is a multiple of GROUP_SIZE_M, without a runtime
    integer division.

    `get_pids` divides pid by GROUP_SIZE_M * cdiv(N, BN), a runtime value; with no integer divide
    instruction, that compiles to a reciprocal-and-correct sequence at the start of every workgroup.
    Here the quotient comes from a multiply-high by MAGIC = group_div_magic(M, N, BM, BN,
    GROUP_SIZE_M), computed once on the host. Every group is full, so the remaining divisions are by
    the constexpr GROUP_SIZE_M (see the v9 README, section 3).
    """
    pid = gl.program_id(axis=0)
    num_pid_n = gl.cdiv(N, BN)

    if NUM_XCDS != 1:
        ## pid remapping on xcds, as in get_pids
        pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
        tall_xcds = GRID_MN % NUM_XCDS
        tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        if xcd < tall_xcds:
            pid = xcd * pids_per_xcd + local_pid
        else:
            pid = tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1) + local_pid

    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = ((pid.to(gl.int64) * MAGIC) >> 32).to(gl.int32)  # pid // num_pid_in_group
    pid_in_group = pid - group_id * num_pid_in_group
    pid_m = group_id * GROUP_SIZE_M + pid_in_group % GROUP_SIZE_M
    pid_n = pid_in_group // GROUP_SIZE_M
    return pid_m, pid_n


def tile_block(M, N, BM, BN, GROUP_SIZE_M):
    """Host side of `get_pids_blocks`: the block size in tiles, or None when the kernel does not use it.

    A block has 16x16 tiles, one for each of the 256 CUs. The grid must divide into whole blocks.
    With 16 rows of tiles (M = 4096 for BM = 256), `get_pids` already makes 256 workgroups cover
    16 rows x 16 columns, so there is nothing to change.
    """
    num_pid_m, num_pid_n = triton.cdiv(M, BM), triton.cdiv(N, BN)
    whole_blocks = num_pid_m % 16 == 0 and num_pid_n % 16 == 0
    return 16 if num_pid_m > 16 and whole_blocks and 16 % GROUP_SIZE_M == 0 else None


@gluon.jit
def get_pids_blocks(
    N,
    MAGIC,
    BN: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    TILE_BLOCK: gl.constexpr,
):
    """Tile mapping in blocks of TILE_BLOCK x TILE_BLOCK (16x16) tiles (v9 README, section 6.2).

    `get_pids` gives each XCD GRID_MN / 8 consecutive tiles. On a grid with 32 rows, the first 256
    workgroups then cover 32 rows x 8 columns: each A tile is read by one XCD only, so no other XCD
    can start on its other half (`get_half_starts`). Here they cover one 16x16 block, and inside a
    block the mapping is that of a 16x16 grid: two XCDs share each A tile and four each B tile.

    MAGIC = group_div_magic(M, N, BM, BN, TILE_BLOCK) replaces the division by the number of tiles
    in one row of blocks.
    """
    pid = gl.program_id(axis=0)
    pids_per_block: gl.constexpr = TILE_BLOCK * TILE_BLOCK
    pids_per_xcd: gl.constexpr = pids_per_block // NUM_XCDS
    num_pid_in_group: gl.constexpr = GROUP_SIZE_M * TILE_BLOCK

    ## which block
    pids_per_block_row = TILE_BLOCK * gl.cdiv(N, BN)
    block_m = ((pid.to(gl.int64) * MAGIC) >> 32).to(gl.int32)  # pid // pids_per_block_row
    block_n = (pid - block_m * pids_per_block_row) // pids_per_block

    ## which tile of the block: the XCD remapping and the GROUP_SIZE_M swizzle of get_pids
    pid = pid % pids_per_block
    pid = (pid % NUM_XCDS) * pids_per_xcd + pid // NUM_XCDS
    pid_m = (pid // num_pid_in_group) * GROUP_SIZE_M + pid % GROUP_SIZE_M
    pid_n = (pid % num_pid_in_group) // GROUP_SIZE_M
    return block_m * TILE_BLOCK + pid_m, block_n * TILE_BLOCK + pid_n


@gluon.jit
def get_half_starts(pid_m, pid_n, BM: gl.constexpr, BN: gl.constexpr):
    """The order in which a workgroup loads the two halves of its A tile and of its B tile.

    For kernels that load each tile as two halves (v9 README, section 6). Returns the offsets,
    within the tile, of the half loaded first and of the other one: rows (m_top, m_bot) of A and
    columns (n_left, n_right) of B. m_top is 0 or BM // 2, n_left is 0 or BN // 2.

    - XCDs that share an A tile differ in bit 0 of the XCD number, so they start on different halves
      of it. Bit 1 splits the XCDs that share a B tile in two.
    - Workgroups of one XCD that share a tile start on the same half of it, so they can still reuse
      each other's lines in that XCD's L2.
    - The bits of pid_m and pid_n spread the C stores at the end of the kernel over the memory. All
      workgroups store the same quadrant at about the same time, and these bits decide which halves
      of the tiles that is (v9 README, section 6.4).
    """
    pid = gl.program_id(axis=0)  # its low 3 bits are the XCD number (8 XCDs)
    m_top = ((pid ^ (pid_m >> 2)) & 1) * (BM // 2)
    n_left = (((pid >> 1) ^ (pid_n >> 1)) & 1) * (BN // 2)
    return m_top, BM // 2 - m_top, n_left, BN // 2 - n_left
