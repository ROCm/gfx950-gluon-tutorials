"""
FMHA v4 on 16x16 MFMAs: a CDNA4 (gfx950) flash multi-head attention forward kernel.

A variant of ``fmha_v4.py``: same loop skeleton (rotated 4-cluster warp pipeline, K prefetched
3 tiles ahead, double-buffered K/V in LDS), with ``16x16x32`` MFMAs instead of
``32x32x16`` ones and a softmax that needs no running max for bf16.

Why 16x16
---------
A large attention launch is power-bound, so throughput follows the clock as much as
the cycle count. A 16x16 MFMA switches less charge per cycle than a 32x32 one, so the
GPU runs at a higher clock under the same power (or current) limit. It pays off only
if the loop stays about as short, and that is what the softmax below is for.
When few CUs are busy (128 workgroups or fewer) the GPU is not at its limit, both
kernels run near the top clock, and ``fmha_v4`` is as fast or faster.

Softmax origin
--------------
With 16x16 MFMAs each row is spread over 4 lanes (2 rows per lane), so an online
per-row max costs ~55 extra VALU per tile (max3 tree, 2 permlane swaps per row,
origin select, subtract). The dot clusters are VALU-issue bound, and that VALU
turns into ~20% more cycles per tile. bf16 has the same exponent range as fp32, so
for bf16 the kernel first runs the K/V pass speculatively with a fixed zero origin
(p = exp2(s), no max at all). The row sum l comes from the MFMA (l = P x ones),
which hides it as well. At the end of the pass one CTA-wide check validates every row:

    2^-60 <= l <= FLT_MAX  and  acc is finite.

A row that passes is as accurate as the online result: no p overflowed, and the
largest p is a normal number far above the flush range. If any row fails (scores
beyond ~+-60..127 in log2 units, or NaN/Inf inputs) the CTA reruns the pass with
the online lazy origin, which takes about twice as long. The rerun is a safety net,
not a hot path. fp16 (5-bit exponent) always takes the online pass, so there this kernel
is only about as fast as ``fmha_v4``.

Pipeline per K/V tile t (2 waves per SIMD ping-pong between dot and mem clusters):
    dot1: S[t+1] = Q K[t+1]^T          + VEC2(t): exp2 of the remaining quarters, cast P[t]
    mem1: V[t] LDS->regs, K[t+3] global->LDS
    dot2: O += P[t] V[t], l += P[t] 1  + VEC1(t+1): origin (+ first exp2 quarters)
    mem2: K[t+2] LDS->regs, V[t+2] global->LDS, lazy O/l rescale (online only)

Restrictions: non-causal, head dim 128, N_CTX a multiple of 64 and >= 192. Run it like
``fmha_v4`` (llirSched plugin loaded, MachineSink disabled; see README.md), with
``FA_MODULE=fmha_v4_m16``.
"""

import os
import sys

# The llirSched LLVM plugin resolves LLVM symbols from libtriton at dlopen time,
# so libtriton must be RTLD_GLOBAL before the first fresh compile (see fmha_v4.py).
if os.environ.get("LLVM_PASS_PLUGIN_PATH"):
    sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL)
    if "triton" in sys.modules:
        import ctypes

        try:
            ctypes.CDLL(
                os.path.join(os.path.dirname(sys.modules["triton"].__file__), "_C", "libtriton.so"),
                mode=ctypes.RTLD_GLOBAL,
            )
        except OSError:
            pass

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    DistributedLinearLayout,
    DotOperandLayout,
    PaddedSharedLayout,
)
from triton.experimental.gluon.language.amd import AMDMFMALayout, warp_pipeline_stage
from triton.experimental.gluon.language.amd import slice as amd_slice
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async
from triton.experimental.gluon.language.amd.cdna4 import buffer_load
from triton.experimental.gluon.language.amd.cdna4 import mfma as mfma_cdna4

from common import (
    MetaData,
    get_shape_from_layout,
    get_strides_from_layout,
    nan_propagating_max,
    remap_xcd,
)
from fmha_v4_map_elementwise import rescale_acc_pack64

BLOCK_M = 256
BLOCK_N = 64
NUM_WARPS = 8


# ---------------------------------------------------------------------------
# Softmax pieces
# ---------------------------------------------------------------------------


@gluon.jit
def _split_halves(x):
    """Left/right column halves; a pure register partition (no data movement)."""
    half: gl.constexpr = x.shape[1] // 2
    return amd_slice(x, [x.shape[0], half], [0, 0]), amd_slice(x, [x.shape[0], half], [0, half])


@gluon.jit
def _concat_halves(x, y):
    """Inverse of _split_halves, also code-free."""
    gl.static_assert(x.type.layout == y.type.layout)
    shape: gl.constexpr = [x.shape[0], x.shape[1] + y.shape[1]]
    a = gl.join(x, y).permute(0, 2, 1).reshape(shape)
    return gl.convert_layout(a, x.type.layout, assert_trivial=True)


@gluon.jit
def _exp2(s, m, qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr, ONLINE: gl.constexpr):
    if ONLINE:
        # Keep m the first operand: a packed subtract reads one m for both of its lanes, and as
        # the second operand that can give v_pk_add_f32 op_sel:[0,1]. gfx950 does not support it
        # (wrong rows now and then), but LLVM before llvm-project #233970 emits it. The order is
        # safe in a subtract; the compiler may swap the operands of an add or fma.
        x = m[:, None] - s
        x = -x if SCALE_ON_Q else x * -qk_scale
    else:
        if SCALE_ON_Q:
            x = s
        else:
            x = s * qk_scale
    return gl.exp2(x)


@gluon.jit
def _origin(qk, m_run, qk_scale: gl.constexpr, SCALE_ON_Q: gl.constexpr, ONLINE: gl.constexpr):
    """Online: lazy per-row origin, moved only when the tile max beats it by > 8 (log2)."""
    if ONLINE:
        m_ij = nan_propagating_max(qk, axis=1)
        m_scale: gl.constexpr = 1.0 if SCALE_ON_Q else qk_scale  # m has the units of s
        m_cand = gl.maximum(m_run, m_ij, propagate_nan=tl.PropagateNan.ALL)
        m_new = gl.where(m_cand - m_run > 8.0 / m_scale, m_cand, m_run)
        alpha = gl.exp2((m_run - m_new) * m_scale)
    else:
        m_new = m_run
        alpha = m_run
    return m_new, alpha


@gluon.jit
def _vec1(
    qk,
    m,
    qk_scale: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    ONLINE: gl.constexpr,
    EXPQ: gl.constexpr,
):
    """VEC1 (dot2 cluster): exp2 of the first EXPQ column quarters; the rest stay raw."""
    lo, hi = _split_halves(qk)
    s0, s1 = _split_halves(lo)
    s2, s3 = _split_halves(hi)
    if EXPQ > 0:
        s0 = _exp2(s0, m, qk_scale, SCALE_ON_Q, ONLINE)
    if EXPQ > 1:
        s1 = _exp2(s1, m, qk_scale, SCALE_ON_Q, ONLINE)
    return s0, s1, s2, s3


@gluon.jit
def _vec2(
    s0,
    s1,
    s2,
    s3,
    m,
    p_dot_layout: gl.constexpr,
    qk_scale: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    ONLINE: gl.constexpr,
    EXPQ: gl.constexpr,
    dtype: gl.constexpr,
):
    """VEC2 (dot1 cluster): exp2 of the remaining quarters, cast P for the PV MFMA."""
    if EXPQ < 1:
        s0 = _exp2(s0, m, qk_scale, SCALE_ON_Q, ONLINE)
    if EXPQ < 2:
        s1 = _exp2(s1, m, qk_scale, SCALE_ON_Q, ONLINE)
    s2 = _exp2(s2, m, qk_scale, SCALE_ON_Q, ONLINE)
    s3 = _exp2(s3, m, qk_scale, SCALE_ON_Q, ONLINE)
    p = _concat_halves(_concat_halves(s0, s1), _concat_halves(s2, s3)).to(dtype)
    return gl.convert_layout(p, p_dot_layout)


@gluon.jit
def _rescale_pack8(x0, x1, x2, x3, x4, x5, x6, x7, a0, a1, a2, a3, a4, a5, a6, a7):
    # l is [M, 16] in the MFMA layout: 2 rows x 4 columns per lane (alpha a0 / a4)
    if (a0 != 1.0) | (a4 != 1.0):
        x0 = x0 * a0
        x1 = x1 * a1
        x2 = x2 * a2
        x3 = x3 * a3
        x4 = x4 * a4
        x5 = x5 * a5
        x6 = x6 * a6
        x7 = x7 * a7
    return x0, x1, x2, x3, x4, x5, x6, x7


@gluon.jit
def _rescale(acc, l_i, alpha, ONLINE: gl.constexpr):
    """O, l *= alpha; skipped per wave (s_cbranch_execz) when no row of the wave moved."""
    if ONLINE:
        (acc,) = gl.map_elementwise(
            rescale_acc_pack64, acc, gl.broadcast(alpha[:, None], acc)[0], pack=64
        )
        (l_i,) = gl.map_elementwise(
            _rescale_pack8, l_i, gl.broadcast(alpha[:, None], l_i)[0], pack=8
        )
    return acc, l_i


# ---------------------------------------------------------------------------
# One pipelined K/V tile and one full K/V pass
# ---------------------------------------------------------------------------


@gluon.jit
def _tile(
    q_dot,
    kt_dot,
    kt_smem,
    v_smem,
    k_next,
    v_next,
    kt_off,
    v_off,
    ones,
    acc,
    l_i,
    m_run,
    alpha,
    s0,
    s1,
    s2,
    s3,
    SLOT: gl.constexpr,
    kt_dot_layout: gl.constexpr,
    v_dot_layout: gl.constexpr,
    p_dot_layout: gl.constexpr,
    qk_scale: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    ONLINE: gl.constexpr,
    EXPQ: gl.constexpr,
):
    """Finish tile t (P[t] V[t]) and start tile t+1; K[t+3], V[t+2] go into the free LDS slots."""
    with warp_pipeline_stage("dot1"):
        qk = mfma_cdna4(
            q_dot, kt_dot, gl.zeros([acc.shape[0], kt_dot.shape[1]], gl.float32, acc.type.layout)
        )
        p_dot = _vec2(
            s0, s1, s2, s3, m_run, p_dot_layout, qk_scale, SCALE_ON_Q, ONLINE, EXPQ, q_dot.dtype
        )
    cdna4_async.wait_group(1)
    with warp_pipeline_stage("mem1"):
        v_dot = cdna4_async.load_shared_relaxed(v_smem.index(SLOT), v_dot_layout)
        cdna4_async.buffer_load_to_shared(kt_smem.index(1 - SLOT), k_next, kt_off)
        cdna4_async.commit_group()
    with warp_pipeline_stage("dot2"):
        acc = mfma_cdna4(p_dot, v_dot, acc)
        l_i = mfma_cdna4(p_dot, ones, l_i)  # row sums ride the MFMA: 16 identical columns
        m_run, alpha = _origin(qk, m_run, qk_scale, SCALE_ON_Q, ONLINE)
        s0, s1, s2, s3 = _vec1(qk, m_run, qk_scale, SCALE_ON_Q, ONLINE, EXPQ)
    cdna4_async.wait_group(1)
    with warp_pipeline_stage("mem2"):
        kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(SLOT), kt_dot_layout)
        cdna4_async.buffer_load_to_shared(v_smem.index(SLOT), v_next, v_off)
        cdna4_async.commit_group()
        acc, l_i = _rescale(acc, l_i, alpha, ONLINE)
    return kt_dot, acc, l_i, m_run, alpha, s0, s1, s2, s3


@gluon.jit
def _drain_tile(
    q_smem,
    kt_dot,
    v_slot,
    ones,
    acc,
    l_i,
    m_run,
    alpha,
    s0,
    s1,
    s2,
    s3,
    WAIT: gl.constexpr,
    mma_layout: gl.constexpr,
    q_dot_layout: gl.constexpr,
    p_dot_layout: gl.constexpr,
    v_dot_layout: gl.constexpr,
    qk_scale: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    ONLINE: gl.constexpr,
    EXPQ: gl.constexpr,
):
    """Unpipelined _tile body for the drain (no prefetch). Q is re-read from LDS, and V
    is read only after QK so K and V registers are never live together."""
    q_dot = cdna4_async.load_shared_relaxed(q_smem, q_dot_layout)
    qk = mfma_cdna4(
        q_dot, kt_dot, gl.zeros([acc.shape[0], kt_dot.shape[1]], gl.float32, mma_layout)
    )
    cdna4_async.wait_group(WAIT)
    v_dot = cdna4_async.load_shared_relaxed(v_slot, v_dot_layout)
    p_dot = _vec2(
        s0, s1, s2, s3, m_run, p_dot_layout, qk_scale, SCALE_ON_Q, ONLINE, EXPQ, q_dot.dtype
    )
    acc = mfma_cdna4(p_dot, v_dot, acc)
    l_i = mfma_cdna4(p_dot, ones, l_i)
    m_run, alpha = _origin(qk, m_run, qk_scale, SCALE_ON_Q, ONLINE)
    s0, s1, s2, s3 = _vec1(qk, m_run, qk_scale, SCALE_ON_Q, ONLINE, EXPQ)
    acc, l_i = _rescale(acc, l_i, alpha, ONLINE)
    return acc, l_i, m_run, alpha, s0, s1, s2, s3


@gluon.jit
def _kv_pass(
    q_smem,
    kt_smem,
    v_smem,
    k_base,
    v_base,
    stride_kn,
    stride_kk,
    stride_vk,
    stride_vn,
    mma_layout: gl.constexpr,
    q_dot_layout: gl.constexpr,
    kt_dot_layout: gl.constexpr,
    p_dot_layout: gl.constexpr,
    v_dot_layout: gl.constexpr,
    kt_async_layout: gl.constexpr,
    v_async_layout: gl.constexpr,
    qk_scale: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    N_CTX: gl.constexpr,
    ONLINE: gl.constexpr,
):
    """All N_CTX keys for one Q block. Returns un-normalized O, l [M, 16] and the row origin."""
    BLOCK_M: gl.constexpr = q_smem.shape[0]
    BLOCK_N: gl.constexpr = kt_smem.shape[2]
    D: gl.constexpr = q_smem.shape[1]
    NUM_BLOCKS: gl.constexpr = N_CTX // BLOCK_N
    kt_off = (
        gl.arange(0, D, layout=gl.SliceLayout(1, kt_async_layout))[:, None] * stride_kk
        + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, kt_async_layout))[None, :] * stride_kn
    )
    v_off = (
        gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, v_async_layout))[:, None] * stride_vk
        + gl.arange(0, D, layout=gl.SliceLayout(0, v_async_layout))[None, :] * stride_vn
    )
    kt_step = BLOCK_N * stride_kn
    v_step = BLOCK_N * stride_vk
    # How many exp2 quarters VEC1 does (dot2) vs VEC2 (dot1). Online: dot2 already
    # carries the max chain, so all exp2s go to dot1.
    if ONLINE:
        EXPQ: gl.constexpr = 0
        m_run = gl.full([BLOCK_M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, mma_layout))
    else:
        EXPQ: gl.constexpr = 2
        m_run = gl.full([BLOCK_M], 0.0, gl.float32, layout=gl.SliceLayout(1, mma_layout))
    q_dot = q_smem.load(q_dot_layout)
    ones = gl.full([BLOCK_N, 16], 1.0, q_dot.dtype, layout=v_dot_layout)
    l_i = gl.zeros([BLOCK_M, 16], gl.float32, layout=mma_layout)
    acc = gl.zeros([BLOCK_M, D], gl.float32, layout=mma_layout)

    # Prologue: S[0] + VEC1[0], K[1] in registers; LDS holds K0..K2, V0..V1.
    cdna4_async.wait_group(0)
    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base, kt_off)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(v_smem.index(0), v_base, v_off)
    cdna4_async.commit_group()
    cdna4_async.buffer_load_to_shared(kt_smem.index(1), k_base + kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(2)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(0), kt_dot_layout)
    qk = mfma_cdna4(q_dot, kt_dot, gl.zeros([BLOCK_M, BLOCK_N], gl.float32, layout=mma_layout))
    m_run, alpha = _origin(qk, m_run, qk_scale, SCALE_ON_Q, ONLINE)
    s0, s1, s2, s3 = _vec1(qk, m_run, qk_scale, SCALE_ON_Q, ONLINE, EXPQ)
    gl.barrier()  # WAR: K0 reads vs K2 landing in slot 0
    cdna4_async.buffer_load_to_shared(kt_smem.index(0), k_base + 2 * kt_step, kt_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(1)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(1), kt_dot_layout)
    cdna4_async.buffer_load_to_shared(v_smem.index(1), v_base + v_step, v_off)
    cdna4_async.commit_group()
    # WAR fence for K[1] in slot 1: the first tile's ACK (mem1) refills slot 1 while the
    # other ping-pong wave group is still one stage behind. When the tile loop is fully
    # unrolled (NUM_BLOCKS <= 6) the K[1] ds_read is otherwise sunk into that group's
    # first dot1 stage and can read K[3] (waves 4-7 wrong at N = 256 / 320 / 384).
    gl.barrier()

    # Main loop: tiles [0, n-3), unrolled x2 so the LDS slots are constants.
    for pair in tl.range(0, (NUM_BLOCKS - 3) // 2):
        t = 2 * pair
        kt_dot, acc, l_i, m_run, alpha, s0, s1, s2, s3 = _tile(
            q_dot,
            kt_dot,
            kt_smem,
            v_smem,
            k_base + (t + 3) * kt_step,
            v_base + (t + 2) * v_step,
            kt_off,
            v_off,
            ones,
            acc,
            l_i,
            m_run,
            alpha,
            s0,
            s1,
            s2,
            s3,
            0,
            kt_dot_layout,
            v_dot_layout,
            p_dot_layout,
            qk_scale,
            SCALE_ON_Q,
            ONLINE,
            EXPQ,
        )
        kt_dot, acc, l_i, m_run, alpha, s0, s1, s2, s3 = _tile(
            q_dot,
            kt_dot,
            kt_smem,
            v_smem,
            k_base + (t + 4) * kt_step,
            v_base + (t + 3) * v_step,
            kt_off,
            v_off,
            ones,
            acc,
            l_i,
            m_run,
            alpha,
            s0,
            s1,
            s2,
            s3,
            1,
            kt_dot_layout,
            v_dot_layout,
            p_dot_layout,
            qk_scale,
            SCALE_ON_Q,
            ONLINE,
            EXPQ,
        )
    if (NUM_BLOCKS - 3) % 2 == 1:  # one even tile left over (tile n-4)
        t = NUM_BLOCKS - 4
        kt_dot, acc, l_i, m_run, alpha, s0, s1, s2, s3 = _tile(
            q_dot,
            kt_dot,
            kt_smem,
            v_smem,
            k_base + (t + 3) * kt_step,
            v_base + (t + 2) * v_step,
            kt_off,
            v_off,
            ones,
            acc,
            l_i,
            m_run,
            alpha,
            s0,
            s1,
            s2,
            s3,
            0,
            kt_dot_layout,
            v_dot_layout,
            p_dot_layout,
            qk_scale,
            SCALE_ON_Q,
            ONLINE,
            EXPQ,
        )

    # Drain: tiles n-3, n-2, n-1 (no further K prefetch). Tile i lives in slot i % 2.
    S3: gl.constexpr = (NUM_BLOCKS - 3) % 2
    S2: gl.constexpr = (NUM_BLOCKS - 2) % 2
    S1: gl.constexpr = (NUM_BLOCKS - 1) % 2
    acc, l_i, m_run, alpha, s0, s1, s2, s3 = _drain_tile(
        q_smem,
        kt_dot,
        v_smem.index(S3),
        ones,
        acc,
        l_i,
        m_run,
        alpha,
        s0,
        s1,
        s2,
        s3,
        2,
        mma_layout,
        q_dot_layout,
        p_dot_layout,
        v_dot_layout,
        qk_scale,
        SCALE_ON_Q,
        ONLINE,
        EXPQ,
    )
    gl.barrier()  # WAR: V[n-3] reads vs V[n-1] landing in the same slot
    cdna4_async.buffer_load_to_shared(v_smem.index(S1), v_base + (NUM_BLOCKS - 1) * v_step, v_off)
    cdna4_async.commit_group()
    cdna4_async.wait_group(2)
    kt_dot = cdna4_async.load_shared_relaxed(kt_smem.index(S1), kt_dot_layout)
    acc, l_i, m_run, alpha, s0, s1, s2, s3 = _drain_tile(
        q_smem,
        kt_dot,
        v_smem.index(S2),
        ones,
        acc,
        l_i,
        m_run,
        alpha,
        s0,
        s1,
        s2,
        s3,
        1,
        mma_layout,
        q_dot_layout,
        p_dot_layout,
        v_dot_layout,
        qk_scale,
        SCALE_ON_Q,
        ONLINE,
        EXPQ,
    )
    cdna4_async.wait_group(0)
    v_dot = cdna4_async.load_shared_relaxed(v_smem.index(S1), v_dot_layout)
    p_dot = _vec2(
        s0, s1, s2, s3, m_run, p_dot_layout, qk_scale, SCALE_ON_Q, ONLINE, EXPQ, q_dot.dtype
    )
    acc = mfma_cdna4(p_dot, v_dot, acc)
    l_i = mfma_cdna4(p_dot, ones, l_i)
    return acc, l_i, m_run


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


def get_gluon_cdna_autotune_configs():
    # amdgpu-agpr-alloc=0: keep accumulators in VGPRs (see fmha_v4.py).
    return [
        triton.Config(
            {
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
                "waves_per_eu": 2,
                "llvm_fn_attrs": (("amdgpu-agpr-alloc", "0,0"),),
            },
            num_warps=NUM_WARPS,
        ),
    ]


@triton.autotune(configs=get_gluon_cdna_autotune_configs(), key=["IS_CAUSAL", "N_CTX", "HQ", "HK"])
@gluon.jit
def gluon_attn_fwd(
    Q,
    K,
    V,
    SM_SCALE: gl.constexpr,
    L,
    Out,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vk,
    stride_vn,
    stride_oz,
    stride_oh,
    stride_om,
    stride_on,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SCALE_ON_Q: gl.constexpr = True,
    SPECULATE: gl.constexpr = True,
):
    """Grid: (HQ, cdiv(N_CTX, BLOCK_M), batch). Non-causal, D=128, N_CTX % 64 == 0, N_CTX >= 192."""
    gl.static_assert(
        BLOCK_DMODEL == 128 and BLOCK_N == 64 and N_CTX % BLOCK_N == 0 and N_CTX >= 3 * BLOCK_N
    )
    num_warps: gl.constexpr = gl.num_warps()
    off_h_q = remap_xcd(gl.program_id(0), HQ)
    start_m = gl.program_id(1)
    off_z = gl.program_id(2)
    off_h_k = off_h_q * HK // HQ
    qk_scale: gl.constexpr = SM_SCALE * 1.44269504089
    ZERO_ORIGIN: gl.constexpr = SPECULATE and Q.dtype.element_ty == gl.bfloat16

    # -- Layouts --------------------------------------------------------------
    mma_layout: gl.constexpr = AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1],
        tiles_per_warp=[2, 1],
    )
    q_dot_layout: gl.constexpr = DotOperandLayout(operand_index=0, parent=mma_layout, k_width=8)
    kt_dot_layout: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma_layout, k_width=8)
    p_dot_layout: gl.constexpr = DotOperandLayout(operand_index=0, parent=mma_layout, k_width=4)
    v_dot_layout: gl.constexpr = DotOperandLayout(operand_index=1, parent=mma_layout, k_width=4)
    mma_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_layout)
    q_load_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 16], threads_per_warp=[8, 8], warps_per_cta=[num_warps, 1], order=[1, 0]
    )
    # K^T [D, N] and V [N, D] land in LDS through buffer_load_to_shared; one 16-byte
    # granule per register base, padded 16 elements every 512 to break bank conflicts.
    kt_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [0, 8]],
        lane_bases=[[8, 0], [16, 0], [32, 0], [64, 0], [0, 16], [0, 32]],
        warp_bases=[[0, 1], [0, 2], [0, 4]],
        block_bases=[],
        shape=[BLOCK_DMODEL, BLOCK_N],
    )
    v_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0]],
        warp_bases=[[1, 0], [2, 0], [4, 0]],
        block_bases=[],
        shape=[BLOCK_N, BLOCK_DMODEL],
    )
    kt_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 16]],
        offset_bases=[
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [32, 0],
            [64, 0],
            [0, 16],
            [0, 32],
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
        ],
        cga_layout=[],
        shape=[BLOCK_DMODEL, BLOCK_N],
    )
    v_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 16]],
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        cga_layout=[],
        shape=[BLOCK_N, BLOCK_DMODEL],
    )

    k_base = K + off_z * stride_kz + off_h_k * stride_kh
    v_base = V + off_z * stride_vz + off_h_k * stride_vh

    # -- Q: load, fold qk_scale in once, keep it in LDS (re-read by drain / rerun) --
    q_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty,
        [BLOCK_M, BLOCK_DMODEL],
        layout=gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=16, order=[1, 0]),
    )
    q_rows = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_load_layout))
    q_cols = gl.arange(0, BLOCK_DMODEL, layout=gl.SliceLayout(0, q_load_layout))
    q = buffer_load(
        Q + off_z * stride_qz + off_h_q * stride_qh + start_m * BLOCK_M * stride_qm,
        q_rows[:, None] * stride_qm + q_cols[None, :] * stride_qk,
        mask=(start_m * BLOCK_M + q_rows)[:, None] < N_CTX,
        other=0.0,
    )
    if SCALE_ON_Q:
        q = (q.to(gl.float32) * qk_scale).to(Q.dtype.element_ty)
    q_smem.store(q)
    kt_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty, [2, BLOCK_DMODEL, BLOCK_N], layout=kt_smem_layout
    )
    v_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty, [2, BLOCK_N, BLOCK_DMODEL], layout=v_smem_layout
    )

    # -- K/V pass: zero origin first (bf16), online origin if any row fails ---
    acc, l_i, m_run = _kv_pass(
        q_smem,
        kt_smem,
        v_smem,
        k_base,
        v_base,
        stride_kn,
        stride_kk,
        stride_vk,
        stride_vn,
        mma_layout,
        q_dot_layout,
        kt_dot_layout,
        p_dot_layout,
        v_dot_layout,
        kt_async_layout,
        v_async_layout,
        qk_scale,
        SCALE_ON_Q,
        N_CTX,
        not ZERO_ORIGIN,
    )
    if ZERO_ORIGIN:
        l_row = gl.max(l_i, axis=1)
        o_max = nan_propagating_max(gl.abs(acc), axis=1)
        row_ok = (
            (l_row >= 8.673617379884035e-19)
            & (l_row <= 3.4028234663852886e38)
            & (o_max <= 3.4028234663852886e38)
        )
        if (
            gl.sum(gl.where(row_ok, 0, 1), axis=0) > 0
        ):  # CTA-uniform: every wave must rerun together
            acc, l_i, m_run = _kv_pass(
                q_smem,
                kt_smem,
                v_smem,
                k_base,
                v_base,
                stride_kn,
                stride_kk,
                stride_vk,
                stride_vn,
                mma_layout,
                q_dot_layout,
                kt_dot_layout,
                p_dot_layout,
                v_dot_layout,
                kt_async_layout,
                v_async_layout,
                qk_scale,
                SCALE_ON_Q,
                N_CTX,
                True,
            )

    # -- Epilogue: normalize, store O and LSE --------------------------------
    l_row = gl.convert_layout(gl.max(l_i, axis=1), mma_m_layout)
    acc = acc * (1.0 / l_row)[:, None]
    o_layout: gl.constexpr = gl.to_linear_layout(mma_layout, [BLOCK_M, BLOCK_DMODEL])
    o_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, o_layout))
    o_cols = gl.arange(0, BLOCK_DMODEL, layout=gl.SliceLayout(0, o_layout))
    o_ptrs = (
        Out
        + off_z * stride_oz
        + off_h_q * stride_oh
        + o_rows[:, None] * stride_om
        + o_cols[None, :] * stride_on
    )
    o_val = gl.convert_layout(acc.to(Out.dtype.element_ty), o_layout, assert_trivial=True)
    gl.store(o_ptrs, o_val, mask=o_rows[:, None] < N_CTX)
    lse_rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=mma_m_layout)
    lse = (m_run * (1.0 if SCALE_ON_Q else qk_scale) + gl.log2(l_row)) * 0.6931471805599453
    gl.store(L + (off_z * HQ + off_h_q) * N_CTX + lse_rows, lse, mask=lse_rows < N_CTX)


# ---------------------------------------------------------------------------
# Host launcher
# ---------------------------------------------------------------------------


def run_gluon_attention(
    q, k, v, o, metadata: MetaData, scale_on_q: bool = True, M=None, speculate: bool = True
):
    """Non-causal forward; writes o and returns the row log-sum-exp.

    M: optional (batch, heads, N_CTX) fp32 buffer for the log-sum-exp; pass it to reuse a
    buffer (bench.py rotates them). speculate=False forces the online-origin pass (the rerun path) for every block.
    """
    assert not metadata.causal, "non-causal only"
    assert metadata.max_seqlens_q == metadata.max_seqlens_k, "Q seqlen must equal K seqlen"
    seq_len = metadata.max_seqlens_q
    assert (
        seq_len % BLOCK_N == 0 and seq_len >= 3 * BLOCK_N
    ), "N_CTX must be a multiple of 64 and >= 192"
    batch, hq, hk, dim = get_shape_from_layout(q, k, metadata)
    assert dim == 128, "head dim must be 128"
    q_strides, k_strides, v_strides, o_strides = get_strides_from_layout(q, k, v, o, metadata)
    if M is None:
        M = torch.empty((batch, hq, seq_len), device=q.device, dtype=torch.float32)
    grid = (hq, triton.cdiv(seq_len, BLOCK_M), batch)
    gluon_attn_fwd[grid](
        q,
        k,
        v,
        metadata.sm_scale,
        M,
        o,
        *q_strides,
        *k_strides,
        *v_strides,
        *o_strides,
        HQ=hq,
        HK=hk,
        N_CTX=seq_len,
        IS_CAUSAL=False,
        BLOCK_DMODEL=dim,
        SCALE_ON_Q=scale_on_q,
        SPECULATE=speculate,
    )
    return M
