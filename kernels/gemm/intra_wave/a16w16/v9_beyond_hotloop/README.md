# v9_beyond_hotloop — Optimizations Beyond the Hot Loop

<p align="center">
  <img src="../v8_sliceMN/images/maturity_radar.png" alt="v8_sliceMN optimization maturity (previous)" width="300">
  &nbsp;&nbsp;
  <img src="images/maturity_radar.png" alt="v9_beyond_hotloop optimization maturity (current)" width="300">
</p>

**Optimization maturity (rough).** Left = previous (`v8_sliceMN`), right = this version (`v9_beyond_hotloop`). Axes — codegen, global latency, LDS latency, LDS bank conflict, scheduling, L2 locality — are defined in the [`v0_naive` README](../v0_naive/README.md); each version pushes the axes it improves toward the dashed "optimal" envelope.


## 1. Directory Structure

```
v9_beyond_hotloop/
├── matmul_kernel.py    # The kernel implementation
└── README.md           # This file
```

## 2. Motivation

Previous versions focused on improving MFMA efficiency inside the loop—maximizing compute utilization on each CU through pipelining, prefetching, and register pressure management. v8's epilogue (quadrant-level stores with single-MFMA spacing) already handles store-burst contention well across K, so this version focuses on a different lever entirely: **frequency**.

Higher power consumption leads to lower sustained clock frequency. As discussed in v7 regarding DIDT protection, reducing power consumption is essential for achieving peak TFLOPS. One way to lower power is to reduce off-chip and inter-XCD memory traffic, which is governed by L2 cache reuse across workgroups.

The second lever is the work outside the loop itself. Every workgroup computes its tile coordinates and issues its first loads (the prologue), and after the loop it runs the last two K steps and stores its C tile (the epilogue). At M = N = 4096 with 256 tiles, one per CU, this fixed work plus the gap between launches costs about 11–13 µs per launch on MI350X (bf16): about half of a K = 512 launch and 6% of a K = 8192 launch.

This version addresses both:

- **L2 cache locality** (Section 3.1–3.5): XCD-aware PID remapping and workgroup swizzling reduce L2 misses, lowering power consumption and sustaining higher frequency.
- **Tile mapping without a runtime division** (Section 3.6): the division in the PID mapping becomes a multiply by a magic number computed on the host.
- **A shorter epilogue** (Section 4): quadrant-major order, VGPR results for the last K step, stores straight from the MFMA registers, and write-through C stores.

## 3. L2 Cache Locality

Throughout this section, we use **GM** as shorthand for **GROUP_SIZE_M**.

### 3.1 The Problem: Poor L2 Reuse Across XCDs

gfx942 and gfx950 have 8 XCDs (Accelerator Compute Dies), each with its own L2 cache. The hardware distributes workgroups across XCDs in round-robin order: workgroup 0 goes to XCD 0, workgroup 1 to XCD 1, and so on.

This creates a problem for cache reuse. Adjacent output tiles often share input tiles from A or B. With naive PID assignment, adjacent tiles map to consecutive workgroup IDs—and thus to different XCDs. Since each XCD has a separate L2 cache, shared input data must be reloaded from HBM on each XCD, wasting memory bandwidth.

Consider v7 with shape 4096×4096 and BLOCK_M=BLOCK_N=256. The output is divided into 16×16 = 256 tiles. With row-major PID assignment and round-robin XCD distribution, workgroups on XCD 0 are spread across all rows:

<img src="../images/v7_grid.png" width="600">

XCD 0 receives workgroups from every row of the output grid. As a result, XCD 0 must load the **entire A matrix** (all 16 row-strips) but only 1/8 of B (2 column-strips). The same pattern applies to all XCDs—each requires the full A matrix, resulting in poor L2 cache reuse.

### 3.2 XCD-Aware PID Remapping

The first optimization remaps PIDs so that consecutive tiles land on the **same XCD**:

```python
@gluon.jit
def get_pids(M, N, BM, BN, GRID_MN, NUM_XCDS, GROUP_SIZE_M):
    pid = gl.program_id(axis=0)

    if NUM_XCDS != 1:
        pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
        tall_xcds = GRID_MN % NUM_XCDS
        tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS

        if xcd < tall_xcds:
            pid = xcd * pids_per_xcd + local_pid
        else:
            pid = tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1) + local_pid
    ...
```

With XCD remapping alone (GM=1), each XCD receives a contiguous block of 32 tiles arranged in 2 rows × 16 columns:

<img src="../images/v8_grid_xcd_GM1.png" width="600">

However, this layout still requires the **entire B matrix** (all 16 column-strips) and only 1/8 of A (2 row-strips) per XCD. The total data footprint per XCD is unchanged—we have simply swapped which matrix is fully loaded.

### 3.3 Workgroup Swizzling with GROUP_SIZE_M

To reduce the data footprint per XCD, we reshape the workgroup layout using GROUP_SIZE_M:

```python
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
```

With GM=4, the 32 workgroups per XCD are arranged in a 4×8 grid:

<img src="../images/v8_grid_xcd_GM4.png" width="600">

Now each XCD only requires **1/4 of A** (4 row-strips) and **1/2 of B** (8 column-strips). The total data footprint per XCD is significantly reduced compared to either v7 or v8 with GM=1.

### 3.4 Math Model for Optimal GM

The configurations above can be analyzed mathematically. Given:
- Total workgroups: 256
- Workgroups per XCD: P = 32
- Workgroup layout per XCD: GM × ⌈P/GM⌉

Each XCD loads:
- From A: GM row-strips
- From B: ⌈P/GM⌉ column-strips

Total data per XCD is proportional to GM + ⌈P/GM⌉.

**Optimization Problem**: Find integer GM that minimizes $f(\text{GM}) = \text{GM} + \lceil P/\text{GM} \rceil$.

For the continuous relaxation:

$$f(x) = x + \frac{P}{x}$$

$$f'(x) = 1 - \frac{P}{x^2} = 0 \quad \Rightarrow \quad x = \sqrt{P}$$

For P = 32, $\sqrt{32} \approx 5.66$.

Evaluating f(GM) for different values:

| GM | ⌈P/GM⌉ | f(GM) | Configuration |
|----|--------|-------|---------------|
| 16 |      2 |    18 | v7 (no XCD remapping) |
|  2 |     16 |    18 | v8 GM=1 (XCD remapping only) |
|  4 |      8 |    12 | v8 GM=4 |
|  6 |      6 |    12 | v8 GM=6 |
|  8 |      4 |    12 | v8 GM=8 |

The optimal values are GM = 4, 6, or 8, all achieving f(GM) = 12. The math model confirms:
- v7 (effectively GM=16) and v8 GM=1 (effectively GM=2) have the same suboptimal data footprint
- GM = 4, 6, or 8 all achieve the minimum data footprint

### 3.5 Validation

The math model predicts that GM = 4, 6, or 8 should achieve better L2 locality than v8 (no XCD remapping) or v9 with GM = 1. Hardware counter measurements on MI355 at M=N=4096, K=8192, fp16, with the full plugin stack (measured on an earlier pin) confirm this:

| Configuration                  | TCC_EA0_RDREQ_DRAM_sum | TCP_TCC_READ_REQ_sum |
|--------------------------------|------------------------|----------------------|
| v8 (no XCD remapping)          |              5,282,502 |           16,777,216 |
| v9 GM=1 (XCD remapping only)   |              6,070,335 |           16,777,216 |
| v9 GM=4                        |              4,100,918 |           16,777,216 |
| v9 GM=6                        |              4,331,455 |           16,777,216 |
| v9 GM=8                        |              4,362,222 |           16,777,216 |

**Counter Definitions**:
- **TCP_TCC_READ_REQ_sum**: Requests from L1 to L2. All configurations have identical values since all workgroups perform the same computation.
- **TCC_EA0_RDREQ_DRAM_sum**: Requests from L2 to MALL (memory-side last-level cache), indicating L2 cache misses.

**Observations**:
- v8 (no XCD remapping) and v9 GM=1 (XCD remapping with the suboptimal grouping) sit at the high end of L2 misses — ~5.3M and ~6.1M respectively. v9 GM=1 is *worse* than v8 because XCD remapping with GM=1 forces a column-heavy access pattern across each XCD's 32 workgroups, which is the f(GM) = 18 case in §3.4.
- GM = 4, 6, and 8 all land at ~4.1–4.4M, matching the math model's prediction that any of those three minimizes f(GM) = 12. GM=4 is slightly best at this shape, but the spread between GM=4/6/8 is small.
- Reduced L2 traffic translates to higher sustained TFLOPS in steady-state operation: lower L2 miss volume reduces HBM and inter-XCD traffic, lowering power consumption, which lets the GPU sustain a higher boost clock.

Counters are collected using:
```bash
# v8 (no XCD remapping)
python scripts/run_counter_collection.py --kernel a16w16 --versions 8 --configs llir+amdgcnas --K 8192 --dtype fp16 --counters TCC_EA0_RDREQ_DRAM_sum,TCP_TCC_READ_REQ_sum

# v9 with GM=1, 4, 6, 8 — vary GROUP_SIZE_M in v9_beyond_hotloop/matmul_kernel.py's matmul() launcher
python scripts/run_counter_collection.py --kernel a16w16 --versions 9 --configs llir+amdgcnas --K 8192 --dtype fp16 --counters TCC_EA0_RDREQ_DRAM_sum,TCP_TCC_READ_REQ_sum
```

### 3.6 Tile Mapping Without a Runtime Division

`get_pids` divides by `num_pid_in_group = GROUP_SIZE_M * cdiv(N, BN)`, a runtime value. The GPU has no integer divide instruction, so the compiler emits a reciprocal-and-correct sequence (`v_rcp_iflag_f32`, conversions, multiply-highs and fix-up steps), and it needs a second one for `% group_size_m`, which is also a runtime value because the last group may be short. Every workgroup runs both before it can compute its first load address.

hipBLASLt avoids this with a magic number computed on the host. For a divisor `d`, `magic = ceil(2^32 / d)` gives `(pid * magic) >> 32 == pid // d` for every `pid` with `pid * d < 2^32` (proof in `group_div_magic`). When `cdiv(M, BM)` is a multiple of `GROUP_SIZE_M`, every group is full, so `group_size_m` is the constexpr `GROUP_SIZE_M` and the second division becomes a shift and a mask. `get_pids_magic` in [`kernels/gemm/utils/common.py`](../../../utils/common.py) is `get_pids` written that way:

```python
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = ((pid.to(gl.int64) * MAGIC) >> 32).to(gl.int32)  # pid // num_pid_in_group
pid_in_group = pid - group_id * num_pid_in_group
pid_m = group_id * GROUP_SIZE_M + pid_in_group % GROUP_SIZE_M
pid_n = pid_in_group // GROUP_SIZE_M
```

The launcher computes `MAGIC = group_div_magic(M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)`. It returns `None` when the groups are not all full, and the kernel then falls back to `get_pids` (`USE_MAGIC=False`). The tile assignment is identical either way, so the output is bit-identical.

At M = N = 4096 the code before the first global load drops from 128 instructions to 89, with no `v_rcp`. The saving per workgroup is small (about 200 cycles in our measurements), because the first loads also wait for the kernel arguments to arrive from memory.

For an explanation of MFMA efficiency and how to measure it, see [MFMA Efficiency](../../../../../docs/mfma_efficiency.md).

## 4. The Epilogue

After the loop, each wave still runs the last two K steps (256 MFMAs, 4,096 cycles) and stores its share of the 256x256 C tile (32 `buffer_store_dwordx4`). The epilogue inherited from v8 took about 12.8k cycles per workgroup at M = N = 4096 (bf16, MI350X, measured with in-kernel `s_memtime` stamps at loop exit and after the last store), so the MFMAs were busy only a third of the time. Four things made it long:

1. **Stores start late.** The last two K steps run region by region, as in the loop (tl, bl, tr, br per K step). No quadrant is final until the second K step, so the first store issues after 192 of the 256 MFMAs, and the 32 stores then compete in a short burst at the end.
2. **AGPR copies.** The register allocator moves accumulators between AGPRs around the final MFMAs: 208 `v_accvgpr_mov` plus 32 extra `v_accvgpr_read`.
3. **An LDS round trip.** `convert_layout` from the MFMA accumulator layout to the 16-byte store layout goes through shared memory: 32 `ds_write`, 32 `ds_read` and their barriers.
4. **A write-back at kernel end.** C stores are write-back, so lines stay dirty in L2. At kernel end half of C (16 MiB at 4096x4096 bf16) is still in L2 and is written back before the next launch can start; the gap between launches is about 4.3 µs.

### 4.1 Quadrant-Major Order

The epilogue now finishes one quadrant at a time: both K steps of tl, then its store, then tr, bl and br. The first store issues after 64 of the 256 MFMAs, and each quadrant's stores overlap the next quadrant's MFMAs. The order tl, tr, bl, br lets consecutive quadrants share an A operand, and each LDS operand is loaded once:

```python
acc_tl = gl.amd.cdna3.mfma(a_top, b_left, acc_tl, cd_regclass="a")
gl.amd.cdna4.async_copy.wait_group(2)
a_top_g = smemA_top.index(g_idx).load(dotOpLayoutA)
b_left_g = smemB_left.index(g_idx).load(dotOpLayoutB)
acc_tl = gl.amd.cdna3.mfma(a_top_g, b_left_g, acc_tl, cd_regclass="v")
b_right = smemB_right.index(l_idx).load(dotOpLayoutB)

c_tl = acc_tl.to(a_ptr.dtype.element_ty)
c_tl = _unpermute_n(c_tl, layout=gStoreLayoutC)
gl.amd.cdna3.buffer_store(ptr=c_base, offsets=c_tl_offsets, stored_value=c_tl, cache=".wt")
# ... tr, bl, br in the same pattern
```

### 4.2 VGPR Results for the Last K Step

Each quadrant's final MFMA passes `cd_regclass="v"`, so its result lands in VGPRs, where the conversion to bf16/fp16 reads it. An MFMA reads its accumulator input from the same register class it writes, so each AGPR is read into a VGPR exactly once (256 `v_accvgpr_read`) and no `v_accvgpr_mov` remains.

> [!NOTE]
> This result is sensitive to register allocation: other combinations of these epilogue changes compiled with 244–500 `v_accvgpr_mov` in our experiments. Check the instruction counts after changing this code.

### 4.3 Storing Straight From the MFMA Registers

A 16-byte store needs 8 consecutive columns in one lane. In the MFMA accumulator layout a lane holds 4 consecutive columns (column bits n1, n2 are register bits), and its next 4 registers are 32 columns away (n32 is also a register bit). Bits n4 and n8 select the lane and n16 the wave. That is why v8 converted the layout through LDS.

The fix, borrowed from hipBLASLt, permutes the B columns as they are loaded. Column position j of the B tile, which becomes accumulator column j, loads global column τ(j), where τ moves bit j32 to bit 2 and shifts bits j4, j8 and j16 up by one place:

```python
# offs_bn: (n64 n32 n16 n8 n4 n2 n1) -> (n64 n16 n8 n4 n32 n2 n1)
offs_bn = (offs_bn & 0b1000011) | ((offs_bn & 0b0011100) << 1) | ((offs_bn & 0b0100000) >> 3)
```

After this, a lane's register bits j1, j2 and j32 hold C column bits n1, n2 and n4: 8 consecutive columns. The permutation changes only the B load offsets, computed once in the prologue. A, B and C in memory are unchanged, and the hot loop is instruction-for-instruction the same.

In the epilogue, `_unpermute_n` tells the compiler which C column each accumulator element holds. It splits the 128 columns into 7 index bits, permutes them and merges them back (`reshape` / `permute` / `reshape`), then converts to the store layout `gStoreLayoutC`, written as a `DistributedLinearLayout` with register bits n1, n2, n4. Both steps only rename registers, so they compile to no instructions. The epilogue has no `ds_write`, `ds_read` or barrier for C.

### 4.4 Write-Through C Stores

`cache=".wt"` (`sc0 sc1` on gfx950) writes each C line through L2 as it is stored, instead of leaving it dirty until the end-of-kernel write-back. This roughly halves the gap between launches (4.3 → about 2 µs at K = 512). The write-back counter (`TCC_ALL_TC_OP_WB_WRITEBACK`) drops from 131k lines (16 MiB) to near zero.

### 4.5 What Changed in the Instruction Stream

Whole kernel, M = N = 4096 (`llir+amdgcnas`):

| | v9 before | v9 now |
|---|---|---|
| Instructions | 2,304 | 1,808 |
| Before the first global load | 128 | 89 |
| `v_accvgpr_mov` | 208 | 0 |
| `v_accvgpr_read` | 288 | 256 |
| `ds_write` / `ds_read` | 32 / 160 | 0 / 128 |
| `s_barrier` | 30 | 11 |
| C stores | `buffer_store_dwordx4` | `buffer_store_dwordx4 ... sc0 sc1` |
| VGPRs / spills | 456 / 0 | 508 / 0 |

The hot loop is unchanged.

## 5. Performance

### 5.1 The Prologue and Epilogue Changes (§3.6, §4)

Measured on an MI350X, Triton `gfx950-tutorial-v3.0`, ROCm 7.2.4, `llir+amdgcnas`, M = N = 4096. Each variant ran back-to-back CUDA-graph replays for 8 s, in two passes with the variants in opposite order, and the table gives the mean time per launch. The clock is the mean over the 8 XCDs of in-kernel `s_memtime` / `s_memrealtime` stamps; the per-XCD clocks from AGT telemetry show the same changes. "Before" is v9 without §3.6 and §4.

| dtype | K | Before (µs) | Now (µs) | Change | TFLOPS before → now | Clock (MHz) before → now |
|-------|---|-------------|----------|--------|---------------------|--------------------------|
| bf16 |  512 |  22.28 |  18.26 | −18.0% |  771 →  941 | 1799 → 1794 |
| bf16 | 1024 |  33.16 |  31.30 |  −5.6% | 1036 → 1098 | 1695 → 1621 |
| bf16 | 2048 |  57.83 |  56.53 |  −2.2% | 1188 → 1216 | 1579 → 1503 |
| bf16 | 4096 | 106.51 | 105.52 |  −0.9% | 1290 → 1303 | 1531 → 1479 |
| bf16 | 8192 | 207.34 | 206.92 |  −0.2% | 1326 → 1328 | 1507 → 1484 |
| fp16 |  512 |  23.29 |  19.10 | −18.0% |  738 →  900 | 1761 → 1719 |
| fp16 | 8192 | 221.33 | 220.03 |  −0.6% | 1242 → 1249 | 1418 → 1391 |

The saving is a fixed amount of work per workgroup, so it matters most at small K. From K = 1024 on, the chip runs at or near its 1000 W package power limit. The saved cycles raise the MFMA duty cycle, and the power controller answers with a lower clock, which gives back part of the gain. At K = 8192 only a fraction of a percent remains.

### 5.2 L2 Locality (§3.1–3.5)

Measured on a well-performing MI355X, Triton `gfx950-tutorial-v3.0`, plain rocprofv3 with
rotating tensors (1000 dispatches, last-100 average), 4096x4096x8192 fp16. `llir+amdgcnas` is
the shipping stack.

> [!NOTE]
> This table was measured before the changes in §3.6 and §4.

| Version              | Config          | TFLOPS | VGPRs | Spills | MFMA Eff. |
|----------------------|-----------------|--------|-------|--------|-----------|
| v8_sliceMN           | `base`          |   1310 |   456 |      0 |    71.51% |
| v9_beyond_hotloop    | `base`          |   1354 |   456 |      0 |    71.77% |
| v8_sliceMN           | `llir`          |   1555 |   456 |      0 |    95.78% |
| v9_beyond_hotloop    | `llir`          |   1594 |   456 |      0 |    95.49% |
| v8_sliceMN           | `llir+amdgcnas` |   1583 |   456 |      0 |    98.58% |
| v9_beyond_hotloop    | `llir+amdgcnas` |   1600 |   456 |      0 |    98.32% |

v9 adds no instructions to the hot loop — the gain is entirely outside it, from the L2
locality the XCD-aware PID remapping buys. MFMA efficiency is essentially unchanged (the loop
is the same loop); throughput rises because lower L2 and inter-XCD traffic means lower power,
and lower power means a higher sustained clock. This is the one version in the series whose
benefit does **not** show up in the cycle-based metric, which is exactly why both numbers are
quoted here.

## 6. Summary

This version demonstrates optimizations beyond the hot loop:

- **L2 cache locality**: XCD-aware PID remapping and workgroup swizzling (GROUP_SIZE_M) reduce L2 misses by ~30% (5.28M → 4.10M for the optimal GM=4 configuration on MI355 at K=8192), lowering HBM and inter-XCD traffic. The math model in §3.4 makes the optimal GM choice predictable: minimize GM + ⌈P/GM⌉ where P is workgroups per XCD.

- **Tile mapping without a runtime division**: a host-computed magic number replaces the division in the PID mapping when every GROUP_SIZE_M group is full (§3.6).
- **A shorter epilogue**: quadrant-major order, VGPR results for the last K step, B columns permuted so C is stored straight from the MFMA registers, and write-through C stores (§4). The epilogue has no AGPR copies, no LDS round trip and no end-of-kernel write-back.

The hot loop is unchanged from v8, which already covers M+N slicing, async-copy pipelining and quadrant-level store interleaving. v9's contributions sit entirely outside the loop: workgroup placement, the prologue and the epilogue.

Combined with optimizations from previous versions (pipelining, local prefetch, loop unrolling, M+N slicing), this kernel achieves measurable additional throughput over v8 in healthy GPU power state. Most of the absolute uplift in the a16w16 series lands in v7–v8; v9 contributes the last few percent through L2 locality.
