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

Previous versions focused on improving MFMA efficiency inside the loop—maximizing compute utilization on each CU through pipelining, prefetching, and register pressure management. v8's epilogue (quadrant-level stores with single-MFMA spacing) already handles store-burst contention well across K, so this version looks outside the loop entirely: at **where each workgroup's data comes from**.

Every L2 miss goes out to the MALL or HBM, often across XCDs. The loop then waits longer for its loads, and the traffic costs power, which under the power cap costs clock (as discussed in v7 regarding DIDT protection). Both are governed by L2 cache reuse across workgroups.

The second lever is the work outside the loop itself. Every workgroup computes its tile coordinates and issues its first loads (the prologue), and after the loop it runs the last two K steps and stores its C tile (the epilogue). At M = N = 4096 with 256 tiles, one per CU, this fixed work weighs most on short launches: without the changes below, the MFMAs fill only 37% of the cycles of a K = 512 launch (bf16), against 86% at K = 8192.

This version addresses both:

- **L2 cache locality** (Section 3.1–3.5): XCD-aware PID remapping and workgroup swizzling reduce L2 misses, so the loop waits less for its loads and the memory traffic draws less power.
- **Tile mapping without a runtime division** (Section 3.6): the division in the PID mapping becomes a multiply by a magic number computed on the host.
- **XCDs that share a tile start on different halves of it** (Section 3.7), so they do not all fetch the same half from memory at the same time.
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
- Reduced L2 traffic translates to higher sustained TFLOPS: lower L2 miss volume reduces the HBM and inter-XCD traffic the loop waits on (§4).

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

At M = N = 4096 this takes 39 of the 128 instructions before the first global load out, with no `v_rcp` left. On its own this does not shorten a launch measurably, even at K = 512: the first loads also wait for the kernel arguments to arrive from memory.

### 3.7 XCDs That Share a Tile Start on Different Halves

With the tile mapping above, two XCDs read each A tile and four read each B tile. Every XCD has its own L2, so each of them fetches the tile from memory. The kernel loads a tile as two halves, and without this section it always takes them in the same order: the top half of A before the bottom half, the left half of B before the right half. The workgroups start together, so the XCDs that share a tile ask memory for the same half at the same time.

`get_half_starts` in [`common.py`](../../../utils/common.py) reverses the order of A, of B, or of both for part of the workgroups:

```python
pid = gl.program_id(axis=0)  # its low 3 bits are the XCD number (8 XCDs)
m_top = ((pid ^ (pid_m >> 1)) & 1) * (BM // 2)
n_left = (((pid >> 1) ^ (pid_n >> 1)) & 1) * (BN // 2)
return m_top, BM // 2 - m_top, n_left, BN // 2 - n_left
```

![A 16 by 16 grid of workgroups with the quadrant each one computes first, and the quadrant order for each of the four starts.](images/half_starts.svg)

*M = N = 4096. Each square is one workgroup, drawn at its tile of C. The blue corner is the quadrant it computes first.*

- **XCDs that share a tile start on different halves.** In a row of the grid, one XCD starts on the top half of the A tile and the other on the bottom half (bit 0 of the XCD number). In a column, two XCDs start on the left half of the B tile and two on the right half (bit 1).
- **Workgroups of one XCD that share a tile start on the same half**, because the rule depends only on the XCD and on the tile. They can still reuse each other's lines in that XCD's L2.
- **Every XCD uses all four starts.** This is what `pid_m >> 1` and `pid_n >> 1` are for. The start also decides which quadrant of C is stored first. With the XCD bits alone, the C stores of the whole GPU reach only half of the memory channels at a time, and a K = 512 launch was 8% slower in our tests.

In the kernel, only the start offsets change: `a_top`, `b_left` and the names built from them now mean "the half loaded first", and each quadrant of C is stored where its halves belong. Every element of C still sums the same products in the same order, so the output is bit-identical. The hot loop is instruction-for-instruction the same, and the rule adds 11 instructions before the first global load.

Change in time per launch against the same kernel without the rule, M = N = 4096, measured as in §5.1:

| K = 512 (bf16) | 1024 (bf16) | 2048 (bf16) | 8192 (fp16) | 16384 (fp16) | 32768 (fp16) |
|---|---|---|---|---|---|
| −4.5% | −4.0% | −1.5% | +0.4% | −0.9% | −17.6% |

The gain is largest where memory is the limit. At K = 32768 the loop waits for its loads, and its MFMA efficiency goes from 60% to 94%. On larger grids the C stores gain as well: at M = N = 8192, K = 512 (bf16) the launch gets 18% shorter. Without the rule, the stores of all workgroups reach only half of the memory channels at a time on that grid.

The newest a8w8, a4w4 and 8-wave kernels use the same rule. In a8w8 a row reaches 64 KiB at K = 65536 instead of 32768, and there the rule takes 18% off the launch.

For an explanation of MFMA efficiency and how to measure it, see [MFMA Efficiency](../../../../../docs/mfma_efficiency.md).

## 4. The Epilogue

After the loop, each wave still runs the last two K steps (256 MFMAs, 4,096 cycles) and stores its share of the 256x256 C tile (32 `buffer_store_dwordx4`). The epilogue inherited from v8 takes about 13.6k cycles at M = N = 4096 (bf16, median of six thread traces), so the MFMAs are busy less than a third of the time. With the changes below it takes about 11.3k. Four things make v8's long:

1. **Stores start late.** The last two K steps run region by region, as in the loop (tl, bl, tr, br per K step). No quadrant is final until the second K step, so the first store issues after 192 of the 256 MFMAs, and the 32 stores then compete in a short burst at the end.
2. **AGPR copies.** The register allocator moves accumulators between AGPRs around the final MFMAs: 208 `v_accvgpr_mov` plus 32 extra `v_accvgpr_read`.
3. **An LDS round trip.** `convert_layout` from the MFMA accumulator layout to the 16-byte store layout goes through shared memory: 32 `ds_write`, 32 `ds_read` and their barriers.
4. **A write-back at kernel end.** C stores are write-back, so lines stay dirty in L2. At kernel end half of C (16 MiB at 4096x4096 bf16) is still in L2 and has to be written back before the launch completes.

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
c_tl_base = c_base + (m_top * stride_cm + n_left * stride_cn)
gl.amd.cdna3.buffer_store(ptr=c_tl_base, offsets=c_offsets, stored_value=c_tl, cache=".wt")
# ... tr, bl, br in the same pattern
```

### 4.2 VGPR Results for the Last K Step

Each quadrant's final MFMA passes `cd_regclass="v"`, so its result lands in VGPRs, where the conversion to bf16/fp16 reads it. An MFMA reads its accumulator input from the same register class it writes, so each AGPR is read into a VGPR exactly once (256 `v_accvgpr_read`) and no `v_accvgpr_mov` remains.

> [!NOTE]
> This result is sensitive to register allocation: other combinations of these epilogue changes compiled with 224–500 `v_accvgpr_mov` in our experiments. Computing the four quadrant pointers of C together, instead of each one right before its store, is enough to bring back 240. Check the instruction counts after changing this code.

### 4.3 Storing Straight From the MFMA Registers

A 16-byte store writes 8 consecutive columns of one row from one lane. The MFMA does not hand out its results that way. One MFMA multiplies 16 rows of A by 16 columns of B over 32 values of K and adds the result to a 16×16 tile of C. Each of the wave's 64 lanes gets 4 consecutive columns of one row, which is half a store:

![One 16x16x32 MFMA. Lane 0 supplies row 0 of A and column 0 of B for K 0-7, and receives columns 0-3 of row 0 of C: 8 of the 16 bytes of a store.](images/mfma_tile.svg)

*Orange and blue mark the columns that belong to the same 16-byte store. The MFMA reads the inputs of all 64 lanes together, so a lane's results are not made only from its own inputs.*

The other half has to come from another MFMA of the same wave. The wave's next tile is 32 columns further on, because columns 16-31 belong to another wave. So lane 0 holds columns 0-3 and 32-35: halves of two different stores. That is why v8 converted the layout through LDS.

The fix is borrowed from hipBLASLt. Column j of C depends only on column j of B, and the MFMA does not care which column it is given: whatever is loaded into a position comes out in the same position of C. So the kernel loads B's columns in an order that puts two matching halves in the same lane:

![Before: each lane holds halves of two stores, which are swapped through LDS. Now: lanes 0, 16, 32 and 48 hold columns 0-7, 8-15, 16-23 and 24-31 and store them directly.](images/direct_store.svg)

*Each color is one 16-byte store. The path from position to lane is the same in both halves of the figure. The wave's other tiles repeat the pattern.*

In terms of column bits: in the MFMA accumulator layout, bits n1, n2 and n32 are register bits of a lane, bits n4 and n8 select the lane, and n16 selects the wave. Column position j of the B tile loads global column τ(j), where τ moves bit j32 to bit 2 and shifts bits j4, j8 and j16 up by one place:

```python
# offs_bn: (n64 n32 n16 n8 n4 n2 n1) -> (n64 n16 n8 n4 n32 n2 n1)
offs_bn = (offs_bn & 0b1000011) | ((offs_bn & 0b0011100) << 1) | ((offs_bn & 0b0100000) >> 3)
```

After this, a lane's register bits j1, j2 and j32 hold C column bits n1, n2 and n4: 8 consecutive columns. The permutation changes only the B load offsets, computed once in the prologue. A, B and C in memory are unchanged, and the hot loop is instruction-for-instruction the same. It does change which 8 columns of B one `buffer_load` fetches. At K = 32768 in fp16 that alone would make a launch 2.2% longer, but the start order of §3.7 more than makes up for it (§5.1).

In the epilogue, `_unpermute_n` tells the compiler which C column each accumulator element holds. It splits the 128 columns into 7 index bits, permutes them and merges them back (`reshape` / `permute` / `reshape`), then converts to the store layout `gStoreLayoutC`, written as a `DistributedLinearLayout` with register bits n1, n2, n4. Both steps only rename registers, so they compile to no instructions. The epilogue has no `ds_write`, `ds_read` or barrier for C.

### 4.4 Write-Through C Stores

`cache=".wt"` (`sc0 sc1` on gfx950) writes each C line through L2 as it is stored, instead of leaving it dirty until the end-of-kernel write-back. The write-back counter (`TCC_ALL_TC_OP_WB_WRITEBACK`) drops from 131k lines (16 MiB) per launch to zero. This is worth more than half of the gain at K = 1024: with write-back stores and everything else the same, a launch is 5.5% shorter instead of 11.0%.

### 4.5 What Changed in the Instruction Stream

Whole kernel, M = N = 4096 (`llir+amdgcnas`):

| | v9 before | v9 now |
|---|---|---|
| Instructions | 2,304 | 1,802 |
| Before the first global load | 128 | 100 |
| `v_accvgpr_mov` | 208 | 0 |
| `v_accvgpr_read` | 288 | 256 |
| `ds_write` / `ds_read` | 32 / 160 | 0 / 128 |
| `s_barrier` | 30 | 11 |
| C stores | `buffer_store_dwordx4` | `buffer_store_dwordx4 ... sc0 sc1` |
| VGPRs / spills | 456 / 0 | 500 / 0 |

The hot loop is unchanged.

## 5. Performance

### 5.1 The Changes Outside the Loop (§3.6, §3.7, §4)

Measured on one MI355X at its 1400 W power cap, Triton `gfx950-tutorial-v3.1`, `llir+amdgcnas`,
M = N = 4096: graph replay of back-to-back dispatches over rotating cold input sets, a 0.25 s warm-up
and then a 1 s window ([`docs/benchmarking.md`](../../../../../docs/benchmarking.md)), median of
three runs (the K = 16384 and 32768 rows: 11 runs). The clock is the mean over the 8 XCDs. The last
column is the change in time per launch against v9 without §3.6, §3.7 and §4, measured in the same
rounds.

| dtype | K | Time (µs) | TFLOPS | Clock (MHz) | Power (W) | Time vs. without §3.6, §3.7, §4 |
|-------|---|-----------|--------|-------------|-----------|---------------------------------|
| bf16 | 512 | 16.25 | 1057 | 2020 | 1400 | −16.5% |
| bf16 | 1024 | 27.44 | 1252 | 1828 | 1400 | −11.0% |
| bf16 | 2048 | 48.10 | 1429 | 1800 | 1400 | −7.0% |
| bf16 | 4096 | 88.51 | 1553 | 1713 | 1400 | −2.8% |
| bf16 | 8192 | 170.02 | 1617 | 1705 | 1400 | −1.6% |
| fp16 | 512 | 16.99 | 1011 | 1887 | 1400 | −15.1% |
| fp16 | 8192 | 179.76 | 1529 | 1630 | 1400 | −0.6% |
| fp16 | 16384 | 354.02 | 1553 | 1625 | 1400 | −1.1% |
| fp16 | 32768 | 703.10 | 1564 | 1619 | 1400 | −15.8% |

The shorter prologue and epilogue save a fixed amount of work per workgroup, so they matter most at small K. With these changes the GPU is at its 1400 W power cap at every K. The saved cycles raise the MFMA duty cycle, and at the cap the clock comes down, which gives back part of the gain: at K = 512 it falls from 2250 to 2020 MHz. At K = 8192 and 16384 about 1% remains.

At K = 32768 in fp16 the loop waits for memory: without these changes its MFMA efficiency is 64%, against 96% at K = 8192. There the gain comes from §3.7: the launch is 16% shorter and the loop runs at 94%.

### 5.2 v9 Against v8

Measured on one MI355X at its 1400 W power cap, Triton `gfx950-tutorial-v3.1`, 4096x4096x8192
fp16: graph replay of back-to-back dispatches over rotating cold input sets, a 0.25 s warm-up and
then a 1 s window ([`docs/benchmarking.md`](../../../../../docs/benchmarking.md)), median of three
runs. MFMA efficiency is from an ATT trace of the dispatch in the middle of the window (v9
`llir+amdgcnas`: the median of four traces). `llir+amdgcnas` is the shipping stack.

| Version              | Config          | TFLOPS | VGPRs | Spills | MFMA Eff. |
|----------------------|-----------------|--------|-------|--------|-----------|
| v8_sliceMN           | `base`          |   1241 |   456 |      0 |    69.87% |
| v9_beyond_hotloop    | `base`          |   1286 |   500 |      0 |    72.00% |
| v8_sliceMN           | `llir`          |   1476 |   456 |      0 |    91.27% |
| v9_beyond_hotloop    | `llir`          |   1514 |   500 |      0 |    93.36% |
| v8_sliceMN           | `llir+amdgcnas` |   1485 |   456 |      0 |    93.75% |
| v9_beyond_hotloop    | `llir+amdgcnas` |   1529 |   500 |      0 |    96.49% |

v9 adds no instructions to the hot loop: the gain comes from outside it. At K=8192 v9 is 2.6%
(`llir`) and 3.0% (`llir+amdgcnas`) faster than v8, while the clock in the window moves by under 1%
(1654 → 1644 MHz and 1635 → 1630 MHz). About 2% of that is the L2 locality of the XCD-aware PID
remapping: the same loop spends fewer cycles waiting for its loads. The rest is the shorter epilogue.
The share of L2 locality grows with K: at K=16384 v9 runs at 1553 TFLOPS and 95.0% against v8's 1369
and 85.1% ([v8 §5](../v8_sliceMN/README.md#5-performance-analysis)), and §3.6, §3.7 and §4 make up only
1.1% of that (§5.1).

## 6. Summary

This version demonstrates optimizations beyond the hot loop:

- **L2 cache locality**: XCD-aware PID remapping and workgroup swizzling (GROUP_SIZE_M) reduce L2 misses by ~30% (5.28M → 4.10M for the optimal GM=4 configuration on MI355 at K=8192), lowering HBM and inter-XCD traffic. The math model in §3.4 makes the optimal GM choice predictable: minimize GM + ⌈P/GM⌉ where P is workgroups per XCD.

- **Tile mapping without a runtime division**: a host-computed magic number replaces the division in the PID mapping when every GROUP_SIZE_M group is full (§3.6).
- **Start halves**: XCDs that share an A or B tile load its two halves in opposite order (§3.7). A K = 32768 launch in fp16 gets 18% shorter, and the hot loop does not change.
- **A shorter epilogue**: quadrant-major order, VGPR results for the last K step, B columns permuted so C is stored straight from the MFMA registers, and write-through C stores (§4). The epilogue has no AGPR copies, no LDS round trip and no end-of-kernel write-back.

The hot loop is unchanged from v8, which already covers M+N slicing, async-copy pipelining and quadrant-level store interleaving. v9's contributions sit entirely outside the loop: workgroup placement, the prologue and the epilogue.

Combined with optimizations from previous versions (pipelining, local prefetch, loop unrolling, M+N slicing), this kernel achieves measurable additional throughput over v8. Most of the absolute uplift in the a16w16 series lands in v7–v8; v9 contributes the last 3% at K=8192 and 13% at K=16384, mostly through L2 locality. At small K the shorter epilogue matters more: it takes 16% off a K=512 launch.
