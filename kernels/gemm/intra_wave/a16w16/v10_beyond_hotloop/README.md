# v10_beyond_hotloop — Optimizations Beyond the Hot Loop

<p align="center">
  <img src="../v8_sliceMN/images/maturity_radar.png" alt="v8_sliceMN optimization maturity (previous)" width="300">
  &nbsp;&nbsp;
  <img src="images/maturity_radar.png" alt="v10_beyond_hotloop optimization maturity (current)" width="300">
</p>

**Optimization maturity (rough).** Left = previous (`v8_sliceMN`), right = this version (`v10_beyond_hotloop`). Axes — codegen, global latency, LDS latency, LDS bank conflict, scheduling, L2 locality — are defined in the [`v0_naive` README](../v0_naive/README.md); each version pushes the axes it improves toward the dashed "optimal" envelope.


## 1. Directory Structure

```
v10_beyond_hotloop/
├── matmul_kernel.py    # The kernel implementation
└── README.md           # This file
```

## 2. Motivation

Previous versions focused on MFMA efficiency inside the loop: maximizing compute utilization on each CU through pipelining, prefetching, and register pressure management. This version leaves the loop as it is and looks outside it, at two costs:

- **The fixed work of each workgroup.** Every workgroup computes its tile coordinates and issues its first loads (the prologue), and after the loop it runs the last two K steps and stores its C tile (the epilogue). This work does not shrink with K, so it weighs most on short launches: at M = N = 4096 (bf16), v8's MFMAs fill only 37% of the cycles of a K = 512 launch, against 85% at K = 8192.
- **The memory traffic.** Every L2 miss goes out to the MALL or HBM, often across XCDs. The loop then waits longer for its loads, and the traffic costs power, which under the power cap costs clock (as discussed in v7 regarding DIDT protection).

Two sections deal with each:

- **A shorter prologue** (Section 3): the division in the tile mapping becomes a multiply by a magic number computed on the host.
- **A shorter epilogue** (Section 4): quadrant-major order, VGPR results for the last K step, stores straight from the MFMA registers, and write-through C stores.
- **L2 cache locality** (Section 5): XCD-aware PID remapping and workgroup swizzling reduce L2 misses, so the loop waits less for its loads and the memory traffic draws less power. On smaller grids the host chooses the swizzling from the number of tiles.
- **HBM efficiency** (Section 6): XCDs that share a tile start on different halves of it, so that loads and stores use more of the memory at the same time. Larger grids are handed out in blocks of 16 × 16 tiles, so that XCDs share tiles there too. On smaller grids the host chooses which XCDs start on which half.

## 3. A Shorter Prologue

Before its first load, a workgroup has to find out which tile of C it computes and set up the load addresses. All it knows at the start is its number, `pid`. The tile mapping turns that number into the tile's row and column, `pid_m` and `pid_n`.

### 3.1 Tile Mapping Without a Runtime Division

v9 hands out the tiles in groups of `GROUP_SIZE_M` rows (Section 5 explains why). `get_pids`, the direct way to write this mapping, divides by `num_pid_in_group = GROUP_SIZE_M * cdiv(N, BN)`, a runtime value. The GPU has no integer divide instruction, so the compiler emits a reciprocal-and-correct sequence (`v_rcp_iflag_f32`, conversions, multiply-highs and fix-up steps), and it needs a second one for `% group_size_m`, which is also a runtime value because the last group may be short. Every workgroup runs both before it can compute its first load address.

hipBLASLt has a way around such divisions: the host computes a magic number, and the kernel multiplies by it instead of dividing.[^magic] For a divisor `d`, `magic = ceil(2^32 / d)` gives `(pid * magic) >> 32 == pid // d` for every `pid` with `pid * d < 2^32` (proof in `group_div_magic`). When `cdiv(M, BM)` is a multiple of `GROUP_SIZE_M`, every group is full, so `group_size_m` is the constexpr `GROUP_SIZE_M` and the second division becomes a shift and a mask. `get_pids_magic` in [`kernels/gemm/utils/common.py`](../../../utils/common.py) is `get_pids` written that way:

```python
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = ((pid.to(gl.int64) * MAGIC) >> 32).to(gl.int32)  # pid // num_pid_in_group
pid_in_group = pid - group_id * num_pid_in_group
pid_m = group_id * GROUP_SIZE_M + pid_in_group % GROUP_SIZE_M
pid_n = pid_in_group // GROUP_SIZE_M
```

The launcher computes `MAGIC = group_div_magic(M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)`. It returns `None` when the groups are not all full, and the kernel then falls back to `get_pids` (`USE_MAGIC=False`). The tile assignment is identical either way, so the output is bit-identical. Grids with more than 16 rows of tiles use a third mapping, `get_pids_blocks`, written the same way (§6.2).

This makes the prologue 39 instructions shorter than with `get_pids`, and no `v_rcp` is left. On its own it does not shorten a launch measurably, even at K = 512: the first loads also wait for the kernel arguments to arrive from memory.

## 4. A Shorter Epilogue

After the loop, each wave still runs the last two K steps (256 MFMAs, 4,096 cycles) and stores its share of the 256x256 C tile (32 `buffer_store_dwordx4`). v8's epilogue takes about 13.6k cycles at M = N = 4096 (bf16, median of six thread traces), so the MFMAs are busy less than a third of the time. v9's takes about 12.0k. Four things make v8's long:

1. **Stores start late.** The last two K steps run region by region, as in the loop (tl, bl, tr, br per K step). No quadrant is final until the second K step, so no store can issue before 192 of the 256 MFMAs, and the 32 stores then compete in a short burst at the end.
2. **AGPR copies.** The register allocator moves accumulators between AGPRs around the final MFMAs: 208 `v_accvgpr_mov` plus 32 extra `v_accvgpr_read`.
3. **An LDS round trip.** `convert_layout` from the MFMA accumulator layout to the 16-byte store layout goes through shared memory: 32 `ds_write`, 32 `ds_read` and their barriers.
4. **A write-back at kernel end.** C stores are write-back, so lines stay dirty in L2. At kernel end half of C (16 MiB at 4096x4096 bf16) is still in L2 and has to be written back before the launch completes.

### 4.1 Quadrant-Major Order

v9's epilogue finishes one quadrant at a time: both K steps of tl, then its store, then tr, bl and br. The first store can issue after 64 of the 256 MFMAs, and each quadrant's stores overlap the next quadrant's MFMAs. The order tl, tr, bl, br lets consecutive quadrants share an A operand, and each LDS operand is loaded once:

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

`m_top` and `n_left` say which half of the tile a workgroup loads first. For now, read both as 0; §6 explains why they vary.

### 4.2 VGPR Results for the Last K Step

Each quadrant's final MFMA passes `cd_regclass="v"`, so its result lands in VGPRs, where the conversion to bf16/fp16 reads it. An MFMA reads its accumulator input from the same register class it writes, so each AGPR is read into a VGPR exactly once (256 `v_accvgpr_read`) and no `v_accvgpr_mov` remains.

> [!NOTE]
> This result is sensitive to register allocation: other combinations of these epilogue changes compiled with 224–500 `v_accvgpr_mov` in our experiments. Computing the four quadrant pointers of C together, instead of each one right before its store, is enough to bring back 240. Check the instruction counts after changing this code.

### 4.3 Storing Straight From the MFMA Registers

A 16-byte store writes 8 consecutive columns of one row from one lane, because each element of C has 2 bytes. The MFMA does not hand out its results that way. One MFMA multiplies 16 rows of A by 16 columns of B over 32 values of K and adds the result to a 16×16 tile of C, and each of the wave's 64 lanes gets only 4 consecutive columns of one row. Two MFMAs of the same wave give a lane 8 columns, but not 8 consecutive ones:

![B's columns loaded in order. After two MFMAs lane 0 holds columns 0-3 and 32-35 of C, two separate pieces of 8 bytes, so v8 swaps halves between lanes through LDS before it stores.](images/b_columns_in_order.svg)

*Column j of C is computed from column j of B, so the number in each element of C is the B column it comes from. In each group of 16 lanes, every lane holds one row. Both MFMAs use the same 16 rows of A, which are not drawn.*

Lane 0 holds columns 0-3 and 32-35: halves of two different stores. Columns 4-7 come out of the same MFMA, but in lane 16. That is why v8 converted the layout through LDS.

The fix is an idea from hipBLASLt.[^vectorwidth] Column j of C depends only on column j of B, and the MFMA does not care which column it is given: whatever is loaded into a position comes out in the same position of C. So the kernel loads B's columns in an order that puts two matching halves in the same lane:

![B's columns permuted. After the same two MFMAs lanes 0, 16, 32 and 48 hold columns 0-7, 8-15, 16-23 and 24-31 of C, and each lane writes them with one 16-byte store.](images/b_columns_permuted.svg)

*The same two MFMAs with B's columns permuted. The highlighted columns moved; of the columns shown, only 0-3 are where they were. The lanes hold the same positions of each tile as before. The wave's other tiles repeat the pattern.*

The kernel permutes B's columns only in the addresses it loads them from. A, B and C in memory stay as they are, and so does the hot loop. The epilogue only has to tell the compiler which column of C each register holds, which costs no instructions, and the LDS round trip for C is gone. For the details, see `offs_bn`, `_unpermute_n` and `gStoreLayoutC` in [`matmul_kernel.py`](matmul_kernel.py).

### 4.4 Write-Through C Stores

`cache=".wt"` (`sc0 sc1` on gfx950) writes each C line through L2 as it is stored, instead of leaving it dirty until the end-of-kernel write-back. The write-back counter (`TCC_ALL_TC_OP_WB_WRITEBACK`) drops from 131k lines (16 MiB) per launch in v8 to zero. At K = 1024, v9 with write-back stores and everything else the same loses 5.8% of its TFLOPS.

## 5. L2 Cache Locality

Throughout this section, we use **GM** as shorthand for **GROUP_SIZE_M**.

### 5.1 The Problem: Poor L2 Reuse Across XCDs

gfx942 and gfx950 have 8 XCDs (Accelerator Compute Dies), each with its own L2 cache. The hardware distributes workgroups across XCDs in round-robin order: workgroup 0 goes to XCD 0, workgroup 1 to XCD 1, and so on.

This creates a problem for cache reuse. Adjacent output tiles often share input tiles from A or B. With naive PID assignment, adjacent tiles map to consecutive workgroup IDs—and thus to different XCDs. Since each XCD has a separate L2 cache, shared input data must be reloaded from HBM on each XCD, wasting memory bandwidth.

Consider v7 with shape 4096×4096 and BLOCK_M=BLOCK_N=256. The output is divided into 16×16 = 256 tiles. With row-major PID assignment and round-robin XCD distribution, workgroups on XCD 0 are spread across all rows:

<img src="../images/v7_grid.png" width="600">

XCD 0 receives workgroups from every row of the output grid. As a result, XCD 0 must load the **entire A matrix** (all 16 row-strips) but only 1/8 of B (2 column-strips). The same pattern applies to all XCDs—each requires the full A matrix, resulting in poor L2 cache reuse.

### 5.2 XCD-Aware PID Remapping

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

### 5.3 Workgroup Swizzling with GROUP_SIZE_M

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

### 5.4 Math Model for Optimal GM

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

### 5.5 Validation

The math model predicts that GM = 4, 6, or 8 should achieve better L2 locality than v8 (no XCD remapping) or v9 with GM = 1. Hardware counter measurements on MI355 at M=N=4096, K=8192, fp16, with the full plugin stack confirm this:

| Configuration                  | TCC_EA0_RDREQ_DRAM_sum | TCP_TCC_READ_REQ_sum |
|--------------------------------|------------------------|----------------------|
| v8 (no XCD remapping)          |              4,854,589 |           16,777,216 |
| v9 GM=1 (XCD remapping only)   |              4,734,262 |           16,777,216 |
| v9 GM=4                        |              3,168,659 |           16,777,216 |
| v9 GM=6                        |              3,177,650 |           16,777,216 |
| v9 GM=8                        |              3,161,954 |           16,777,216 |

**Counter Definitions**:
- **TCP_TCC_READ_REQ_sum**: Requests from L1 to L2. All configurations have identical values since all workgroups perform the same computation.
- **TCC_EA0_RDREQ_DRAM_sum**: Requests from L2 to MALL (memory-side last-level cache), indicating L2 cache misses.

**Observations**:
- v8 (no XCD remapping) and v9 GM=1 (XCD remapping with the suboptimal grouping) have the most L2 misses, 4.9M and 4.7M. Both have f(GM) = 18 in §5.4: v8 needs all of A in each XCD, and v9 GM=1 all of B.
- GM = 4, 6, and 8 all land at 3.2M, as the model predicts for the three values with f(GM) = 12. That is 35% fewer misses than v8, close to the 33% that 12 against 18 gives.
- Reduced L2 traffic translates to higher sustained TFLOPS: lower L2 miss volume reduces the HBM and inter-XCD traffic the loop waits on (§7).

Counters are collected using:
```bash
# v8 (no XCD remapping)
python scripts/run_counter_collection.py --kernel a16w16 --versions 8 --configs llir+amdgcnas --K 8192 --dtype fp16 --counters TCC_EA0_RDREQ_DRAM_sum,TCP_TCC_READ_REQ_sum

# v9 with GM=1, 4, 6, 8 — set GROUP_SIZE_M after the tile_mapping() call in v10_beyond_hotloop/matmul_kernel.py's matmul() launcher
python scripts/run_counter_collection.py --kernel a16w16 --versions 10 --configs llir+amdgcnas --K 8192 --dtype fp16 --counters TCC_EA0_RDREQ_DRAM_sum,TCP_TCC_READ_REQ_sum
```

### 5.6 Smaller Grids

A grid of up to 256 tiles runs all at once, and GM = 4 is not always the best shape for it: each XCD may get fewer than 32 tiles, or the grid may be long and narrow. `tile_mapping` in [`common.py`](../../../utils/common.py) does the calculation of §5.4 for the grid at hand. It runs on the host, tries every GM, counts the tiles of A and B that the eight XCDs fetch in total, and takes the GM with the fewest. All it needs is the number of tiles in M and N.

| M × N | Tiles per XCD | GM | Tiles fetched, all XCDs | With GM = 4 |
|---|---|---|---|---|
| 1024 × 2048 | 4 | 2 | 32 | 40 |
| 3072 × 2048 | 12 | 3 | 56 | 64 |
| 6144 × 1024 | 12 | 1 | 56 | 72 |
| 6144 × 2048 | 24 | 6 | 80 | 96 |
| 4096 × 4096 | 32 | 4 | 96 | 96 |

When several values fetch equally few tiles, `tile_mapping` takes the one that suits §6.1 best. Grids with more than 256 tiles keep GM = 4, because 256 workgroups run at a time there too.

## 6. Optimize HBM Efficiency

Section 5 lowers how much data the XCDs fetch from memory. This section is about how well the HBM serves the traffic that is left.

With the tile mapping of Section 5, at M = N = 4096 two XCDs read each A tile and four read each B tile. Every XCD has its own L2, so each of them fetches the tile from memory. The kernel loads a tile as two halves, and without the rule below it always takes them in the same order: the top half of A before the bottom half, the left half of B before the right half. The workgroups start together, so the XCDs that share a tile ask memory for the same half at the same time.

### 6.1 XCDs That Share a Tile Start on Different Halves

`get_half_starts` in [`common.py`](../../../utils/common.py) reverses the order of A, of B, or of both for part of the workgroups:

```python
pid = gl.program_id(axis=0)  # its low 3 bits are the XCD number (8 XCDs)
half_m = (pid >> SPLIT_A[0]) ^ (pid_m >> 2)  # SPLIT_A[0] = 0 at M = N = 4096
m_top = (half_m & 1) * (BM // 2)
half_n = (pid >> SPLIT_B[0]) ^ (pid_n >> 1)  # SPLIT_B[0] = 1 at M = N = 4096
n_left = (half_n & 1) * (BN // 2)
return m_top, BM // 2 - m_top, n_left, BN // 2 - n_left
```

`SPLIT_A` and `SPLIT_B` name the bit of the XCD number that decides. Section 6.5 shows how the host chooses them for smaller grids.

![A 16 by 16 grid of workgroups with the quadrant each one computes first, and the quadrant order for each of the four starts.](images/half_starts.svg)

*M = N = 4096. Each square is one workgroup, drawn at its tile of C. The blue corner is the quadrant it computes first.*

- **XCDs that share a tile start on different halves.** In a row of the grid, one XCD starts on the top half of the A tile and the other on the bottom half (bit 0 of the XCD number). In a column, two XCDs start on the left half of the B tile and two on the right half (bit 1).
- **Workgroups of one XCD that share a tile start on the same half**, because at this grid size the rule depends only on the XCD and on the tile. They can still reuse each other's lines in that XCD's L2.
- **`pid_m >> 2` and `pid_n >> 1` spread the C stores.** The start also decides which quadrant of C is stored first. With the XCD bits alone, the C stores of the whole GPU reach only half of the memory channels at a time, and v9 lost 7% of its TFLOPS at K = 512 in our tests. So the start also changes with the tile number. Section 6.4 explains why A uses bit 2 of it, and shows that `pid_n` can also speed up the loads.

In the kernel, only the start offsets change: `a_top`, `b_left` and the names built from them now mean "the half loaded first", and each quadrant of C is stored where its halves belong. Every element of C still sums the same products in the same order, so the output is bit-identical. The hot loop is instruction-for-instruction the same, and the rule adds 10 instructions before the first global load.

### 6.2 Larger Grids: Tiles in Blocks of 16 × 16

The rule works on tiles that several XCDs read, and which tiles those are depends on what is computed at the same time. 256 workgroups run at once, 32 per XCD. `get_pids` gives each XCD `GRID_MN / 8` consecutive tiles. At M = N = 8192 that is 128 tiles, a full 4 rows × 32 columns, and every XCD starts at the left end of its own 4 rows. The workgroups that run together then cover 32 rows × 8 columns (left). Each A tile is read by a single XCD, so no other XCD can start on its other half.

![Two 32 by 32 grids of tiles for M = N = 8192. With get_pids the first 256 workgroups cover 32 rows by 8 columns, and A tile 0 is read by XCD 0 only. With get_pids_blocks they cover one block of 16 by 16 tiles, and A tile 0 is read by XCDs 0 and 1.](images/tile_blocks.svg)

*M = N = 8192, one square per tile of C. Blue: the tiles of the first 256 workgroups.*

For grids with more than 16 rows of tiles (M > 4096), v9 therefore hands out the tiles in blocks of 16 × 16 (`get_pids_blocks` in [`common.py`](../../../utils/common.py)). Workgroups that run together cover one block (right). Inside a block the mapping is the one of Section 5 on a 4096 × 4096 grid, so two XCDs share each A tile, four share each B tile, and each XCD still needs only 4 rows + 8 columns of tiles. Finding the block takes one more division by a runtime value, which again becomes a multiply by a magic number (§3.1).

`tile_block` decides on the host whether to use blocks. The grid has to divide into whole blocks; if it does not, the kernel keeps the mapping of Section 5. With 16 rows of tiles (M = 4096) that mapping already runs 16 rows × 16 columns together, for every N that is a multiple of 4096.

Change in TFLOPS against the kernel without blocks (bf16, median of five runs). That kernel uses bit 1 instead of bit 2 for A, which is faster without blocks (Section 6.4):

| M × N | K = 512 | 1024 | 2048 | 8192 | 65536 |
|---|---|---|---|---|---|
| 8192 × 8192 | +5.3% | +1.3% | +0.1% | +1.2% | +8.5% |
| 8192 × 4096 | +2.8% | — | — | — | +8.4% |

- **K = 65536 gains most.** There a row of A, and a column of B, is exactly 128 KiB long. With such a large power of two, the rows that are loaded together fall into few banks of the HBM, and the loop waits for memory. With 16 rows × 16 columns running together, the start halves remove most of this loss; with 32 rows × 8 columns they change almost nothing. Rows of another length do not have the problem: at K = 61440 or 69632, or with 128 bytes of padding after each row, the kernel is equally fast with and without the blocks.
- **At small K the blocks help the C stores.** The last bullet of Section 6.4 explains why. At K = 512 they add 5% at M = N = 8192 and 3% at 8192 × 4096.

### 6.3 Why It Helps: Loads and Stores

The rule makes better use of the HBM. The kernel reads and writes the same data as before, but at any one moment the traffic is spread over more of the memory. Both loads and stores can gain from this, in different cases. To tell them apart, we timed two test versions: one uses the rule only for the load addresses, the other only for the store addresses. (Their results are wrong, so they are good for timing only. The stores-only version also compiles to 240 extra register copies, so its gain is slightly understated.) Change in TFLOPS against the kernel without the rule:

| M × N × K | Loads only | Stores only | Both (v9) |
|---|---|---|---|
| 4096 × 4096 × 32768 (fp16) | +20.1% | 0.0% | +20.1% |
| 8192 × 8192 × 512 (bf16) | +2.1% | +20.9% | +23.5% |
| 8192 × 8192 × 65536 (bf16) | +7.9% | +0.2% | +8.2% |

- **Loads gain when K is large.** At K = 32768 in fp16, a row of A is 64 KiB long, and so is a column of B. At K = 65536 it is 128 KiB. In both cases the loop waits for memory. Without the rule, all XCDs that share a tile fetch the same half of it at the same time, so less of the memory works at once. With the rule, different XCDs fetch the two halves at the same time. When an XCD gets to its second half, another XCD has already fetched it, so the memory-side cache can serve it. At K = 32768 the loop's MFMA efficiency goes from 60% to 93%.
- **Stores gain when M is large and K is small.** At K = 512 the epilogue is a large part of the launch, and all workgroups store C at about the same time. At M = N = 8192 without the rule, these stores reach only 64 of the 128 memory channels at a time. With the rule they reach all 128.

At M = N = 4096 the stores reach all 128 channels with or without the rule, so below K = 32768 the gain is small:

| K = 512 (bf16) | 1024 (bf16) | 2048 (bf16) | 8192 (fp16) | 16384 (fp16) | 32768 (fp16) |
|---|---|---|---|---|---|
| +2.8% | +3.7% | +1.2% | −0.2% | +0.8% | +20.0% |

The newest a8w8, a4w4 and 8-wave kernels use the same rule, with the same bits. In a8w8 a row reaches 64 KiB at K = 65536 instead of 32768, and there the rule adds 20% TFLOPS at M = N = 4096. These kernels also use the blocks. In a8w8 a row is 128 KiB long at K = 131072, where the blocks add 8% at M = N = 8192.

### 6.4 Which Bit of the Tile Number

For the loads, any bit of `pid_m` would do: XCDs that share an A tile have the same `pid_m`, so they start on different halves anyway. For the C stores the bit matters. All workgroups store the same quadrant at about the same time, and the bit decides which rows of C are written together. An HBM bank can write quickly only to the row it has open, and opening another row takes time. So two things are good: lines that lie in the same bank row should be stored together, and the lines stored together should cover all banks.

Which bit does that depends on how long a row of C is. We timed v9 with bits 0, 1 and 2 at K = 512 (bf16, median of three runs). Change in TFLOPS against bit 2:

| M × N | One row of C | Bit 0 | Bit 1 |
|---|---|---|---|
| 4096 × 4096 | 8 KiB | −2.7% | +1.2% |
| 4096 × 8192 | 16 KiB | +5.0% | +4.0% |
| 4096 × 16384 | 32 KiB | −14.5% | +2.1% |
| 8192 × 8192 | 16 KiB | −1.6% | −7.2% |
| 12288 × 8192 | 16 KiB | −2.4% | −10.5% |

- **Bit 0 is slow when a row of C is 8 KiB.** There, one bank row holds lines of C from two A tiles that lie on top of each other. With bit 0 these two tiles start on opposite halves, so their lines are stored at different times, and the bank opens the row twice as often.
- **Bit 0 at 32 KiB and bit 1 at 16 KiB use only half of the banks at a time.** Every channel still gets work, but half of its banks get none, and the others have twice as many rows to open.
- **Bit 2 has neither problem.** It is not the fastest at every size: at 4096 × 8192, bits 0 and 1 are 4–5% faster, and we don't know why. But it is never far behind, and one fixed bit keeps the kernel simple.
- **Above M = 4096, bit 2 needs the blocks of Section 6.2.** At M = 4096 the usual mapping already runs 16 rows × 16 columns together. At M = N = 8192 without the blocks, bit 2 of `pid_m` is always equal to bit 0 of the XCD number. The two cancel, and all workgroups start on the top half of A. So the table of Section 6.2 compares with the kernel without blocks and with bit 1. On grids that do not divide into blocks, the better bit depends on the grid: at K = 512, bit 2 is 4% slower than bit 1 at 5120 × 8192.
- **On smaller grids** (Section 6.5) the bit makes little difference in v9: at K = 512, bits 0 and 1 are within 1.3% of bit 2 on the nine grids we timed. In a8w8 and a4w4 it matters more, and no bit is always best: bit 0 is 7% faster than bit 2 at 8192 × 2048, but 3–6% slower at 2048 × 8192.

This matters only at small K. From K = 8192 on we measured no difference between the three bits. For `pid_n` the choice of the bit hardly changes anything.

`pid_n` has to be in the rule, though. When a row of A, and a column of B, is exactly 64 KiB long, it also speeds up the loads. Change in TFLOPS from adding it to the XCD bits at K = 32768 (bf16, four to eight runs):

| 2048 × 2048 | 1024 × 4096 | 2048 × 4096 | 4096 × 2048 | 8192 × 1024 | 1024 × 8192 | 4096 × 4096 |
|---|---|---|---|---|---|---|
| +7.4% | +6.6% | +8.6% | +5.9% | +1.9% | −1.4% | +1.7% |

- **Any bit of `pid_n` works.** Bits 0, 1 and 2 are about equally fast on the first four grids. Adding a bit of `pid_m` instead changes at most 2%.
- **It is an HBM effect.** The L2s fetch the same number of lines with and without it, so the HBM serves the same traffic faster. With 256 more bytes per row, the gain drops to 1% or less. In the 8-wave kernel it also disappears when A or B is already in the memory-side cache.
- **The gain depends on where the buffers lie.** At 2048 × 2048 it was 4% in some processes and 11% in others. We don't know why `pid_n` helps and `pid_m` does not.

### 6.5 Smaller Grids: Which XCDs Share a Tile

At M = N = 4096, bit 0 of the XCD number tells apart the two XCDs that share an A tile, and bit 1 divides the four that share a B tile into two pairs. On a smaller grid other XCDs share a tile, and these bits can be the same for all of them. Then all readers of the tile start on the same half again. At M = 1024, N = 8192 only one XCD reads each B tile:

![The first four XCDs of a grid of 4 by 32 tiles. With the values of a 4096 by 4096 grid all four readers of a B tile load the same half first. With tile_mapping two of them start on the left half and two on the right half.](images/small_grid.svg)

*M = 1024, N = 8192. Each square is one workgroup, drawn at its tile of C.*

`tile_mapping` therefore chooses the split together with GM (§5.6). For A and for B it tries the three bits of the XCD number and takes the one that divides the readers of each tile most evenly between its two halves. With fewer than 256 tiles it also tries each bit combined with bit 1 of the other tile number, as in the lower half of the figure. That divides workgroups of the same XCD too. With 256 tiles it does not try this: at 1024 × 16384, dividing the workgroups of an XCD made v9 up to 3% slower, because the XCD's L2 could not keep the lines until the other workgroups needed them.

Change in TFLOPS against v9 with the values of a 4096 × 4096 grid (GM = 4, bits 0 and 1) on every grid (bf16, median of five runs):

| M × N | K = 512 | K = 8192 | K = 32768 | K = 65536 |
|---|---|---|---|---|
| 2048 × 2048 | −0.9% | +4.2% | +14.5% | +21.1% |
| 1024 × 8192 | +5.5% | +4.5% | +2.8% | +9.6% |
| 8192 × 1024 | +2.9% | +3.5% | +10.8% | +21.1% |
| 2048 × 4096 | +0.1% | +3.7% | +7.9% | +20.5% |
| 8192 × 2048 | −0.6% | +1.6% | +0.4% | +5.5% |

- **Large K gains most**, up to 21%. The loop waits for memory there, as in Section 6.3.
- **At K = 512 the loads matter little.** 1024 × 8192 gains 6% and 8192 × 1024 3%. The other three grids change by less than 1%.

## 7. Performance

![TFLOPS of v8 and v9 against K from 512 to 65536, for M = N = 4096 and M = N = 8192. At 4096 x 4096 v9 is above v8 at every K, by 22% at K = 512, 5% at K = 8192 and 17% at K = 16384. At 8192 x 8192 v9 is 1 to 10% above v8 up to K = 32768, and 9% above it at K = 65536.](images/v8_v9_tflops.svg)

*bf16, both kernels with `llir+amdgcnas`, on one MI355X at its 1400 W power cap with Triton `gfx950-tutorial-v3.1`. Timed by graph replay of back-to-back dispatches over rotating cold input sets, with a 0.25 s warm-up and a 1 s window ([`docs/benchmarking.md`](../../../../../docs/benchmarking.md)). Each point is the median of nine runs. The values are in [`scripts/plot_v8_v9.py`](../../../../../scripts/plot_v8_v9.py).*

**At M = N = 4096, v9 is faster at every K.**

- At small K most of the gain comes from the shorter prologue and epilogue: +22% at K = 512. They save a fixed amount of work, so the lead shrinks as K grows, to 5% at K = 8192.
- From K = 16384 on, v8's loop waits for memory. Its MFMAs fill only 70–73% of the cycles, against 92% in v9, and v9 leads by 15–17%.

**At M = N = 8192, v9 is also faster at every K, but the two kernels are closer.** v9 leads by 1–10% up to K = 32768, and by 9% at K = 65536. There a row of A is exactly 128 KiB long, and v8's loop waits for memory: its MFMAs fill 76% of the cycles, against 92% in v9, which hands out the tiles in blocks (§6.2).

The main difference between the two grids is the L2 locality of v8. 256 workgroups run at a time. At M = N = 4096 they cover the whole grid, and v8 gives each XCD 16 rows × 2 columns of tiles, so f(GM) = 18 in the model of §5.4. At M = N = 8192, v8's 256 workgroups cover only 8 of the 32 rows, and the same round-robin order gives each XCD 8 rows × 4 columns: f(GM) = 12, as good as v9's 4 × 8. The counters agree. At K = 8192, v9 has 34% fewer L2 misses than v8 on the small grid (3.2M against 4.8M per launch), and about the same number on the large one (12.6M against 12.7M).

## 8. Summary

This version optimizes what happens outside the hot loop:

- **A shorter prologue** (§3): a magic number computed on the host replaces the division in the tile mapping.
- **A shorter epilogue** (§4): quadrant-major order, VGPR results for the last K step, B columns permuted so that C is stored straight from the MFMA registers, and write-through C stores. The epilogue has no AGPR copies, no LDS round trip and no end-of-kernel write-back.
- **L2 cache locality** (§5): XCD-aware PID remapping and workgroup swizzling (`GROUP_SIZE_M`) cut the L2 misses by a third at M = N = 4096. The math model in §5.4 makes the choice of GM predictable: minimize GM + ⌈P/GM⌉, where P is the number of workgroups per XCD. On smaller grids `tile_mapping` applies it to the grid at hand (§5.6).
- **HBM efficiency** (§6): XCDs that share an A or B tile load its two halves in opposite order. This adds 20% TFLOPS at K = 32768 in fp16. On grids with more than 16 rows of tiles, blocks of 16 × 16 tiles keep two XCDs on each A tile. They add 8% at M = N = 8192, K = 65536 in bf16. On smaller grids `tile_mapping` chooses which XCDs start on which half, which adds up to 21% (§6.5).

The hot loop is unchanged from v8, which already covers M+N slicing, async-copy pipelining and quadrant-level store interleaving. At M = N = 4096 in bf16, v9 is 22% faster than v8 at K = 512, 5% at K = 8192 and 17% at K = 16384. On an 8192 × 8192 grid, where v8 already has good L2 locality, the gain is 1–10% up to K = 32768 and 9% at K = 65536.

[^magic]: The host side is in [`MagicDivision.hpp`](https://github.com/ROCm/rocm-libraries/blob/9d8df49df1264ae96f750348b8f82fae34b22c11/projects/hipblaslt/tensilelite/include/Tensile/MagicDivision.hpp#L11-L12). hipBLASLt's kernels use it in StreamK, for example, to find the tile that an iteration belongs to ([`StreamK.py`](https://github.com/ROCm/rocm-libraries/blob/9d8df49df1264ae96f750348b8f82fae34b22c11/projects/hipblaslt/tensilelite/tensilelite/Components/StreamK.py#L797-L824)).

[^vectorwidth]: There it is the parameter `VectorWidthA` / `VectorWidthB`, the number of contiguous elements of C that one thread works on; 16 bytes per thread suits the stores ([`ValidParameters.py`](https://github.com/ROCm/rocm-libraries/blob/9d8df49df1264ae96f750348b8f82fae34b22c11/projects/hipblaslt/tensilelite/tensilelite/Common/ValidParameters.py#L1084-L1096)). hipBLASLt picks the rows or columns when it reads the operand from LDS ([`LraTileAssignment.py`](https://github.com/ROCm/rocm-libraries/blob/9d8df49df1264ae96f750348b8f82fae34b22c11/projects/hipblaslt/tensilelite/tensilelite/Components/LraTileAssignment.py#L1190-L1192)), v9 when it loads B from memory.
