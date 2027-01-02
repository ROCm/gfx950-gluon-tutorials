# v9_cache_reuse — More Loads From Cache, Fewer From HBM

<p align="center">
  <img src="../v8_sliceMN/images/maturity_radar.png" alt="v8_sliceMN optimization maturity (previous)" width="300">
  &nbsp;&nbsp;
  <img src="images/maturity_radar.png" alt="v9_cache_reuse optimization maturity (current)" width="300">
</p>

**Optimization maturity (rough).** Left = previous (`v8_sliceMN`), right = this version (`v9_cache_reuse`). Axes — codegen, global prefetch, LDS prefetch, LDS bank conflict, scheduling, cache reuse, outside the loop — are defined in the [`v0_naive` README](../v0_naive/README.md); each version pushes the axes it improves toward the dashed "optimal" envelope.


## 1. Directory Structure

```
v9_cache_reuse/
├── matmul_kernel.py    # The kernel implementation
└── README.md           # This file
```

## 2. Motivation

The previous versions hide the latency of the loads behind MFMAs: v4 issues the loads ahead of time, and v8 spreads them evenly over the loop. At large K that is not enough. From K = 16384 on, v8's MFMAs fill only 69–77% of the loop, because its loads wait to issue ([v8 §5.2](../v8_sliceMN/README.md#52-bottleneck-analysis-at-large-k-the-loads-still-wait)). The L1 of the CU holds so few loads that the loop can hide about 1,400 cycles of latency, and a load takes 2,000 cycles or more. Issuing the loads even earlier would not help, because the L1 is full. The loads themselves have to become shorter.

Hardware counters show why they take so long at large K:

| v8, M = N = 4096, bf16 | K = 8192 | 16384 | 32768 | 65536 |
|---|---|---|---|---|
| Average latency of one request from the L1 to the L2, cycles | 581 | 869 | 975 | 829 |
| Share of these requests that miss the L2 | 28% | 40% | 42% | 31% |

- **More requests miss the L2**, up to 42% instead of 28%.
- **The misses themselves take longer.** At K = 65536 nearly as few requests miss the L2 as at K = 8192, but a request still takes 829 cycles instead of 581.

(Medians of three runs. The first row is `TCP_TCC_READ_REQ_LATENCY_sum` / `TCP_TCC_READ_REQ_sum`, the second `TCC_EA0_RDREQ_sum` / `TCP_TCC_READ_REQ_sum`, collected as in §3.5.)

This version makes the loads shorter: more of them find their data in a cache, and fewer have to go to HBM. It changes only which tile a workgroup computes and which half of that tile comes first. The loop and the epilogue are v8's.

There are two caches to reuse:

- **The L2 of each XCD** (Section 3). Workgroups on the same XCD should share as many tiles of A and B as possible. XCD-aware PID remapping and workgroup swizzling arrange that.
- **The memory-side cache (MALL), which all XCDs share** (Section 4). XCDs that share a tile start on different halves of it. When an XCD gets to its second half, another XCD has already fetched it.

Both are decided by the mapping from workgroup to tile. The host chooses the mapping from the number of tiles in M and N, so that it also fits small and very large grids (Sections 3.6, 4.2 and 4.3).

## 3. Reuse Within an XCD: L2

Throughout this section, we use **GM** as shorthand for **GROUP_SIZE_M**.

### 3.1 The Problem: Poor L2 Reuse Across XCDs

gfx942 and gfx950 have 8 XCDs (Accelerator Compute Dies), each with its own L2 cache. The hardware distributes workgroups across XCDs in round-robin order: workgroup 0 goes to XCD 0, workgroup 1 to XCD 1, and so on.

This creates a problem for cache reuse. Adjacent output tiles often share input tiles from A or B. With naive PID assignment, adjacent tiles map to consecutive workgroup IDs—and thus to different XCDs. Since each XCD has a separate L2 cache, shared input data must be reloaded from HBM on each XCD, wasting memory bandwidth.

Consider v8 with shape 4096×4096 and BLOCK_M=BLOCK_N=256. The output is divided into 16×16 = 256 tiles. With row-major PID assignment and round-robin XCD distribution, workgroups on XCD 0 are spread across all rows:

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

Now each XCD only requires **1/4 of A** (4 row-strips) and **1/2 of B** (8 column-strips). The total data footprint per XCD is a third smaller than with v8's order or with GM=1.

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
| 16 |      2 |    18 | v8 (no XCD remapping) |
|  2 |     16 |    18 | v9 GM=1 (XCD remapping only) |
|  4 |      8 |    12 | v9 GM=4 |
|  6 |      6 |    12 | v9 GM=6 |
|  8 |      4 |    12 | v9 GM=8 |

The optimal values are GM = 4, 6, or 8, all achieving f(GM) = 12. The math model confirms:
- v8 (effectively GM=16) and v9 GM=1 (effectively GM=2) have the same suboptimal data footprint
- GM = 4, 6, or 8 all achieve the minimum data footprint

### 3.5 Validation

The math model predicts that GM = 4, 6, or 8 should reuse more of the L2 than v8 (no XCD remapping) or v9 with GM = 1. Hardware counter measurements on MI355 at M=N=4096, K=8192, fp16, with `llir+amdgcnas` confirm this:

| Configuration                  | TCC_EA0_RDREQ_DRAM_sum | TCP_TCC_READ_REQ_sum |
|--------------------------------|------------------------|----------------------|
| v8 (no XCD remapping)          |              4,820,441 |           16,777,216 |
| v9 GM=1 (XCD remapping only)   |              4,893,891 |           16,777,216 |
| v9 GM=4                        |              3,162,667 |           16,777,216 |
| v9 GM=6                        |              3,171,075 |           16,777,216 |
| v9 GM=8                        |              3,156,725 |           16,777,216 |

**Counter Definitions**:
- **TCP_TCC_READ_REQ_sum**: Requests from L1 to L2. All configurations have identical values since all workgroups perform the same computation.
- **TCC_EA0_RDREQ_DRAM_sum**: Requests from L2 to MALL (memory-side last-level cache), indicating L2 cache misses.

**Observations**:
- v8 (no XCD remapping) and v9 GM=1 (XCD remapping with the suboptimal grouping) have the most L2 misses, 4.8M and 4.9M. Both have f(GM) = 18 in §3.4: v8 needs all of A in each XCD, and v9 GM=1 all of B.
- GM = 4, 6, and 8 all land at 3.2M, as the model predicts for the three values with f(GM) = 12. That is 34% fewer misses than v8, close to the 33% that 12 against 18 gives.
- Fewer L2 misses mean less traffic to HBM and between XCDs, which is what the loop waits for at large K (§2).

Counters are collected using:
```bash
# v8 (no XCD remapping)
python scripts/run_counter_collection.py --kernel a16w16 --versions 8 --configs llir+amdgcnas --K 8192 --dtype fp16 --counters TCC_EA0_RDREQ_DRAM_sum,TCP_TCC_READ_REQ_sum

# v9 with GM=1, 4, 6, 8 — set GROUP_SIZE_M after the tile_mapping() call in v9_cache_reuse/matmul_kernel.py's matmul() launcher
python scripts/run_counter_collection.py --kernel a16w16 --versions 9 --configs llir+amdgcnas --K 8192 --dtype fp16 --counters TCC_EA0_RDREQ_DRAM_sum,TCP_TCC_READ_REQ_sum
```

### 3.6 Smaller Grids

A grid of up to 256 tiles runs all at once, and GM = 4 is not always the best shape for it: each XCD may get fewer than 32 tiles, or the grid may be long and narrow. `tile_mapping` in [`common.py`](../../../utils/common.py) does the calculation of §3.4 for the grid at hand. It runs on the host, tries every GM, counts the tiles of A and B that the eight XCDs fetch in total, and takes the GM with the fewest. All it needs is the number of tiles in M and N.

| M × N | Tiles per XCD | GM | Tiles fetched, all XCDs | With GM = 4 |
|---|---|---|---|---|
| 1024 × 2048 | 4 | 2 | 32 | 40 |
| 3072 × 2048 | 12 | 3 | 56 | 64 |
| 6144 × 1024 | 12 | 1 | 56 | 72 |
| 6144 × 2048 | 24 | 6 | 80 | 96 |
| 4096 × 4096 | 32 | 4 | 96 | 96 |

When several values fetch equally few tiles, `tile_mapping` takes the one that suits §4.1 best. Grids with more than 256 tiles keep GM = 4, because 256 workgroups run at a time there too.

## 4. Reuse Across XCDs: Start on Different Halves

Section 3 lets the workgroups of one XCD reuse each other's tiles. Different XCDs share tiles too. With the mapping of Section 3, at M = N = 4096, two XCDs read each A tile and four read each B tile. Every XCD has its own L2, so each of them has to fetch the tile from the memory side. There, the memory-side cache sits in front of the HBM, and all XCDs use it. What one XCD has just fetched, the next one can get from that cache.

Whether this works depends on the order of the loads. The kernel loads a tile as two halves, and v8 always takes them in the same order: the top half of A before the bottom half, the left half of B before the right half. The workgroups start together, so the XCDs that share a tile ask for the same half at the same time, when none of them has fetched it yet.

### 4.1 The Rule

`get_half_starts` in [`common.py`](../../../utils/common.py) reverses the order of A, of B, or of both for part of the XCDs. At M = N = 4096 it comes down to this:

```python
pid = gl.program_id(axis=0)  # its low 3 bits are the XCD number (8 XCDs)
m_top = ((pid >> SPLIT_A[0]) & 1) * (BM // 2)  # SPLIT_A[0] = 0 at M = N = 4096
n_left = ((pid >> SPLIT_B[0]) & 1) * (BN // 2)  # SPLIT_B[0] = 1 at M = N = 4096
return m_top, BM // 2 - m_top, n_left, BN // 2 - n_left
```

`SPLIT_A` and `SPLIT_B` name the bit of the XCD number that decides. Section 4.3 shows how the host chooses them for smaller grids. (The function has one more part, `SPREAD_STORES`, which is off in this version. [`v10_beyond_hotloop`](../v10_beyond_hotloop/README.md#5-spread-the-c-stores-over-the-memory) uses it for the C stores.)

![A 16 by 16 grid of workgroups with the quadrant each one computes first, and the quadrant order for each of the four starts. All workgroups of an XCD start on the same quadrant.](images/half_starts.svg)

*M = N = 4096. Each square is one workgroup, drawn at its tile of C. The blue corner is the quadrant it computes first.*

- **XCDs that share a tile start on different halves.** In a row of the grid, one XCD starts on the top half of the A tile and the other on the bottom half (bit 0 of the XCD number). In a column, two XCDs start on the left half of the B tile and two on the right half (bit 1).
- **Workgroups of one XCD start on the same half.** They can still reuse each other's lines in that XCD's L2.

In the kernel, only the start offsets change: `a_top`, `b_left` and the names built from them now mean "the half loaded first", and each quadrant of C is stored where its halves belong. Every element of C still sums the same products in the same order, so the output is bit-identical.

### 4.2 Larger Grids: Tiles in Blocks of 16 × 16

The rule works on tiles that several XCDs read, and which tiles those are depends on what is computed at the same time. 256 workgroups run at once, 32 per XCD. `get_pids` gives each XCD `GRID_MN / 8` consecutive tiles. At M = N = 8192 that is 128 tiles, a full 4 rows × 32 columns, and every XCD starts at the left end of its own 4 rows. The workgroups that run together then cover 32 rows × 8 columns (left). Each A tile is read by a single XCD, so no other XCD can start on its other half.

![Two 32 by 32 grids of tiles for M = N = 8192. With get_pids the first 256 workgroups cover 32 rows by 8 columns, and A tile 0 is read by XCD 0 only. With get_pids_blocks they cover one block of 16 by 16 tiles, and A tile 0 is read by XCDs 0 and 1.](images/tile_blocks.svg)

*M = N = 8192, one square per tile of C. Blue: the tiles of the first 256 workgroups.*

For grids with more than 16 rows of tiles (M > 4096), v9 therefore hands out the tiles in blocks of 16 × 16 (`get_pids_blocks` in [`common.py`](../../../utils/common.py)). Workgroups that run together cover one block (right). Inside a block the mapping is the one of Section 3 on a 4096 × 4096 grid, so two XCDs share each A tile, four share each B tile, and each XCD still needs only 4 rows + 8 columns of tiles.

`tile_block` decides on the host whether to use blocks. The grid has to divide into whole blocks; if it does not, the kernel keeps the mapping of Section 3. With 16 rows of tiles (M = 4096) that mapping already runs 16 rows × 16 columns together, for every N that is a multiple of 4096.

Change in TFLOPS against v9 without blocks (bf16, median of five runs):

| M × N | K = 512 | 1024 | 2048 | 8192 | 65536 |
|---|---|---|---|---|---|
| 8192 × 8192 | −1.2% | +1.7% | +0.6% | +0.2% | +8.6% |
| 8192 × 4096 | −1.1% | — | — | — | +8.1% |

- **K = 65536 gains most.** There a row of A, and a column of B, is exactly 128 KiB long. With such a large power of two, the rows that are loaded together fall into few banks of the HBM, and the loop waits for memory. With 16 rows × 16 columns running together, the start halves remove most of this loss; with 32 rows × 8 columns they change almost nothing. Rows of another length do not have the problem: at K = 61440 or 69632, or with 128 bytes of padding after each row, the kernel is equally fast with and without the blocks.
- **At smaller K the blocks change little**, between −2% and +2%.

### 4.3 Smaller Grids: Which XCDs Share a Tile

At M = N = 4096, bit 0 of the XCD number tells apart the two XCDs that share an A tile, and bit 1 divides the four that share a B tile into two pairs. On a smaller grid other XCDs share a tile, and these bits can be the same for all of them. Then all readers of the tile start on the same half again. At M = 1024, N = 8192 only one XCD reads each B tile:

![The first four XCDs of a grid of 4 by 32 tiles. With the values of a 4096 by 4096 grid all four readers of a B tile load the same half first. With tile_mapping two of them start on the left half and two on the right half.](images/small_grid.svg)

*M = 1024, N = 8192. Each square is one workgroup, drawn at its tile of C.*

`tile_mapping` therefore chooses the split together with GM (§3.6). For A and for B it tries the three bits of the XCD number and takes the one that divides the readers of each tile most evenly between its two halves. With fewer than 256 tiles it also tries each bit combined with bit 1 of the other tile number, as in the lower half of the figure. That divides workgroups of the same XCD too. With 256 tiles it does not try this: at 1024 × 16384, dividing the workgroups of an XCD made the kernel up to 3% slower in our tests, because the XCD's L2 could not keep the lines until the other workgroups needed them.

Change in TFLOPS against v9 with the values of a 4096 × 4096 grid (GM = 4, bits 0 and 1) on every grid (bf16, median of five runs):

| M × N | K = 512 | K = 8192 | K = 32768 | K = 65536 |
|---|---|---|---|---|
| 2048 × 2048 | 0.0% | +3.0% | +9.7% | +19.0% |
| 1024 × 8192 | +2.1% | +5.0% | +10.9% | +9.4% |
| 8192 × 1024 | +3.6% | +2.7% | +13.1% | +19.3% |
| 2048 × 4096 | +0.1% | +1.8% | +4.1% | +17.1% |
| 8192 × 2048 | +0.8% | +0.6% | +1.3% | +4.2% |

- **Large K gains most**, up to 19%. The loop waits for memory there.
- **At K = 512 the loads matter little.** 8192 × 1024 gains 4% and 1024 × 8192 2%. The other three grids change by less than 1%.

### 4.4 What the Start Halves Bring

Change in TFLOPS against v9 without the start halves (bf16, median of five runs):

| M × N | K = 512 | 2048 | 8192 | 16384 | 32768 | 65536 |
|---|---|---|---|---|---|---|
| 4096 × 4096 | −3.0% | +0.6% | +1.0% | +4.7% | +21.1% | +8.1% |
| 8192 × 8192 | +5.4% | — | — | — | — | +8.3% |

- **Large K gains most.** At K = 32768 a row of A is 64 KiB long, and so is a column of B. At K = 65536 it is 128 KiB. Without the start halves the loop then waits for memory: at K = 32768 the MFMAs fill 60% of the cycles. With them it is 89%.
- **At K = 512 the C stores decide, not the loads.** The start also decides which quadrant of C a workgroup stores first, and so which part of the memory all workgroups write to at the same time. At M = N = 8192 the start halves help: the stores reach all 128 memory channels at a time instead of 64 (calculated from the address map in the Linux driver). At M = N = 4096 it is the other way around, and v9 loses 3.0%. [`v10_beyond_hotloop`](../v10_beyond_hotloop/README.md#5-spread-the-c-stores-over-the-memory) lets the stores reach all channels on both grids.

## 5. Performance

![TFLOPS of v8 and v9 against K from 512 to 65536, for M = N = 4096 and M = N = 8192. At 4096 x 4096 v9 equals v8 at K = 512, is 2 to 5% above it from K = 1024 to 8192, and about 14% above it from K = 16384. At 8192 x 8192 the two are within about 3% up to K = 32768, and v9 is 6.8% above v8 at K = 65536.](images/v8_v9_tflops.svg)

*bf16, both kernels with `llir+amdgcnas`, on one MI355X at its 1400 W power cap with Triton `gfx950-tutorial-v3.1`. Timed by graph replay of back-to-back dispatches over rotating cold input sets, with a 0.25 s warm-up and a 1 s window ([`docs/benchmarking.md`](../../../../../docs/benchmarking.md)). Each point is the median of nine runs (18 for v8 at M = N = 4096). The values are in [`scripts/plot_tflops_vs_k.py`](../../../../../scripts/plot_tflops_vs_k.py).*

**At M = N = 4096:**

- **From K = 16384 on, v9 leads by about 14%.** v8's loop waits for memory there (§2). In v9 a load at K = 32768 takes 1,241 cycles on average instead of 2,322, which is within the 1,400 cycles or so that the loop can hide. The in-loop MFMA efficiency stays between 90% and 94% (medians of five traces).
- **Between K = 1024 and 8192, v9 leads by 2–5%.** The loop hides most of the latency there, so shorter loads help less.
- **At K = 512 the two are equally fast.** Such a launch spends most of its time outside the loop. The better L2 reuse alone makes v9 3.7% faster, but the start halves lose about as much again through the C stores (§4.4).

**At M = N = 8192 the two are much closer.** From K = 1024 to 8192 they are within about 1%. At K = 65536, where the blocks (§4.2) help, v9 is 6.8% ahead.

- **v8 already reuses the L2 well on this grid.** 256 workgroups run at a time. At M = N = 4096 they cover the whole grid, and v8 gives each XCD 16 rows × 2 columns of tiles, so f(GM) = 18 in the model of §3.4. At M = N = 8192 they cover only 8 of the 32 rows, and the same round-robin order gives each XCD 8 rows × 4 columns: f(GM) = 12, as good as v9's 4 × 8. The counters agree. At K = 8192, v9 has 34% fewer L2 misses than v8 on the small grid, and about the same number on the large one (12.8M against 12.7M).
- **At K = 512 v9 is 3.0% slower than v8.** This comes from the C stores: v9's mapping also decides which parts of C are stored at the same time. We timed a test version of v9 that changes only the addresses of the stores, to the order that v10 uses. (Its results are wrong, so it is good for timing only.) It is 5.0% faster than v8.

## 6. What Comes Next

v9 lets more loads find their data in a cache, and changes nothing else. At large K its loop hardly waits for memory any more.

What is left is outside the loop. At K = 512 the MFMAs fill only 37% of the cycles of a launch. The rest goes to the prologue, to the epilogue and to the C stores. [`v10_beyond_hotloop`](../v10_beyond_hotloop/README.md) works on these three.
