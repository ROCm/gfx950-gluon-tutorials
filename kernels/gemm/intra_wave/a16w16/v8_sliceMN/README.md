# v8_sliceMN — Slicing Both M and N

<p align="center">
  <img src="../v7_sliceN/images/maturity_radar.png" alt="v7_sliceN optimization maturity (previous)" width="300">
  &nbsp;&nbsp;
  <img src="images/maturity_radar.png" alt="v8_sliceMN optimization maturity (current)" width="300">
</p>

**Optimization maturity (rough).** Left = previous (`v7_sliceN`), right = this version (`v8_sliceMN`). Axes — codegen, global prefetch, LDS prefetch, LDS bank conflict, scheduling, cache reuse, outside the loop — are defined in the [`v0_naive` README](../v0_naive/README.md); each version pushes the axes it improves toward the dashed "optimal" envelope.


## 1. Directory Structure

```
v8_sliceMN/
├── matmul_kernel.py      # The kernel implementation
└── README.md             # This file
```

## 2. Motivation

In v7, we sliced the output tile along N to reduce B's register footprint from 128 to 64, bringing the block-level total from 512 to 448 registers. A remained full-sized at 128 registers (with prefetch).

This version applies the same idea to M: slice A into two halves (`a_top`, `a_bot`), reducing A's register footprint from 128 to 64. Combined with v7's N-slicing of B, the block-level total drops further:

| Tile | v7 size | v7 regs (prefetch) | v8 size | v8 regs (prefetch) |
|------|---------|--------------------|---------|--------------------|
| A | 256x64 (full) | 128 | 128x64 (half-M) | **64** |
| B | 64x128 (half-N) | 64 | 64x128 (half-N) | 64 |
| C | 256x256 | 256 | 256x256 | 256 |
| **Total** | - | **448** | - | **384** |

The 64-register headroom improvement (448 → 384) makes room for auxiliary operations (scales, bias, activation) in fused kernels.

But slicing both M and N changes the pipeline structure fundamentally. Instead of two regions per K-step (v7: left half, right half), we now have four regions (tl, bl, tr, br). This restructuring has two important consequences explored in this version:

1. **The copy problem from v5 is eliminated by design** (Section 3)
2. **A buffer load stall in v7 at large K gets shorter** (Section 4)

## 3. Pipeline Design: Four Regions per K-Step

### 3.1. The 2x2 Tiling

The output tile is split into a 2x2 grid of quadrants:

![Slice MN design](../images/v8_sliceMN_design.png)

A is sliced along M into `A_top` (upper 128 rows) and `A_bot` (lower 128 rows). B is sliced along N into `B_left` (left 128 columns) and `B_right` (right 128 columns). Each K-step computes four DOTs:

```
acc_tl += DOT(A_top, B_left)    # Region 0
acc_bl += DOT(A_bot, B_left)    # Region 1
acc_tr += DOT(A_top, B_right)   # Region 2
acc_br += DOT(A_bot, B_right)   # Region 3
```

### 3.2. Load Order: B_left -> A_top -> A_bot -> B_right

The load order within each K-step is carefully chosen. Each region performs three operations:

- **DOT**: matrix multiply-accumulate (expands to multiple MFMA instructions)
- **LR**: local read (`ds_read` from LDS to registers)
- **AC**: async copy (`buffer_load_to_lds` from global memory to LDS)

```
Region 0:  DOT(A_top, B_left)  →  LR A_bot     →  AC B_left
Region 1:  DOT(A_bot, B_left)  →  LR B_right   →  AC A_top
Region 2:  DOT(A_top, B_right) →  LR B_left'   →  AC A_bot
Region 3:  DOT(A_bot, B_right) →  LR A_top'    →  AC B_right
```

Where `B_left'` and `A_top'` denote data for the *next* K-step (loaded from the other LDS buffer).

This ordering ensures that:
- Each operand is loaded just before its first use
- Each operand's last use completes before its register is overwritten by the next load
- The load sequence `B_left -> A_top -> A_bot -> B_right` cycles through all four half-tiles

### 3.3. Why the Copy Problem Disappears

In [v5_local_prefetch](../v5_local_prefetch/README.md#54-bottleneck-analysis), we identified a fundamental problem: when the MFMA scheduler interleaves `ds_read` with MFMA inside a single iteration, the `ds_read` results must remain live across the MFMAs that follow. The register allocator is forced to place `ds_read` results in *different* registers from those expected by the next iteration's MFMA, requiring copy instructions (`v_accvgpr_mov_b32`) at the iteration boundary. This overhead motivated loop unrolling in v6.

With four regions per K-step, this problem disappears — but only because the **load order** is carefully chosen. Consider how the order `B_left -> A_top -> A_bot -> B_right` maps onto the regions:

- Region 0 consumes `A_top` and `B_left`, then loads `A_bot` (for Region 1)
- Region 1 consumes `A_bot` and `B_left`, then loads `B_right` (for Region 2)
- Region 2 consumes `A_top` and `B_right`, then loads `B_left'` (for next iter Region 0)
- Region 3 consumes `A_bot` and `B_right`, then loads `A_top'` (for next iter Regions 0 and 2)

Take `A_top` as an example: it is loaded in Region 3 of iteration k (`LR A_top'` from the next buffer) and first consumed in Region 0 of iteration k+1. Between the load and the first use, only Region 3's DOT (`DOT(A_bot, B_right)`) executes — and that DOT uses `A_bot`, not `A_top`. So `A_top`'s register is free to be written by the `ds_read` without conflicting with any live DOT operand.

The same holds for all four operands: each is loaded in one region and first consumed in the next, with no overlapping live ranges across the boundary. The register allocator can assign the same physical registers to `ds_read` destinations and DOT inputs — no copies needed, no unrolling required for this purpose.

This property depends on the load order. A different order — say, loading `A_top` in Region 0 instead of Region 3 — would force `A_top` to remain live across Regions 1–3 of the next iteration, recreating the overlap problem.

> [!IMPORTANT]
> The four-region structure naturally separates load and use across region boundaries, eliminating the copy overhead that v5 suffered. This is a structural advantage of slicing both M and N — register sets alternate within a single iteration, without explicit loop unrolling.

### 3.4. Loop Unrolling for Address Optimization

Although copies are eliminated, we still unroll the loop by a factor of 2 — but for a different reason: **eliminating per-K-step buffer index computation**.

Without unrolling, each iteration must compute `l_idx = k % 2` and derive the LDS buffer addresses from it. As we observed in the generated assembly, this produces scalar arithmetic (`s_and`, `s_mul`, `s_xor`, `s_lshl`, `s_lshr`, `s_or`) to compute the buffer index and padded LDS addresses at runtime.

With unrolling by 2:
- Sub-iteration 0 hardcodes buffer indices to `0` and `1`
- Sub-iteration 1 hardcodes them to `1` and `0`
- No runtime `k % 2` computation needed

Additionally, we pre-compute two sets of global memory offsets:
- **Base offsets** (`a_top_offsets`, etc.) for even K-steps
- **Next offsets** (`a_top_offsets_next = a_top_offsets + BLOCK_K * stride_ak`, etc.) for odd K-steps

This eliminates the per-K-step `a_base += BLOCK_K * stride_ak` update. Instead, `a_base` and `b_base` advance by `2 * BLOCK_K` once per unrolled iteration — halving the pointer update overhead.

### 3.5. Register Analysis

Using the formula from [v7](../v7_sliceN/README.md#21-register-usage-analysis):

```
registers = (M x N x elemType x sharing_factor) / (num_warps x waveSize)
```

| Tile | Size | elemType | sharing_factor | Base | With prefetch |
|------|------|----------|----------------|------|---------------|
| A (half-M) | 128x64 | 0.5 | 2 | 32 | 64 (x2) |
| B (half-N) | 64x128 | 0.5 | 2 | 32 | 64 (x2) |
| C | 256x256 | 1.0 | 1 | 256 | 256 |

**Total: 64 + 64 + 256 = 384 registers**

Compared to v7's 448, this is 64 fewer registers — headroom that accommodates backend allocation overhead, auxiliary operations (e.g., per-group scales in a4w4), and reduces the likelihood of AGPR↔VGPR copy instructions.

## 4. Buffer Load Throughput and TCP Limitations

This section explains a throughput limitation that affects v7 at large K values and how v8's four-region structure reduces it.

The central concept is the **TCP (Texture Cache Per-CU)** — a 32 KB L1 cache that all memory requests must pass through. The TCP limits how many bytes can be in flight per CU at any given time, and this limit governs whether `buffer_load` instructions stall waiting for earlier requests to complete. For a comprehensive treatment of how TCP capacity interacts with pipeline depth, occupancy, and HBM latency, see the [Memory Bandwidth Model](../../../../../docs/memory_bandwidth_model.md).

### 4.1. Memory Hierarchy

On MI300/MI350, `buffer_load_to_lds` (direct-to-LDS) goes through the same path as regular `buffer_load`:

```
HBM → L2 → TCP (L1) → LDS
                    └→ CU (for regular buffer_load)
```

Both `buffer_load` and `buffer_load_to_lds` share the TCP, which is 32 KB. This means direct-to-LDS has the same throughput constraints as regular buffer loads regarding TCP capacity.

### 4.2. The VMEM Request Queue

When a kernel issues many `buffer_load(_to_lds)` back-to-back, the requests pass through a **per-CU FIFO queue** that holds approximately 12 entries. Since the CU runs 4 waves (one per SIMD), each wave can issue 3–4 `buffer_load` instructions without delay (at 4 cycles each).

Once the queue is full, subsequent `buffer_load` instructions must wait for entries at the head of the queue to be "processed" — meaning the TCP must find cache line(s) for the request and dequeue it.

### 4.3. TCP Processing Time

The TCP processing time depends on the instruction width:

| Instruction | Processing time | Efficiency |
|---|---|---|
| `buffer_load(_to_lds)_dwordx4` | 16 cycles | 16 bytes / 16 cycles |
| `buffer_load(_to_lds)_dword` | 4 cycles | 4 bytes / 4 cycles |
| `buffer_load(_to_lds)_dwordx2` | 16 cycles | 8 bytes / 16 cycles (inefficient) |

These processing times assume coalesced addresses (threads access contiguous memory). Non-coalesced accesses take longer because the TCP must service multiple cache lines per request.

Note that `dwordx4` and `dword` have the same efficiency (1 byte/cycle), while `dwordx2` is half as efficient.

### 4.4. Steady-State Issue Latency

Taking `dwordx4` as an example: when the queue is full, the next `buffer_load_dwordx4` must wait 64 cycles to be issued — 16 cycles per `buffer_load` x 4 waves sharing the TCP. This 64-cycle interval is the expected steady-state issue latency for the 5th through 11th `buffer_load` from each wave.

> [!NOTE]
> This 64-cycle issue latency is what the MFMA scheduler uses as the throughput model: 4 MFMAs (at 16 cycles each) per `buffer_load` in the interleaving schedule.

### 4.5. The v7 Stall Problem at Large K

In v7's loop structure, two consecutive regions issue AC for different tiles: one region issues AC for B_right (4 loads per wave), and the next issues AC for A + B_left (12 loads per wave — 8 for the full A tile and 4 for B_left). That is **16 `buffer_load_to_lds_dwordx4` per wave across consecutive regions**.

Let us trace what happens at large K (e.g., K=16384):

![v7 buffer load stall at large K](../images/v8_buffer_load_stall.png)

In the trace above (yellow rectangles = `buffer_load_to_lds`), the phases unfold as follows:

**Point A — AC B_right**: Each wave issues 4 `buffer_load_to_lds_dwordx4`. Each instruction requests 1 KB of data (64 lanes x 16 bytes). Assuming the TCP starts empty, all 4 waves together fill 4 x 4 x 1 KB = **16 KB**, well within the 32 KB TCP. The loads issue without delay.

**AC A + B_left**: Each wave now issues 12 more `buffer_load_to_lds_dwordx4`. After the first 4 of these (combined with the 4 from point A, that is 8 per wave), all 4 waves have issued 8 x 1 KB x 4 waves = **32 KB total in-flight** — the TCP is full.

**Point B — TCP full**: The next 3 `buffer_load_to_lds_dwordx4` per wave can still be absorbed by the FIFO queue (~12 entries). Each issues at the 64-cycle steady-state interval as the TCP processes requests. No stall yet.

**Point C — FIFO full**: Each wave has now issued 11 `buffer_load_to_lds_dwordx4` (4 from B_right + 7 from A+B_left). The TCP (32 KB) is full and the FIFO queue (~12 entries) is full. The situation is:
- 32 KB of in-flight data in the TCP
- 12 pending requests in the FIFO
- ~1000 cycles have elapsed since point A

**Stall?** — When each wave tries to issue the 12th `buffer_load_to_lds_dwordx4`, it must wait for the TCP to have space. This requires the very first `buffer_load` (issued at point A) to finish its HBM round-trip and retire from the TCP. Whether this stalls depends on HBM latency:
- If the HBM round-trip completes in less than ~1000 cycles → no stall, the retired entry frees TCP space in time
- If the HBM round-trip takes longer than ~1000 cycles → **stall**, as visible in the trace

> [!NOTE]
> **Why does HBM latency increase at large K?** The `buffer_load` round-trip time is not a fixed constant. It depends on how many requests find their data in the L2, and on how long HBM (or MALL) takes to serve the rest. Counters show that both get worse at large K: more requests miss the L2, and the misses take longer ([v9 §2](../v9_cache_reuse/README.md#2-motivation)). This pushes the effective round-trip time beyond the ~1000-cycle budget, triggering the stall.

> [!IMPORTANT]
> The `s_waitcnt vmcnt(N)` instruction waits for HBM responses, which is a *different* latency from the TCP issue latency. A `buffer_load` can be "issued" (accepted by the TCP) long before the data arrives from HBM. The vmcnt tracks HBM completions; the TCP queue capacity governs issue rate.

### 4.6. How v8 Shortens the Stall

In v8, each region issues only **4 `buffer_load_to_lds_dwordx4` per wave** (one half-tile), and there are 4 regions per K-step. The MFMA scheduler interleaves these 4 buffer loads with 32 MFMAs within each region — so buffer loads are evenly distributed rather than clustered.

![v8 buffer load distribution](../images/v8_sliceMN_buffer_load_distribution.png)

Tracing through the phases for v8:

**Point A — AC B_left**: Each wave issues 4 `buffer_load_to_lds_dwordx4`, interleaved with MFMAs. All 4 waves fill 4 x 4 x 1 KB = 16 KB. No TCP pressure yet.

**AC A_top**: 4 more per wave. After this region, all 4 waves have issued 8 x 1 KB x 4 waves = **32 KB**. **Point B: TCP full.**

**AC A_bot**: 4 more per wave. These go into the FIFO queue (~12 entries, 3 per wave). **Point C: FIFO full.**

**AC B_right**: Each wave tries to issue 4 more `buffer_load_to_lds_dwordx4`. But now ~1500 cycles have elapsed since point A — three full regions of MFMA computation (32 MFMAs x 16 cycles = 512 cycles per region x 3 regions ≈ 1500 cycles). That gives HBM about 500 cycles more than in v7. Once the buffer loads issued at point A have finished, they retire from the TCP and free space for the new requests.

> [!IMPORTANT]
> The key insight: both v7 and v8 interleave buffer loads with MFMAs within each region. The difference is the tiling structure. In v7, the AC for B_right and the AC for A + B_left land in consecutive regions, so 16 buffer loads per wave are issued within ~1000 cycles — not enough for HBM to respond at large K. In v8, the four half-tiles (B_left, A_top, A_bot, B_right) are each loaded in a separate region, spreading the 16 buffer loads across ~1500 cycles of MFMA computation. This gives HBM more time to answer earlier requests and free TCP space before new ones arrive. At K = 8192 that is nearly always enough. At larger K the stall gets shorter, but it does not go away (§5.2).

The total number of buffer loads per K-step is the same (16 per wave in both v7 and v8). The difference is purely in how the tiling structure distributes them over time.

### 4.7. Future hardware: relaxing TCP and buffer_load limits

The TCP-capacity bottleneck analyzed above is specific to current hardware. Several directions would relax it, and they split the same way as the LDS future-designs discussion in [lds_throughput §6](../../../../../docs/lds_throughput.md#6-a-note-on-future-lds-designs): parametric changes that scale existing knobs, and architectural changes that shift what the kernel author has to reason about.

**Parametric: larger TCP, deeper VMEM FIFO, faster processing.** A larger TCP would directly remove the v7 stall at large K. With 64 KB instead of 32 KB, v7's 16 consecutive `buffer_load`s per wave would fit entirely in the TCP, and M-slicing would no longer be needed to spread loads over time — it would be a pure register-pressure optimization, matching its role in v7. Similarly, deeper VMEM FIFOs (today ~12 entries per CU) would absorb larger bursts before back-pressure, and faster TCP processing rates would raise the issue-rate ceiling in §4.3. Under all three, the mental model in §§4.1–4.4 applies unchanged; only the specific capacities shift.

**Architectural: a tensor-granularity load engine.** NVIDIA's Hopper GPUs introduced **TMA (Tensor Memory Accelerator)** as an example of what a different load design could look like. TMA has a dedicated HBM → shared-memory path that bypasses L1, and it loads an entire tensor tile with a single instruction. Both properties matter here. With a separate path, shared-memory-targeted transfers no longer compete with register-side loads for TCP capacity — the §4.5 stall analysis collapses for them. With one instruction per tile instead of 16 per wave, there are no throughput-distribution or FIFO-depth issues to schedule around; the kernel author stops reasoning about "how do I spread `buffer_load`s across enough MFMAs to stay in the 64-cycle issue budget?" and starts reasoning only about "how early do I issue the tile load so its HBM round-trip finishes before MFMA needs the data?"

The whole concern that drives v8's four-region structure disappears under this model. v7's concentrated-load structure would just work, and M-slicing would return to being a pure register-pressure optimization.

Unlike the parametric improvements, a tensor-granularity load engine *does* change the mental model — the pipeline-design problem reduces to pure HBM latency hiding, the one concern that remains after TCP pressure and instruction-interleaving are taken off the table.

## 5. Performance Analysis

### 5.1. v7 and v8

![TFLOPS and in-loop MFMA efficiency of v7 and v8 against K from 512 to 65536, for M = N = 4096. Up to K = 8192 the TFLOPS of both rise, to 1,515 for v7 and 1,530 for v8, and the efficiency is between 80 and 95%. From K = 16384 on both fall. At K = 32768 v7 has 1,284 TFLOPS and 58.5% efficiency, v8 has 1,395 TFLOPS and 68.8%.](images/v7_v8_tflops.svg)

*bf16, both kernels with `llir+amdgcnas`, on one MI355X at its 1400 W power cap with Triton `gfx950-tutorial-v3.1`. TFLOPS: graph replay of back-to-back dispatches over rotating cold input sets, with a 0.25 s warm-up and a 1 s window ([`docs/benchmarking.md`](../../../../../docs/benchmarking.md)), median of nine runs for v7 and 18 for v8. In-loop MFMA efficiency: thread trace of one dispatch, median of 15 traces; single traces scatter by several points, most at small K, where the loop has few iterations. The values are in [`scripts/plot_tflops_vs_k.py`](../../../../../scripts/plot_tflops_vs_k.py).*

- **From K = 1024 to 8192, v8's loop is 1 to 7 points more efficient, but v8 is only 1–2% faster** (K = 2560 is an exception, see below). Both kernels run at the power cap. The one that waits less draws more power per cycle, so the GPU clocks it lower: 1,941 MHz for v7 and 1,835 MHz for v8 at K = 1536. That takes back most of the gain.
- **From K = 16384 on, both loops lose efficiency, and v8 loses less.** v8 spends 27–41% fewer cycles per iteration waiting to issue a `buffer_load`, and its efficiency is 4 to 10 points higher. At K = 32768 that makes it 8.6% faster, at K = 65536 4.1%. The clock takes back part of the gain here too (2,064 MHz for v7 and 1,871 MHz for v8 at K = 32768).
- **At K = 16384 v8's speed changes from run to run**, between 1,362 and 1,469 TFLOPS, because it depends on where A and B lie in memory. Rows are 32 KiB long there, and the 16 tiles of A that load at the same time use only two DRAM banks per memory channel. At some distances between A and B, B's tiles use the same two banks, and the loads queue there. When we changed nothing but this distance, v8 went from 1,331 to 1,473 TFLOPS. Placing B right after A is one of the slow cases: moving B by another 16 KiB makes v8 9% faster and v7 2%.
- **At K = 512 v8 is 5% faster, mostly because of its epilogue**, which is about 9% shorter. The loop has only 3 iterations there.
- **At K = 2560 both kernels are slow because of the row length, and v8 gains nothing.** The TCP (Section 4) has 256 lines of 128 bytes in four sets of 64 ([CDNA 4 white paper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf), p. 9), and the address decides the set. With rows of 5 KiB, too many lines fall into the same set: on average 49 of the 128 lines of a half tile, where 32 would be even. A full set takes no new line until an old one is done, so fewer loads are in flight, and both loops wait about 900 cycles per iteration to issue the next one. Rows that are 128 bytes longer spread better (39 of 128) and make v8 about 5% faster. So does loading the same rows in a different order, by 3–5%. The reverse works too: an order that puts each half tile into only two of the four sets makes K = 2048 43% slower.

So spreading the loads makes the loop wait less, but at large K it does not remove the wait: from K = 16384 on, even v8 is slower than at K = 8192. §5.2 shows why.

This command runs both measurements once, here for K = 32768. (K = 1536, 2560 and 3584 are not in the list of sizes in `bench.py`; add them to `get_x_vals()` first.)

```bash
python scripts/run_perf_table.py --kernel a16w16 --versions 7 8 --configs llir+amdgcnas --K 32768 --dtype bf16
```

### 5.2. Bottleneck Analysis: At Large K the Loads Still Wait

From K = 16384 on, v8's MFMAs fill only 69–77% of the loop (§5.1). A thread trace shows what they wait for. In one loop iteration a wave issues 256 MFMAs, which take 4,096 cycles, and 32 `buffer_load`s. It also passes 8 `s_waitcnt vmcnt`, each of which waits until the data of earlier loads has arrived. Cycles per iteration:

| | K = 8192 | K = 32768 |
|---|---|---|
| Whole iteration | 4,401 | 5,957 |
| Stall at the 8 `s_waitcnt vmcnt` | 32 | 32 |
| Stall at the 32 `buffer_load`s | 365 | 1,648 |
| Stall at `s_barrier`, waiting for another wave | 117 | 361 |

![Two loop iterations of one wave at K = 8192 and at K = 32768. At K = 8192 the MFMAs run almost without a gap. At K = 32768 there are long gaps, and in most of them a buffer_load waits to issue. The vmcnt waits are thin ticks at both K.](images/loop_wait.svg)

*Two iterations of about median length, from the traces. A `vmcnt` wait takes 4 cycles and is drawn wider than it is.*

**The loop does not wait at `vmcnt`.** 4 cycles are what the instruction itself takes, so the data has always arrived by then. The loop waits earlier, when it issues the next load. This is the limit of Section 4: the TCP has room for 8 loads per wave, and about 3 more fit in the queue in front of it. The next `buffer_load` cannot issue until the oldest one is done, and the MFMAs behind it wait too. The loop's `vmcnt(20)` waits only for a load that has 20 newer ones behind it, and with about 11 in flight that load finished long ago.

It is the same wait for memory, only at another instruction. With `vmcnt(8)` in place of `vmcnt(20)`, most of it moves to `vmcnt` at K = 32768: 888 cycles there and 435 at `buffer_load`, where the unchanged kernel has 32 and 1,888 in the same three pairs of runs. The iteration does not get longer.

**So the TCP sets how much latency the loop can hide.** At full speed a wave issues a load every 128 cycles (4,096 / 32). With about 11 loads in flight, a load can take about 11 × 128 ≈ 1,400 cycles before the MFMAs have to wait for it. The hardware counter `VmemLatency` shows how long it takes:

| v8, M = N = 4096, bf16 | K = 8192 | 16384 | 32768 | 65536 |
|---|---|---|---|---|
| Average latency of a load (`VmemLatency`), cycles | 1,162 | 2,086 | 2,322 | 2,003 |

At K = 8192 a load fits into the 1,400 cycles. From K = 16384 on it takes 2,000 cycles or more, and the loop has no MFMAs to hide the rest. (`VmemLatency` includes the time a load spends in the queue, so it grows further once the TCP is full.)

The stalls are medians of 15 traces, the latency is the median of three runs. They are collected with:

```bash
# In-loop MFMA efficiency, from a thread trace of one dispatch
python scripts/run_perf_table.py --kernel a16w16 --versions 8 --configs llir+amdgcnas --K 32768 --dtype bf16
# Stall cycles per iteration, from the trace that the first command leaves behind
python scripts/process_json.py kernels/gemm/intra_wave/a16w16/tmp/ui_output_agent_*
# Latency of the loads
python scripts/run_counter_collection.py --kernel a16w16 --versions 8 --configs llir+amdgcnas --K 32768 --dtype bf16 --counters VmemLatency
```

The counter runs launch one dispatch at a time, so the clock is higher than in the timed window and a load takes somewhat more cycles. Compare the columns with each other.

## 6. What Comes Next

Every version so far hides the latency of the loads, and v8 reaches the end of that road: the TCP is full, so issuing the loads even earlier would not help. What is left is to make the loads themselves shorter. In [`v9_cache_reuse`](../v9_cache_reuse/README.md), XCD-aware PID remapping and `GROUP_SIZE_M` workgroup swizzling let more of them find their data in a cache.
