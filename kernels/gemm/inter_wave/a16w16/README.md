# inter_wave/a16w16 — 8-wave warp-pipeline FP16/BF16 GEMM (gfx950)

<p align="center">
  <img src="images/maturity_radar.png" alt="8-wave a16w16 optimization maturity" width="300">
</p>

**Optimization maturity (rough).** Axes — codegen, global prefetch, LDS prefetch, LDS bank conflict, scheduling, cache reuse, outside the loop — are defined in the [`v0_naive` README](../../intra_wave/a16w16/v0_naive/README.md); the polygon vs the dashed "optimal" envelope shows how mature this kernel is.


An **8-wave** (8 warps/CTA → **2 waves/SIMD**) FP16/BF16 GEMM for gfx950 / MI350X.
It schedules the hot loop at the **wave level** with `warp_pipeline_stage`, slices the
256×256 output tile into a **2×2 grid of [128×128] quadrants**, and runs with **no
AGPRs**.

## 1. Design

The kernel borrows the hot-loop
structure from the 4-wave [`a16w16/v10`](../../intra_wave/a16w16/v10_beyond_hotloop/README.md)
and runs it with 8-wave `warp_pipeline_stage` wave-level scheduling. The
256×256 tile is split into a **2×2 grid of [128×128] quadrants**, each operand half-tile
in its **own** double-buffered LDS allocation (`smemA_top/bot`, `smemB_left/right`).

| | **this kernel** (8-wave) | `a16w16/v10` (4-wave ref) |
|---|---|---|
| Warps / CTA | 8 (`[2,4]`) | 4 (`[2,2]`) |
| Waves / SIMD | 2 | 1 |
| Tile M×N×K | 256×256×64 | 256×256×64 |
| M/N slicing | 2×2 quadrants | 2×2 quadrants |
| LDS buffers | 2 (double) | 2 (double) |
| LDS allocation | 4 separate per-quadrant | 4 separate per-quadrant |
| K-unroll | 2× | 2× |
| `local_load` | non-relaxed (separate allocs) | non-relaxed (separate allocs) |
| Hot-loop scheduling | `warp_pipeline_stage` | MFMA scheduler + amdgcnas |
| XCD PID remap | yes (v9-style) | yes |
| XCDs that share a tile start on different halves | yes ([v9 §4](../../intra_wave/a16w16/v9_cache_reuse/README.md#4-reuse-across-xcds-start-on-different-halves)) | yes |
| Blocks of 16 × 16 tiles on grids with more than 16 rows of tiles | yes ([v9 §4.2](../../intra_wave/a16w16/v9_cache_reuse/README.md#42-larger-grids-tiles-in-blocks-of-16--16)) | yes |
| Mapping chosen from the number of tiles on grids of up to 256 tiles | yes ([v9 §4.3](../../intra_wave/a16w16/v9_cache_reuse/README.md#43-smaller-grids-which-xcds-share-a-tile)) | yes |

## 2. What changes from the 4-wave kernel

The 8-wave kernel is the 4-wave `a16w16/v10` with **three deltas**. Everything else — the
2×2 `[128×128]` quadrant slicing, the four separate double-buffered LDS allocations, the
`mfma` / `local_load` / `buffer_load_to_shared` operations, the XCD PID remap and the start
halves — carries over unchanged.

### 2.1 Loop structure — the same region, restaged

The output is four quadrants, each its own f32 accumulator, and the loop is unrolled 2×
into **8 regions** (one per quadrant × buffer):

```
acc_tl += DOT(A_top, B_left)     acc_tr += DOT(A_top, B_right)
acc_bl += DOT(A_bot, B_left)     acc_br += DOT(A_bot, B_right)
```

In the 4-wave `v10`, a region is a single block — one `mfma` immediately followed by the
`local_load` + async refill for the next region — and the MFMA scheduler interleaves the
two. The 8-wave kernel takes that **same region** and only splits its `mfma` and its memory
ops into two `warp_pipeline_stage` clusters; the wave-level pipeliner then stripes one wave
group's mfma cluster over the other group's mem cluster:

| 4-wave `v10` region (compiler-interleaved) | 8-wave region (wave-pipelined) |
|---|---|
| <pre>acc_tl = mfma(a_top, b_left, acc_tl)<br>wait_group(5)<br>a_bot  = smemA_bot.load(dotA)<br>buffer_load_to_shared(smemB_left, …)<br>commit_group()</pre> | <pre>wait_group(5)<br>with warp_pipeline_stage("mfma", priority=0):<br>    acc_tl = mfma(a_top, b_left, acc_tl)<br>with warp_pipeline_stage("mem", priority=1):<br>    a_bot = smemA_bot.load(dotA)<br>    buffer_load_to_shared(smemB_left, …)<br>    commit_group()</pre> |

Same instructions, near-identical order — the only edits are the two `with warp_pipeline_stage(...)`
wrappers and **hoisting the `wait_group`** from just before the load (4-wave) up to *before* the
mfma cluster (8-wave). The **memory** cluster carries the **higher** priority (1 vs 0) so it can
still issue its address-update VALU while the other group hammers the matrix unit (see
[`docs/warp_pipelining.md §5`](../../../../docs/warp_pipelining.md)).

> [!NOTE]
> Why is `wait_group(5)` hoisted **above the mfma stage** rather than left just before the
> **mem stage** that actually issues the `local_load` whose data it drains? That placement looks
> wrong at first glance — draining right before the consuming load would seem natural — and it is
> the crux of the 8-wave design. [§2.3](#23-where-async_wait-goes--the-counter-intuitive-part)
> explains it: the two wave groups run a stage apart, so the LDS hazard must be closed a full
> stage early.

### 2.2 Layout changes — one warp-grid edit, `[2,2] → [2,4]`

Doubling the waves changes exactly one thing in the layouts: `warpsPerCTA` goes from
**`[2,2]` (4 warps) to `[2,4]` (8 warps)**. Every layout delta follows mechanically from
that — the global-load layouts gain one extra warp dimension (tiling M for A, N for B) so
8 warps split the same tile, while the shared / dot-operand / MFMA layouts are
warp-count-independent and reused **verbatim**. Because all of them are constructed
**parametrically** from the `[WARPS_M, WARPS_N]` constants (`= [2, 4]`) by the layout
builders, the change is a one-line edit rather than a hand-rewrite of every layout — a small,
regular change for a16w16. B is still pre-transposed to `(N, K)` and fed as a logical
`(K, N)` operand via strides so K stays contiguous for the async copy, exactly as in `v10`.

### 2.3 Where `async_wait` goes — the counter-intuitive part

The tiling and ping-pong schedule are essentially identical to `intra_wave/a16w16/v10`, so
the figure below is **not** about the tile decomposition. It highlights the one thing the
8-wave kernel must get right that the 4-wave kernel does not: **where the `async_wait`
(`wait_group`) lands**.

<p align="center">
  <img src="images/new_8wave_pingpong_design.png" alt="8-wave warp ping-pong schedule highlighting async_wait placement" width="680">
</p>

Read the two columns as the two co-resident wave groups (`wave0-3`, `wave4-7`), running a
full stage apart. Follow the red `A_t[2]`: `wave0-3` issues the async copy `AC A_t[2]` near
the top, but the `local_read` `LR A_t[2]` that consumes it does not happen until many stages
later — by which point `wave4-7` is the group *ahead*. The `async_wait(5)` guarding that read
(also red) therefore has to guarantee that **both** wave groups have committed their
outstanding async copies into LDS before the ahead group reads — not just the reader's own
group. Because the two groups run a stage apart, the LDS producer→consumer window spans
**`S-1 → S+1`** (two stages, across groups), which is exactly why every `wait_group(...)` is
placed *before* its mfma cluster rather than at the immediately following boundary. The full
derivation is in [`docs/warp_pipelining.md §7`](../../../../docs/warp_pipelining.md).

## 3. Performance

MI355X, gfx950, 4096×4096, fp16, **no-AGPR** (`amdgpu-agpr-alloc=0,0` via `llvm_fn_attrs`),
Triton `gfx950-tutorial-v3.1`: graph replay of back-to-back dispatches over rotating cold input
sets, a 0.25 s warm-up then a 1 s window ([`docs/benchmarking.md`](../../../../docs/benchmarking.md)),
the median of three runs at the 1400 W power cap; MFMA efficiency from an ATT trace of the dispatch
in the middle of the window, the median of three to six
traces. TFLOPS are medians of five runs, or of 11 for the 4-wave kernel at K=16384 and 32768. This kernel (`scripts/collect_perf.py`) vs the 4-wave
[`intra_wave/v10`](../../intra_wave/a16w16/v10_beyond_hotloop/README.md) reference
(`scripts/run_perf_table.py --configs llir+amdgcnas`):

| K | this kernel TFLOPS | this kernel MFMA eff | `intra_wave/v10` TFLOPS | `intra_wave/v10` MFMA eff |
|---|---|---|---|---|
| 8192  | 1485 | 98.74% | **1528** | 96.44% |
| 16384 | 1513 | 96.90% | **1547** | 94.16% |
| 32768 | 1528 | 95.80% | **1561** | 93.27% |

VGPRs / spills: this kernel **249 / 0**, `intra_wave/v10` **500 / 0**.

**The 4-wave route leads at all three**, by **~3.0%** at K=8192 (1528 vs 1485), **~2.2%** at 16384
(1547 vs 1513) and **~2.1%** at 32768 (1561 vs 1528). At K=8192 this kernel has the higher loop
MFMA efficiency (98.7% vs 96.4%), but at the 1400 W cap the GPU runs it at a lower clock (1564 vs
1628 MHz). Both loops stay above 93% up to K=32768. (A single trace scatters by a few points, so
treat the last digits as noise.)

The start halves matter most at K=32768, where they add 18% TFLOPS to this kernel.

### Trace (MI355X, K=8192)

Two single-dispatch ATT timelines at 4096²×8192 on MI355X, drawn at the same width — this
8-wave `inter_wave` kernel on top, the 4-wave `intra_wave/v10` below. Green = MFMA, orange =
memory:

<p align="center">
  <img src="images/att_inter_8wave_K8192.png" alt="inter_wave 8-wave a16w16 ATT trace: 2 waves/SIMD ping-pong" width="820"><br>
  <em><b>this kernel (8-wave)</b>: two rows per SIMD (e.g. SM0-00 / SM0-01) ping-pong — while one wave group runs green MFMA, the other runs orange memory, then they swap.</em>
</p>

<p align="center">
  <img src="images/att_v10_intra_K8192.png" alt="intra_wave a16w16 v10 ATT trace: 1 wave/SIMD, compiler-interleaved" width="820"><br>
  <em><b>4-wave <code>intra_wave/v10</code></b>: one row per SIMD (e.g. SM0-00), near-solid green with the memory ops interleaved inline by the compiler.</em>
</p>

Both reach **near-solid MFMA issue** with the loads hidden behind compute — the same result
via the two different scheduling models (wave-level ping-pong vs compiler interleave).

## 4. Running

```bash
# correctness + TFLOPS, docs/benchmarking.md protocol (from this kernel dir)
python bench.py --K 8192 --dtype fp16

# TFLOPS + MFMA efficiency (ATT, mid-window of the timed run) + VGPR/spill (from the repo root)
python scripts/collect_perf.py --kernel a16w16 --K 8192 --dtype fp16

# large K needs a bigger rotating buffer to stay cold (≥3 copies)
python scripts/collect_perf.py --kernel a16w16 --K 32768 --dtype fp16
```

Drop `--K` to sweep all sizes, `--dtype` to run fp16 + bf16. Clear `~/.triton/cache` after
editing the kernel.

The **no-AGPR** setting is baked into the kernel's launch via Triton's built-in
`llvm_fn_attrs=(("amdgpu-agpr-alloc","0,0"),)` compile option — no env var or compiler
patch needed, and it survives a Triton rebuild.

## 5. Files

- `matmul_kernel.py` — the kernel; exposes `a16w16_kernel` (the jit kernel),
  `matmul_kernel_only` / `matmul` (launch wrappers), `MIN_K`, `KERNEL_NAME`.
- `get_pids_magic` / `get_pids_blocks` / `get_pids` (XCD-aware PID remap + `GROUP_SIZE_M` swizzle), `tile_mapping` and `get_half_starts`
  (start halves) are imported from the shared [`kernels/gemm/utils/common.py`](../../utils/common.py)
  (`bench.py` puts it on the path).
- `bench.py` — correctness + TFLOPS (graph-replay protocol, `scripts/graph_timer.py`) + `--rocprof` profiler mode.
- Perf is collected with the shared [`scripts/collect_perf.py`](../../../../scripts/collect_perf.py)
  (`--kernel a16w16`); VMEM-latency counters with
  [`scripts/collect_counters.py`](../../../../scripts/collect_counters.py).
