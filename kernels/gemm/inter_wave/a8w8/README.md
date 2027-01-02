# inter_wave/a8w8 — 8-wave warp-pipeline BF8 (a8w8) GEMM (gfx950)

<p align="center">
  <img src="images/maturity_radar.png" alt="8-wave a8w8 optimization maturity" width="300">
</p>

**Optimization maturity (rough).** Axes — codegen, global prefetch, LDS prefetch, LDS bank conflict, scheduling, cache reuse, outside the loop — are defined in the [`v0_naive` README](../../intra_wave/a16w16/v0_naive/README.md); the polygon vs the dashed "optimal" envelope shows how mature this kernel is.


An **8-wave** (8 warps/CTA → **2 waves/SIMD**) BF8/e5m2 GEMM for gfx950 / MI350X /
MI355X. It is the **8-bit sibling** of [`inter_wave/a16w16`](../a16w16/README.md): the same
`sliceMN` warp-pipeline solution with the 16-bit numerics swapped for 8-bit. Read the
[`inter_wave/a16w16` README](../a16w16/README.md) first for the 8-wave design and loop
structure — this document covers the 8-bit deltas and the measured performance.

## 1. What changes from 16-bit to 8-bit

The 8-wave skeleton — 8 warps `[2,4]`, the 2×2 `[128×128]` quadrant slicing with four
separate double-buffered LDS allocations, the `warp_pipeline_stage` ping-pong schedule,
no-AGPR, and the quadrant-major epilogue that stores C straight from the MFMA registers — is
**identical** to
[`inter_wave/a16w16`](../a16w16/README.md). Only the numerics move from 16-bit to 8-bit,
exactly as they do between the 4-wave `a16w16/v8_sliceMN` and `a8w8` kernels:

| | `inter_wave/a16w16` (16-bit) | **`inter_wave/a8w8` (8-bit)** |
|---|---|---|
| Operand dtype | fp16 / bf16 (2 B) | **BF8 / float8_e5m2 (1 B)** |
| `BLOCK_K` | 64 | **128** (same 128 B / row into LDS) |
| MFMA | `mfma` `[16,16,32]` | **`mfma_scaled(…,"e5m2",…,"e5m2")` `[16,16,128]`** |
| dot-operand `k_width` | 8 | **32** |
| Per-block scale | — | none (`scale=None`; plain BF8 GEMM) |
| Output C | fp16 / bf16 | **fp16** |

The MFMA is `mfma_scaled(a, None, "e5m2", b, None, "e5m2", acc)` with
`instr_shape=[16,16,128]` and dot-operand `k_width=32`. Scales are `None` — this is a plain
BF8 GEMM. On gfx950 it lowers to `v_mfma_scale_f32_16x16x128_f8f6f4 … cbsz:1 blgp:1` (the
BF8 format select). Two 8-wave-specific details carry over unchanged from the fp16 kernel:
the global-load layouts are the 4-wave a8w8 layouts with **one register base promoted to a
third warp base** (the extra warp dim, since `warpsPerCTA` goes `[2,2]→[2,4]`), and the
padded shared layouts are warp-independent so they are reused **verbatim** from the 4-wave
a8w8 kernel. B is pre-transposed to `(N, K)` and fed as a logical `(K, N)` operand so K is
contiguous for the async copy (no `permute` on the LDS load — the same as fp16).

The loop is unrolled 2× → **8 mfma regions + 8 mem regions**, each wrapped in
`warp_pipeline_stage` with `cdna4_async.wait_group(5)` placed **before** the mfma region.
Because the four LDS allocations are separate, the membar disambiguates the load-read (LR)
from the async-copy write (AC) by allocation — the loads stay plain (non-relaxed) and carry
no extra `s_barrier`. The hot loop runs at ~97% MFMA efficiency, and the
whole kernel is **spill-free** at 252 VGPRs: the epilogue finishes and stores one `[128×128]`
quadrant at a time, straight from the MFMA registers
([`a16w16/v10` §4](../../intra_wave/a16w16/v10_beyond_hotloop/README.md#4-a-shorter-epilogue)), so the four
accumulators and the store path fit in the 256-VGPR budget.

XCDs that share an A or B tile start on different halves of it
([`a16w16/v9` §4](../../intra_wave/a16w16/v9_cache_reuse/README.md#4-reuse-across-xcds-start-on-different-halves)).
At M = N = 4096 this alone adds 3.6% TFLOPS at K = 512 and 2.0% at K = 32768; at
M = N = 8192, K = 512 it adds 24%. Grids with more than 16 rows of tiles are handed out in blocks of
16 × 16 tiles ([`a16w16/v9` §4.2](../../intra_wave/a16w16/v9_cache_reuse/README.md#42-larger-grids-tiles-in-blocks-of-16--16)),
which adds 6% at M = N = 8192, K = 131072, where a row is exactly 128 KiB long. On smaller grids the host
chooses the mapping from the number of tiles ([`a16w16/v9` §4.3](../../intra_wave/a16w16/v9_cache_reuse/README.md#43-smaller-grids-which-xcds-share-a-tile)),
which adds up to 12% TFLOPS at M = 2048, N = 2048, K = 65536.

## 2. Performance

MI355X, gfx950, 4096×4096, BF8, Triton `gfx950-tutorial-v3.1`: graph replay of back-to-back
dispatches over rotating cold input sets, a 0.25 s warm-up then a 1 s window
([`docs/benchmarking.md`](../../../../docs/benchmarking.md)), the median of three runs at the
1400 W power cap (all 4-wave rows and the 8-wave K=32768 row: 11 runs); MFMA efficiency from an ATT trace of the
dispatch in the middle of the window, the median of four traces.
The 8-wave kernel (`scripts/collect_perf.py`, **no-AGPR**) vs the 4-wave `intra_wave/a8w8`
reference (`scripts/run_perf_table.py --configs llir+amdgcnas`):

| K | 8-wave TFLOPS | 8-wave MFMA eff | 4-wave TFLOPS | 4-wave MFMA eff |
|---|---|---|---|---|
| 8192  | 3105 | 98.22% | 3115 | 97.35% |
| 16384 | 3235 | 98.10% | **3294** | 97.12% |
| 32768 | 3286 | 96.48% | 3342 | 94.80% |

The two kernels are close: the 4-wave one leads by 0.3% at K=8192, 1.8% at 16384 and 1.7% at 32768.

## 3. Running

```bash
# correctness + TFLOPS, docs/benchmarking.md protocol (from this kernel dir)
python bench.py --K 8192

# TFLOPS + MFMA efficiency (ATT, mid-window of the timed run) + VGPR/spill (from the repo root)
python scripts/collect_perf.py --kernel a8w8 --K 8192

# large K needs a bigger rotating buffer to stay cold
python scripts/collect_perf.py --kernel a8w8 --K 32768
```

Inputs are BF8 (`float8_e5m2`); the output is fp16. Drop `--K` to sweep all sizes. Clear
`~/.triton/cache` (or use `TRITON_ALWAYS_COMPILE=1`) after editing the kernel.

## 4. Files

- `matmul_kernel.py` — the kernel; exposes `a8w8_kernel` (the jit kernel),
  `matmul_kernel_only` / `matmul` (launch wrappers), `MIN_K`, `KERNEL_NAME`.
- `get_pids_magic` / `get_pids_blocks` / `get_pids` (XCD-aware PID remap + `GROUP_SIZE_M` swizzle), `tile_mapping` and `get_half_starts`
  (start halves) are imported from the shared [`kernels/gemm/utils/common.py`](../../utils/common.py).
- `bench.py` — correctness (vs dequantized `torch.matmul`) + TFLOPS (graph-replay protocol) + `--rocprof`
  rotating-tensor mode.
- Perf is collected with the shared [`scripts/collect_perf.py`](../../../../scripts/collect_perf.py)
  (`--kernel a8w8`).
