# MXFP4 GEMM Kernel — v1_sliceMN

<p align="center">
  <img src="../v0_sliceN/images/maturity_radar.png" alt="v0_sliceN optimization maturity (previous)" width="300">
  &nbsp;&nbsp;
  <img src="images/maturity_radar.png" alt="v1_sliceMN optimization maturity (current)" width="300">
</p>

**Optimization maturity (rough).** Left = previous (`v0_sliceN`), right = this version (`v1_sliceMN`). Axes — codegen, global prefetch, LDS prefetch, LDS bank conflict, scheduling, cache reuse, outside the loop — are defined in the [`v0_naive` README](../../a16w16/v0_naive/README.md).


`v1_sliceMN` is a refined MXFP4 kernel that makes **two independent changes on
top of [v0_sliceN](../v0_sliceN/README.md)**. Read v0's README first — it
introduces all the MXFP4 fundamentals (e8m0 scales, `mfma_scaled`, the scale
layout, `ds_read_tr`) that carry over unchanged here. This document only
covers the two deltas and the final performance.

## 1. Two changes over v0

### 1.1 Simpler scale pipeline: drop the LDS round-trip

v0 moves each scale tile through **three** steps:

```
buffer_load (global → registers) → local_store (ds_write) → local_load (ds_read)
```

The register-staged `buffer_load` lands the scales in VGPRs, then `local_store`
writes them to LDS, then `local_load` reads them back in the layout the MFMA
wants. This costs a register round-trip, a `ds_write` per scale tile, and the
four-deep register double-buffering needed to keep the scales alive across the
pipeline (v0 README §3.4–3.6, including the surprise that `ds_write` can take
~400 cycles).

v1 collapses this to **two** steps:

```
buffer_load_to_lds (global → LDS directly) → local_load (ds_read)
```

`gl.amd.cdna4.async_copy.buffer_load_to_shared` streams each scale tile
straight into LDS with no VGPR staging and **no `ds_write`**. Each half-tile
scale is 128×8 uint8 = 1024 bytes = 4 bytes/thread, so it lowers to a single
`buffer_load_dword ... lds` that rides right behind its input tile's
`buffer_load_dwordx4` in the same commit group. The scale then waits in LDS
until the `smem.load(scale_layout)` (`ds_read_tr`) just before its DOT.

Beyond being simpler, removing `ds_write` matters for scheduling: the **LLIR
scheduler no longer has to reason about `ds_write` in the hot loop**, and tiles
and scales share commit groups so the waitcnt schedule needs only one count.

### 1.2 Symmetric tiling: slice both M and N

v0 slices the output tile along **N only** (`B` split into `B_left` / `B_right`,
`A` kept whole). v1 slices along **both M and N** — `A` into `A_t` / `A_b`,
`B` into `B_l` / `B_r` — producing a 2×2 grid of 128×128 accumulator quadrants
(`C_tl`, `C_tr`, `C_bl`, `C_br`).

This is the M+N slicing pattern from
[a16w16/v8_sliceMN](../../a16w16/v8_sliceMN/README.md). It gives a more
symmetric kernel with a more balanced `buffer_load` distribution across the
four quadrants, which — as the a16w16 series shows — is more effective at large
K (less per-quadrant register pressure).

### 1.3 The tile mapping and epilogue of a16w16 v9 and v10

From [a16w16/v9_cache_reuse](../../a16w16/v9_cache_reuse/README.md) the kernel takes the start halves
(§4 there: XCDs that share a tile load its two halves in opposite order). From
[a16w16/v10_beyond_hotloop](../../a16w16/v10_beyond_hotloop/README.md) it takes the division-free
tile mapping (§3 there) and the quadrant-major epilogue that stores C write-through, straight from
the MFMA registers (§4 there). Three things differ from FP16:

- **The B scale rows are permuted like the B columns.** The scales are contiguous along N and load
  straight into LDS, 4 bytes per lane, so the permutation has to keep runs of 4 rows. It is written
  with `//` and `%` on `n // 4`; with bit operations Triton's axis analysis loses the runs and the
  load does not lower.
- **The scales follow their tile.** A workgroup that starts on the second half of an A or B tile also
  loads that half's scales first.
- **`K` is a runtime argument.** With `K` as a `gl.constexpr`, the main loop runs once at the
  shortest K (1024), LLVM straight-lines the kernel, and the epilogue then spills 24 VGPRs.

At M = N = 4096 these changes add 33% TFLOPS at K = 1024 and 5% at K = 8192. At
K = 32768 they make no measurable difference (+0.3%). The start halves matter on larger grids: at M = N = 8192, K = 1024 they alone add 31%.
The kernel also hands out grids with more than 16 rows of tiles in blocks of 16 × 16 tiles (§6.2 there).
On smaller grids the host chooses the tile mapping from the number of tiles (§5.6 and §6.5 there), which adds up to
11% TFLOPS at M = 2048, N = 2048, K = 131072.

## 2. Pipeline

![v1 pipeline design](../images/mxfp4_v1_pipeline_design.png)

Each K-step runs four regions (one DOT + one LR + one AC each), and the loop is
unrolled by 2 so LDS buffer indices alternate without runtime computation. With
the §1.1 change, every `AC X` issues `AC X` and `AC X_sc` in one commit
group, and every `LR X` issues `LR X` and `LR X_sc` — so the scale for each
quadrant is always in registers right before its DOT.

## 3. Performance

Triton `gfx950-tutorial-v3.1`, 4096×4096×K: graph replay of back-to-back dispatches over
rotating cold input sets (`randn` quantized to MXFP4), a 0.25 s warm-up then a 1 s window
([`docs/benchmarking.md`](../../../../../docs/benchmarking.md)), the median of three runs on one
MI355X at its 1400 W power cap; MFMA efficiency from an ATT trace of the dispatch in the middle of
the window (`llir+amdgcnas`: the median of four traces):

| Config (K=32768) | v0_sliceN | v1_sliceMN | v1 MFMA Eff. |
|------------------|-----------|------------|--------------|
| base | 4482 (16 spills) | 4707 | 64.9% |
| llir | 4885 (28 spills) | 5442 | 83.0% |
| llir+amdgcnas | 4988 (28 spills) | 5618 | 91.3% |

Both versions pin their accumulators to AGPRs (`cd_regclass="a"` on every `mfma_scaled`), so
every row runs with no `v_accvgpr_*` copies in the loop. `llir` is worth +15.6% on v1_sliceMN and
`amdgcnas` another +3.2% and 8.3 points of MFMA efficiency, the largest amdgcnas gain in
the tutorial. With the accumulators pinned, v0_sliceN spills (outside the loop); v1_sliceMN's
balanced M+N tiling does not.

## 4. How to Run

From the `a4w4` directory:

```bash
# the MFMA scheduler is on by default; --schedule-hint "" turns it off
TRITON_AMDGCNAS_PLUGIN=1 python bench.py --version 1

# Full table (v0 vs v1, all configs):
python ../../../scripts/run_perf_table.py --kernel a4w4 --versions 0 1 \
  --configs base llir llir+amdgcnas --K 32768 --rocprof
```
