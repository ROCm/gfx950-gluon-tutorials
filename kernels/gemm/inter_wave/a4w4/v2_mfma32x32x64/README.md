# v2_mfma32x32x64 — 8-wave MXFP4, 32×32×64 MFMA + conflict-free layout

<p align="center">
  <img src="../v1_combineBsc/images/maturity_radar.png" alt="previous (v1_combineBsc) optimization maturity" width="300">
  &nbsp;&nbsp;
  <img src="images/maturity_radar.png" alt="this version (v2_mfma32x32x64) optimization maturity" width="300">
</p>

**Optimization maturity (rough).** Left = previous (v1_combineBsc), right = this version (v2_mfma32x32x64). Axes — codegen, global prefetch, LDS prefetch, LDS bank conflict, scheduling, cache reuse, outside the loop — are defined in the [`v0_naive` README](../../../intra_wave/a16w16/v0_naive/README.md).


## 1. What changed from v1

The [`v1_combineBsc`](../v1_combineBsc/README.md) kernel with the MFMA shape changed from
**16×16×128 → 32×32×64**, plus a **new LDS + global-load layout tuned to keep the wider read
bank-conflict-free**. The 2×2 `[128×128]` sliceMN quadrants, combined B-scale transpose read,
no-AGPR, and warp-pipeline are all unchanged. The changes:

```python
mfma_layout  = gl.amd.AMDMFMALayout(version=4, instr_shape=[32, 32, 64], ...)  # was [16, 16, 128]
dot_a_layout = gl.DotOperandLayout(..., k_width=16)                            # unchanged
# + gLoadLayout with reordered M bases, and
# PaddedSharedLayout([[1024, 16]], <M-reordered offset bases>)                 # was [[1024, 32]]
```

`mfma_scaled` is a **block op**, so the K-loop body is untouched — the compiler re-tiles the
`[128, 256 fp4]` operand into 32×32×64 MFMAs (128 → **64** MFMAs in the loop). Two subtleties:

- **k_width stays 16** — the tiles are uint8-packed (2 fp4/byte), so 16 uint8 = 32 fp4. (k_width=32,
  the logical-fp4 value, compiles but is wrong.)
- **The combine trick still holds:** `get_mfma_scale_layout([256,8]) == get_mfma_scale_layout([128,8])
  + register base [128,0]` for mdim=32 too, so the B-scale still reads with one `ds_read_b64_tr_b8`
  and a zero-cost register split — **0 `v_perm`, 0 `ds_read_u8`, 0 spills** (v1 has 12 spills).

**The epilogue and the tile mapping are new too.** v2 uses the start halves of
[`a16w16/v9`](../../../intra_wave/a16w16/v9_cache_reuse/README.md) (§4 there) and the division-free tile mapping
and quadrant-major epilogue of [`a16w16/v10`](../../../intra_wave/a16w16/v10_beyond_hotloop/README.md) (§3 and §4
there), which v0 and v1 do not have. On grids of up to 256 tiles the host chooses the mapping from the
number of tiles (v9 §3.6 and §4.3). Three things are specific to this kernel:

- The accumulator holds other column bits in registers, so the B columns (and the B scale rows) are
  permuted by swapping bits n4 and n8.
- The accumulator spans 32 rows per store, so a direct store would write only 32 B per row. A
  `convert_layout` that compiles to 8 `v_permlane16_swap` per quadrant turns that into 64 B per row.
  This matters with write-through stores: 32 B pieces cost 25% of the TFLOPS at K=8192.
- The scales of both B halves are loaded in one copy, so a workgroup that starts on the right half
  swaps the two 128-row halves in the row offsets. The start halves add two scalar instructions to the
  hot loop. At M = N = 8192, K = 1024 they add 19% TFLOPS.

## 2. Why 32×32×64 — the ds co-issue window

See v1 [§3 "scaled MFMA vs the SP bus"](../v1_combineBsc/README.md#3-the-remaining-ds_read-stall--scaled-mfma-vs-the-sp-bus).
A `mfma_scale_16x16x128` has only an **8-cyc compute window** and the next MFMA's `ld_scale` eats half
→ 1 free ds slot/MFMA → the SP bus serializes the reads. A `mfma_scale_32x32x64` is **36 cyc**: 4-cyc
`ld_scale` + 8-cyc read + a **24-cyc compute window** = **5 free ds slots** — enough room to hide the
tile reads and keep the MFMA fed.

<p align="center"><img src="images/fig_ds_fifo_throttle.png" alt="32x32x64 co-issue window + SP FIFO" width="100%"></p>

(The 8-slot SP FIFO caps *peak* ds throughput, but the conflict-free, width-matched LDS layout — the
`[[1024, 16]]` padding co-designed with the 16-byte read — keeps the reads in pace with the MFMAs.)

## 3. Performance

| kernel | TFLOPS | MFMA eff |
|---|---|---|
| v1 | 5036 | 80.7% |
| v2 | **5126** | **96.5%** |

MI355X, gfx950, MXFP4, K=32768, Triton `gfx950-tutorial-v3.1`: graph replay of
back-to-back dispatches over rotating cold input sets (`randn` quantized to MXFP4), a 0.25 s
warm-up then a 1 s window
([`docs/benchmarking.md`](../../../../../docs/benchmarking.md)), the median of three runs at the
1400 W power cap; per-SIMD loop MFMA efficiency from an ATT trace of the dispatch in the middle of
the window (v2: the median of four traces).

The conflict-free layout removes the ds stall → **~97% MFMA efficiency** (the matrix core is nearly
saturated *in cycles*), and v2 runs the loop in far fewer cycles than v1. On wall-clock v2 leads v1
by **11%** at K=8192 (4676 vs 4217), 4% at K=16384 (4936 vs 4728) and 2% at K=32768. Most of that
lead comes from the epilogue, the tile mapping and the start halves: without them, v2 is within 3%
of v1 at all three. The loop's own lead is much smaller than the cycle win, because the bigger
32×32×64 MFMAs are power-hungrier and at the 1400 W cap the GPU **frequency-throttles** harder: v2
runs at 1474 MHz in the window against v1's 1846 MHz at K=8192, and at 1392 against 1704 MHz at
K=32768. v2 is the only spill-free version of the three.

This is
the [MFMA-efficiency caveat](../../../../../docs/mfma_efficiency.md) in the extreme: MFMA efficiency is
clock-independent, TFLOPS is not.

The single-dispatch ATT trace (K=16384) shows the near-solid MFMA the wider co-issue window buys —
`ds` keeps pace with compute, so the green MFMA runs with far fewer of the periodic idle gaps v1 has:

<p align="center"><img src="images/att_v2_K16384.png" alt="ATT: v2 32×32×64, near-solid MFMA at ~98% efficiency" width="100%"></p>

## Conclusion

32×32×64 + a conflict-free, width-matched layout is a genuine **cycle-efficiency** result — ~97% MFMA
efficiency, and the only spill-free version of the three. On wall-clock the clock throttling takes back
most of it: v2 leads v1 by 4% at K=16384 and 2% at K=32768, rather than the ~20% that the efficiency gain
would suggest. The 11% lead at K=8192 is mostly the shorter epilogue.

```bash
# correctness + TFLOPS, docs/benchmarking.md protocol (from this v2_mfma32x32x64 dir)
python ../bench.py --version 2 --K 8192

# TFLOPS + MFMA efficiency (ATT, mid-window of the timed run) + VGPR/spill (from the repo root)
python scripts/collect_perf.py --kernel a4w4 --version 2 --K 8192
```
