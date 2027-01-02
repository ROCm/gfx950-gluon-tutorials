# BF8 GEMM Kernel (a8w8)

<p align="center">
  <img src="images/maturity_radar.png" alt="a8w8 (4-wave) optimization maturity" width="300">
</p>

**Optimization maturity (rough).** Axes — codegen, global prefetch, LDS prefetch, LDS bank conflict, scheduling, cache reuse, outside the loop — are defined in the [`v0_naive` README](../a16w16/v0_naive/README.md); the polygon vs the dashed "optimal" envelope shows how mature this kernel is.


This kernel applies the design principles developed in the [a16w16/](../a16w16/) tutorial, adapted for BF8 (e5m2) compute. **We deliberately do not rebuild the full v0 → v10 journey for BF8** — the story is the same, only the parameters change. What you will find here is the final kernel, with the parameter deltas (tile size, MFMA instruction, `BLOCK_K`, LDS padding) explained in terms of the techniques you already know from a16w16. Think of this as the *checklist proof* that the design transfers cleanly: same speedup pattern, different data type.

If you haven't completed the a16w16 journey (v0–v10), start there first — this kernel assumes familiarity with all techniques introduced in that series.

After understanding this kernel, proceed to [a4w4/](../a4w4/) for the MXFP4 kernel. Unlike a8w8, a4w4 *does* add a genuinely new element (a per-group scale pipeline) on top of the inherited tile pipeline, so it reads as a continuation rather than another checklist proof.

This kernel requires the MFMA scheduler and amdgcnas for peak performance. See [`/docs/performance_philosophy.md`](../../../../docs/performance_philosophy.md) for the design rationale behind these tools.

## 1. Directory Structure

```
a8w8/
├── matmul_kernel.py      # The kernel implementation
├── bench.py              # Benchmark and correctness test
└── README.md             # This file
```

## 2. Key Differences from FP16

The BF8 kernel uses the same optimization techniques as the final a16w16 design — `a16w16/v8_sliceMN`'s M+N slicing, plus `a16w16/v9_cache_reuse`'s XCD-aware PID remapping and start halves and `a16w16/v10_beyond_hotloop`'s division-free tile mapping and epilogue — with parameters adjusted to match BF8 MFMA instruction characteristics.

| Aspect | FP16 (a16w16) | BF8 (a8w8) |
|--------|---------------|------------|
| Tile size | 256×256×64 | 256×256×128 |
| MFMA instruction | `mfma_f16_16x16x32` | `mfma_f8_16x16x128` |
| MFMA shape | [16, 16, 32] | [16, 16, 128] |
| k_width | 8 | 32 |
| Elements per thread | 8 (16-bit × 8 = 128 bits) | 32 (8-bit × 32 = 256 bits) |
| LDS padding | [[512, 16]] | [[1024, 16], [2048, 32]] |

### 2.1 Why Larger BLOCK_K?

BF8 MFMA processes 128 elements along the K dimension per instruction (vs. 32 for FP16). To maintain the same total MFMA compute time per iteration, BLOCK_K doubles from 64 to 128.

Each BF8 MFMA also takes 32 cycles to execute (vs. 16 for FP16), so pipelining works on a coarser grain: the MFMA scheduler interleaves half as many MFMAs between each memory operation (2 MFMAs per `buffer_load` instead of 4, 2 per `ds_read` instead of 4). `BLOCK_K=128` ensures each iteration still has enough MFMA work to fully hide memory latency behind compute.

### 2.2 Scaled MFMA

BF8 uses `mfma_scaled`, which supports per-tensor scaling factors:

```python
acc0 = gl.amd.cdna4.mfma_scaled(a, None, "e5m2", b0, None, "e5m2", acc0)
```

The `None` arguments are placeholders for optional scale tensors. `"e5m2"` specifies the BF8 format (5-bit exponent, 2-bit mantissa).

### 2.3 LDS Layout and kWidth

The LDS padding depends on the `kWidth` parameter of the dot operand layout. Without scales, `kWidth` can be either 16 or 32 as long as both A and B operands use the same value. However, **with scales** (as in the MXFP4 kernel), `kWidth` must be 16 to match the scale layout required by hardware.

**kWidth=32 (no scales)**: Requires dual padding `[[1024, 16], [2048, 32]]` to avoid bank conflicts:

```python
sharedLayoutA: gl.constexpr = gl.PaddedSharedLayout(
    [[1024, 16], [2048, 32]],  # Two padding rules
    ...
)
```

![LDS Layout with Double Padding (kWidth=32)](images/lds_padding_1024-16_2048-32.png)

<details>
<summary>Command to generate this layout</summary>

```bash
python3 layout_plot/plot_layout.py --output lds_padding_1024-16_2048-32 --force lds \
  --gfx 950 \
  --tensorShape 256 128 \
  --kWidth 32 \
  --nonKDim 16 \
  --layout padding \
  --access read \
  --swizzleVec 16 \
  --sharedLayout "[[1024, 16], [2048, 32]], [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 0],[32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [128, 0]]" \
  --dtype fp8
```

</details>

**kWidth=16 (required for scales)**: Only needs single padding `[[1024, 32]]`:

```python
sharedLayoutA: gl.constexpr = gl.PaddedSharedLayout(
    [[1024, 32]],  # Single padding rule
    ...
)
```

![LDS Layout with Single Padding (kWidth=16)](images/lds_padding_1024-32_kWidth16.png)

<details>
<summary>Command to generate this layout</summary>

```bash
python3 layout_plot/plot_layout.py --output lds_padding_1024-32_kWidth16 --force lds \
  --gfx 950 \
  --tensorShape 256 128 \
  --kWidth 16 \
  --nonKDim 16 \
  --layout padding \
  --access read \
  --dtype fp8 \
  --sharedLayout "[[1024, 32]], [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 0],[32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [128, 0]]"
```

</details>

## 3. Optimization Techniques

This kernel incorporates all optimizations from the a16w16 tutorial series:

- **XCD-aware PID remapping** — Groups adjacent tiles on the same XCD for L2 cache reuse
- **Workgroup swizzling** — Uses `GROUP_SIZE_M` to improve L2 cache hit rate: 4 at M = N = 4096, chosen by the host on smaller grids ([v9 §3.6](../a16w16/v9_cache_reuse/README.md#36-smaller-grids))
- **M+N slicing** — Separate `smemA_top` / `smemA_bot` / `smemB_left` / `smemB_right` buffers split A along M and B along N, reducing peak register pressure to ~384 registers and giving four 128×128 accumulator quadrants
- **Loop unrolling by 2** — Eliminates per-iteration buffer index computation; uses pre-computed `_next` offsets so `a_base`/`b_base` advance by 2×BLOCK_K once per unrolled iteration
- **3-stage pipeline** — Overlaps global loads (`buffer_load_to_lds`), LDS loads (`ds_read`), and MFMA compute
- **Division-free tile mapping** — A magic number computed on the host replaces the runtime division in the PID mapping
- **Start halves** — XCDs that share an A or B tile load its two halves in opposite order ([v9 §4](../a16w16/v9_cache_reuse/README.md#4-reuse-across-xcds-start-on-different-halves)). At M = N = 4096 this alone adds 3.0% TFLOPS at K = 512 and 4.4% at K = 32768; at M = N = 8192, K = 512 it adds 28%
- **Tiles in blocks of 16 × 16** — Grids with more than 16 rows of tiles are handed out block by block, so that two XCDs share each A tile there too ([v9 §4.2](../a16w16/v9_cache_reuse/README.md#42-larger-grids-tiles-in-blocks-of-16--16)). This matters when a row is exactly 128 KiB long: at M = N = 8192, K = 131072 it adds 8%
- **Split chosen from the grid** — On grids of up to 256 tiles the host chooses which XCDs start on which half ([v9 §4.3](../a16w16/v9_cache_reuse/README.md#43-smaller-grids-which-xcds-share-a-tile)). Against the values of a 4096 × 4096 grid, this adds up to 15% TFLOPS at M = 2048, N = 2048, K = 65536. The worst case we measured is M = 8192, N = 2048, K = 512, which loses 3.6%
- **Quadrant-major epilogue** — Each quadrant runs its last two K steps and is stored before the next one starts, so the stores overlap the remaining MFMAs. The last MFMAs write VGPRs, and permuted B columns let each lane store C straight from the MFMA registers, write-through

For detailed explanations of these techniques, refer to the corresponding versions in `a16w16/`:
- Division-free tile mapping, epilogue and C stores: [v10_beyond_hotloop](../a16w16/v10_beyond_hotloop/README.md)
- XCD remapping, workgroup swizzling and start halves: [v9_cache_reuse](../a16w16/v9_cache_reuse/README.md)
- M+N slicing: [v8_sliceMN](../a16w16/v8_sliceMN/README.md)
- Loop unrolling: [v6_loop_unroll](../a16w16/v6_loop_unroll/README.md)
- Local prefetch: [v5_local_prefetch](../a16w16/v5_local_prefetch/README.md)
- Global prefetch: [v4_global_prefetch](../a16w16/v4_global_prefetch/README.md)

## 4. Performance

Shape 4096×4096×16384, BF8 (e5m2), Triton `gfx950-tutorial-v3.1`: graph replay of back-to-back
dispatches over rotating cold input sets, a 0.25 s warm-up then a 1 s window
([`docs/benchmarking.md`](../../../../docs/benchmarking.md)), the median of three runs on one
MI355X at its 1400 W power cap; MFMA efficiency from an ATT trace of the dispatch in the middle of
the window (`llir+amdgcnas`: the median of four traces).

| Configuration  | TFLOPS | VGPRs | Spills | MFMA Eff. |
|----------------|--------|-------|--------|-----------|
| base           |   2880 |   496 |      0 |    71.18% |
| llir           |   3196 |   496 |      0 |    93.35% |
| llir+amdgcnas  |   3294 |   496 |      0 |    97.12% |

**M+N slicing keeps the kernel spill-free.** Splitting A across two `smemA_top` / `smemA_bot` allocations gives four 128×128 accumulator quadrants, keeping peak register pressure in budget.

**The accumulators are pinned to AGPRs in the kernel.** Every `mfma_scaled` call passes `cd_regclass="a"` (see [a16w16 v7 §4.3](../a16w16/v7_sliceN/README.md)), so all three configurations run with the accumulators in AGPRs, 496 arch VGPRs and no in-loop `v_accvgpr_*` copies. `llir` then interleaves the loop to **3196 TFLOPS / 93.35%**, and `amdgcnas` packs the remaining SALU gaps to reach **3294 TFLOPS / 97.12% MFMA efficiency**.

**`K` is a runtime argument.** With `K` as a `gl.constexpr`, the main loop runs once at the shortest K (512), LLVM straight-lines the kernel, and the epilogue then spills 16 VGPRs. With a runtime `K` it does not spill at any K. The changes outside the loop matter most there: together they add 36% TFLOPS at K = 512 and 1.7% at K = 16384.

The MFMA scheduler is part of the pinned Triton (the kernel passes `schedule_hint="mfma-schedule"` itself; `--schedule-hint ""` turns it off) and [amdgcnas](../../../../plugins/amdgcnas/README.md) is an out-of-tree plugin in this repo; see [gemm/README §2.1](../README.md#21-triton-build-the-mfma-scheduler-and-the-amdgcnas-plugin) for how to build Triton and enable them.

## 5. How to Run

From the `a8w8` directory:

```bash
python bench.py --K 16384
```

This runs correctness checks against `torch.matmul` and reports TFLOPS measured with the
tutorial's timing protocol ([`docs/benchmarking.md`](../../../../docs/benchmarking.md)): graph
replay of back-to-back dispatches over rotating inputs (cold caches), a 0.25 s warm-up, then a
1 s measurement window.
