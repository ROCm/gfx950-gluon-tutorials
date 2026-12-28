# inter_wave — 8-wave warp-pipeline GEMM kernels (gfx950)

> See the [GEMM family README](../README.md) for the directory map, the version catalog,
> and the 4-wave-vs-8-wave performance summary.

The repo carries an **8-wave warp-pipeline** version of each GEMM — [`inter_wave/a16w16/`](a16w16/), [`inter_wave/a8w8/`](a8w8/), and [`inter_wave/a4w4/`](a4w4/). These reach high MFMA utilization on the *same* problems by a different route.

Instead of the MFMA scheduler + AGPR-pinned accumulators + amdgcnas, they launch **8 warps/CTA (2 waves/SIMD)** and schedule the hot loop at the **wave level** with `warp_pipeline_stage`: the two resident waves per SIMD are kept out of phase so one issues MFMAs while the other issues loads, then they swap (a "ping-pong"). They run with **no AGPRs** (`amdgpu-agpr-alloc=0,0` via `llvm_fn_attrs`), so the f32 accumulators live in VGPRs and **no environment variables are needed**. The theory is in [`docs/warp_pipelining.md`](../../../docs/warp_pipelining.md).

## 1. The kernels

| | inter_wave/a16w16 | inter_wave/a8w8 | inter_wave/a4w4 |
|---|---|---|---|
| Data type | FP16 / BF16 | BF8 (e5m2) | MXFP4 (e2m1) |
| Versions | *(single kernel)* | *(single kernel)* | `v0_sliceMN`, `v1_combineBsc`, `v2_mfma32x32x64` |
| Tile M×N×K | 256×256×64 | 256×256×128 | 256×256×256 |
| MFMA | `mfma` `[16,16,32]` | `mfma_scaled` e5m2 `[16,16,128]` | `mfma_scaled` e2m1 `[16,16,128]` |
| Scheduling | `warp_pipeline_stage`, no-AGPR | same | same |

## 2. Performance

4096×4096, Triton `gfx950-tutorial-v3.1`: graph replay of back-to-back dispatches over rotating
cold input sets, a 0.25 s warm-up then a 1 s window ([`docs/benchmarking.md`](../../../docs/benchmarking.md)),
the median of three runs on one MI355X at its 1400 W power cap; per-SIMD loop MFMA efficiency from
an ATT trace of the dispatch in the middle of the window (a16w16, a8w8 and a4w4 `v2`: the median of
four traces). One headline shape per data type — FP16
K=8192, BF8 K=16384, MXFP4 K=32768:

| Kernel | K | TFLOPS / MFMA eff | VGPR / spills |
|---|---|---|---|
| inter_wave/a16w16 (fp16) | 8192 | 1485 / 98.74% | 249 / 0 |
| inter_wave/a8w8 (BF8) | 16384 | 3235 / 98.10% | 252 / 0 |
| inter_wave/a4w4 `v0` (MXFP4) | 32768 | 4336 / 55.74% | 256 / 26 |
| inter_wave/a4w4 `v1` (MXFP4) | 32768 | 5036 / 80.66% | 256 / 12 |
| inter_wave/a4w4 `v2` (MXFP4) | 32768 | 5126 / 96.52% | 256 / 0 |

## 3. Running

Run them with the shared `scripts/collect_perf.py` (from the repo root, no env vars). A timing
pass measures TFLOPS with `bench.py`'s timing ([`docs/benchmarking.md`](../../../docs/benchmarking.md);
`--rocprof` adds a kernel-trace cross-check), and an ATT pass measures per-SIMD loop MFMA
efficiency on the dispatch in the middle of that run's window (ATT serializes that dispatch, which
raises its clock but not its cycle counts). `--skip-att` skips the ATT pass.

```bash
python scripts/collect_perf.py --kernel a16w16 --K 8192  --dtype fp16
python scripts/collect_perf.py --kernel a8w8   --K 16384
python scripts/collect_perf.py --kernel a4w4   --version 2 --K 32768
```
