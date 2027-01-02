# intra_wave — 4-wave GEMM kernels (MFMA scheduler + amdgcnas)

The **4-wave** route: one wave per SIMD, where Triton's MFMA scheduler and the
amdgcnas post-assembly peephole interleave MFMA instructions with memory operations, and the
kernels pin their MFMA accumulators to AGPRs. This is the tutorial's main teaching arc — the FP16 `a16w16`
optimization journey (v0 → v10) and its BF8 (`a8w8`) and MXFP4 (`a4w4`) applications.

> See the [GEMM family README](../README.md) for the directory map, the full version
> catalog, the 4-wave-vs-8-wave performance summary, and the ROCm requirement.

## 1. Overview

The 4-wave kernels run **1 wave/SIMD** and rely on the compiler to interleave the MFMA and
memory streams. The two components that make that work — the MFMA scheduler and `amdgcnas` — and the
accumulator pinning the kernels do themselves are described in [§2.1](#21-triton-build-the-mfma-scheduler-and-the-amdgcnas-plugin); §2.2–§2.3
show how to run the benchmarks, and §3–§4 walk through the FP16 journey and its BF8 / MXFP4
applications.

## 2. Prerequisites

### 2.1 Triton Build, the MFMA Scheduler and the amdgcnas Plugin

The MFMA scheduler is part of the pinned Triton since `gfx950-tutorial-v3.0` ([triton-lang/triton#12209](https://github.com/triton-lang/triton/pull/12209), `third_party/amd/lib/Target/MFMASchedule/MFMASchedule.cpp`): a kernel opts in by passing `schedule_hint="mfma-schedule"` to its launch, which a16w16 v5–v10, a8w8 and a4w4 do themselves (`matmul()` in each `matmul_kernel.py`). Until `v2.3` the same pass was the `llirSched` plugin in this repo, which is where the `llir` config name comes from. amdgcnas still ships as an **out-of-tree plugin** — [`plugins/amdgcnas/`](../../../plugins/amdgcnas/README.md), a pure-Python post-assembly hook. The kernels themselves keep their MFMA accumulators in AGPRs from a16w16 v7 on (and in a8w8 and a4w4), through Gluon's per-call `cd_regclass="a"` option — not a plugin, see [a16w16 v7 §4.3](a16w16/v7_sliceN/README.md#43-pinning-the-accumulators-cd_regclass). The scheduler, amdgcnas and the pins are all essential for the kernels' performance; see the component table below.

**Build.** Build Triton from the [`gfx950-tutorial-v3.1`](https://github.com/triton-lang/triton/releases/tag/gfx950-tutorial-v3.1) annotated tag on `triton-lang/triton`. The GEMM kernels need nothing beyond a plain build; `TRITON_EXT_ENABLED=1` (default symbol visibility) is for the attention kernels, whose llirSched plugin resolves LLVM symbols from `libtriton` at load time, so one build serves both:

```bash
git clone https://github.com/triton-lang/triton -b gfx950-tutorial-v3.1 /tmp/triton
cd /tmp/triton && TRITON_EXT_ENABLED=1 pip install -e .
```

The tag is plain upstream `main` at `b575c0c38`: nothing is carried on top of it. What the tutorial relies on is all upstream at that commit — `cd_regclass` ([#11792](https://github.com/triton-lang/triton/pull/11792)); [#10849](https://github.com/triton-lang/triton/pull/10849), which keeps the target machine for LLVM pass plugins; [#11763](https://github.com/triton-lang/triton/pull/11763), which stops passing `amdgpu-use-amdgpu-trackers` for gfx950; and the MFMA scheduler itself ([#12209](https://github.com/triton-lang/triton/pull/12209)). Upstream Triton builds AMDGCN with a separately pinned LLVM: the core LLVM is `b010a18d` and the AMD codegen LLVM is `6bc4aaf6`. Triton requires Python ≥ 3.11 at this commit.

Without `TRITON_EXT_ENABLED=1` the default `-fvisibility=hidden` build exports no LLVM symbols and the attention plugin's `PassPlugin::Load` fails with `undefined symbol`; the GEMM kernels do not care. The prebuilt `plugins/llir_scheduler/libLlirSched.so` is ABI-locked to the core LLVM (`b010a18d`); if that pin moves, rebuild it from `plugins/llir_scheduler/LlirSchedPlugin.cpp` (see that plugin's README). The TFLOPS numbers quoted in this tutorial are measured on `gfx950-tutorial-v3.1` by graph replay of back-to-back dispatches over rotating cold input sets, a 0.25 s warm-up then a 1 s window ([`docs/benchmarking.md`](../../../docs/benchmarking.md)), the median of three runs on one MI355X at its 1400 W power cap; the relative structure (`base` vs. `llir` vs. `llir+amdgcnas`) is expected to remain stable across later pins.

**Upstream trajectory.** The scheduler has made the first step: since `v3.0` it is an opt-in pass in upstream Triton rather than a plugin here; folding it further down, into the LLVM backend's own scheduling, is open. The AGPR placement is already a per-MFMA Gluon option (`cd_regclass`), and the LLVM backend's AMDGPU register allocator is gaining the same choice (the `RewriteMFMAFormStage` pass); the post-assembly peephole is a longer-term target for an LLVM MachineInstr-level pass. See [`/docs/performance_philosophy.md §4–§5`](../../../docs/performance_philosophy.md#4-the-mfma-scheduler-cd_regclass-pins-and-amdgcnas-scaffolding-for-the-new-model) for the full reasoning.

**Why these tools exist.** Upstream LLVM's scheduling and register-allocation passes were designed for the discovery model: they receive thread-level IR, recover dependencies by analysis, and solve the resulting NP-hard problems with heuristics. Gluon's block-level programming model makes those problems smaller — dependencies are *engineered* at the block level (e.g., `DOT`, `local_load`, and `buffer_load` are designed to be independent within a 3-stage pipeline), so at the instruction level, MFMAs, `ds_read`s, and `buffer_load`s can be interleaved by a simple throughput-model pass. Likewise, register budgets have a closed-form expression at block level, so allocation becomes a matter of honoring that budget rather than solving graph coloring.

The MFMA scheduler, the `cd_regclass` pins, and `amdgcnas` are the minimum tools that honor this block-level contract today. The scheduler and the pins (register allocation) are not general-purpose replacements for LLVM's `misched` and register allocator — on arbitrary C-like code they would not make sense; on Gluon-shaped kernels they just honor the schedule and register budget the kernel already engineered. `amdgcnas` does neither scheduling nor allocation: it is a post-assembly LICM + MFMA/scalar-interleave peephole that closes the residual gaps left after codegen, which the earlier passes structurally cannot reach. Together they recover the MFMA efficiency the upstream LLVM flow loses, and their underlying ideas are being integrated into LLVM itself in collaboration with LLVM engineers, so that upstream LLVM will eventually produce the same output. See [`docs/performance_philosophy.md`](../../../docs/performance_philosophy.md) for the full argument.

**The two components.** The speedups come from two independently-toggleable components. Each has its own enable mechanism and its own `run_perf_table.py` config; the configs are **cumulative**, so each perf-table row's number reflects the whole stack up to that point.

| Component | What it does | Enable for a manual (dry) run | `run_perf_table.py` config |
|-----------|--------------|-------------------------------|----------------------------|
| **MFMA scheduler** | interleave MFMA with memory ops (throughput-model instruction scheduler) | on by default in the kernels that use it (`schedule_hint="mfma-schedule"` in `matmul()`); `bench.py --schedule-hint ""` turns it off | `llir` (`base` passes `--schedule-hint ""`) |
| **amdgcnas** | post-assembly peephole (LICM + MFMA/scalar interleave) | `TRITON_AMDGCNAS_PLUGIN=1` | `llir+amdgcnas` |

**Accumulator pinning is part of the kernels, not a config.** From a16w16 v7 on, and in a8w8 and a4w4, every MFMA call passes `cd_regclass="a"` (Gluon's `gl.amd.cdna3.mfma` / `gl.amd.cdna4.mfma_scaled` option, upstream since [#11792](https://github.com/triton-lang/triton/pull/11792)). Triton pins each accumulator's C and D operands in AGPRs with an empty tied inline asm (`"=a,0"`), so the register allocator never gets the choice of the VGPR form and never shuffles accumulators between register files inside the loop. The ladder introduces this in [v7](a16w16/v7_sliceN/README.md#43-pinning-the-accumulators-cd_regclass), where the copy problem that starts in v5 is fixed; v0–v6 are unpinned. The MFMA scheduler keeps each pin next to its MFMA when it moves the MFMA and fences the pinned MFMAs, otherwise the pins turn into `v_accvgpr` copies (see the design reference, [`llir_scheduler.html` §7](../../../plugins/llir_scheduler/llir_scheduler.html)). **Tradeoff**: accumulators in AGPRs need `v_accvgpr_read` copies in the epilogue, because `v_cvt` (used to downcast FP32 accumulators to the output dtype) requires VGPR inputs. Acceptable for compute-bound GEMM with large K (~95% time in the main loop), potentially harmful where the epilogue is a larger fraction of runtime.

> **Before `gfx950-tutorial-v2.2`, pinning was a process-wide switch** called force-agpr (`TRITON_FORCE_MFMA_AGPR=1`, carried on the tutorial's Triton fork): it set `amdgpu-mfma-vgpr-form=false` for every kernel and asked the kernels for `amdgpu-agpr-alloc=256`, and the perf tables carried it as a separate config. `cd_regclass` makes the same choice per MFMA call, from the kernel source, on upstream Triton. The LLVM team's **`RewriteMFMAFormStage`** pass, which chooses AGPR vs. VGPR form for each MFMA's C/D based on register pressure, is the longer-term replacement for both.

**Requirements.** The scheduler needs Triton built from the `gfx950-tutorial-v3.1` tag (any build after [#12209](https://github.com/triton-lang/triton/pull/12209) has it) and nothing else: no plugin, no environment variable, no special build flag. **amdgcnas** is pure Python. The pins need only upstream Triton's `cd_regclass` (any build after [#11792](https://github.com/triton-lang/triton/pull/11792)).

**1. The MFMA scheduler** (in Triton as `third_party/amd/lib/Target/MFMASchedule/MFMASchedule.cpp`, opt-in per kernel with `schedule_hint="mfma-schedule"`) is an LLVM-IR-level pass that interleaves MFMA instructions with memory operations (global loads, LDS reads/writes, async copies) based on the **throughput model** of those memory operations, matching MFMA issue rate to memory-operation completion rate. To preserve this scheduling, it pins each region with `llvm.amdgcn.sched.barrier(0)` in front of every memory anchor, so LLVM's machine scheduler keeps the interleave instead of clustering the MFMAs (no misched-disable needed). Without it, the backend clusters all MFMAs together, causing register spills and MFMA stalls. See [a16w16 v5 section 5](a16w16/v5_local_prefetch/README.md#5-introduction-to-the-mfma-scheduler) for the motivation and the design reference [`plugins/llir_scheduler/llir_scheduler.html`](../../../plugins/llir_scheduler/llir_scheduler.html) (§1–§7) for the algorithm. The scheduler:
- Classifies memory operations into GR (global read), LR (local read), and LW (local write) anchors
- Distributes MFMAs among anchors based on throughput (e.g., 4 MFMAs per global load for 16-cycle MFMA, 2 for 32-cycle)
- For MXFP4 kernels, moves scale-related LR instructions to interleave with global loads and allocates remaining MFMAs after ds_write to cover LDS port contention

**2. amdgcnas — the post-assembly peephole** (`TRITON_AMDGCNAS_PLUGIN=1`, a pure-Python `amdgcn`-stage hook installed by `bench.py` — no compiler rebuild) optimizes the final generated assembly. **It is *only* the peephole** — the AGPR placement that older docs bundled under "amdgcnas" is done by the kernels' `cd_regclass` pins above. It does:
- **LICM (Loop Invariant Code Motion)**: Hoists loop-invariant instructions (e.g., LDS address calculations) to the loop prologue, with register renaming when the hoisted output is redefined inside the loop.
- **Peephole optimizations**: Interleaves MFMA with scalar instructions (`s_waitcnt`, `s_barrier`, scalar address computation for buffer loads) to maintain continuous MFMA throughput. These scalar instructions are inserted during MIR-level codegen, after the MFMA scheduler has run, so the scheduler structurally cannot reach them — this peephole is the only pass that can.

**Relative contributions.** All four kernels below carry the pins in every config, so the split
is between the scheduler and amdgcnas (TFLOPS and MFMA efficiency; a16w16 at K=8192, a8w8 at
K=16384, a4w4 at K=32768; MFMA efficiency from an ATT trace of the dispatch in the middle of the
timed window, the median of four traces for a16w16 v10, a8w8 and a4w4 v1 with `llir+amdgcnas`):

| kernel | `base` | `llir` | `llir+amdgcnas` |
|---|---|---|---|
| a16w16 v7 | 1154 TFLOPS, 56.0% | 1475, 91.6% | 1476, 93.3% |
| a16w16 v10 | 1280, 71.6% | 1513, 93.9% | 1528, 96.4% |
| a8w8      | 2880, 71.2% | 3196, 93.3% | 3294, 97.1% |
| a4w4 v1   | 4707, 64.9% | 5442, 83.0% | 5618, 91.3% |

The MFMA scheduler is the large step: +11% to +28% of throughput and 18–36 points of MFMA
efficiency, because the stock scheduler does not interleave the MFMA and memory streams. amdgcnas
adds another 1.7–8.3 points of efficiency — most on MXFP4, where the scale pipeline leaves the densest
SALU activity — worth up to 3.2% of throughput. The pins do their work underneath both: measured on
v7 with and without them, they take the `llir` loop from 116 `v_accvgpr_*` copies to none (+7.4%)
([v7 §4.3](a16w16/v7_sliceN/README.md#43-pinning-the-accumulators-cd_regclass)), and amdgcnas
runs only on the pinned kernels, since it assumes the accumulators are in AGPRs. The kernels
that sit at the 512-register ceiling without pins remain at the mercy of allocator policy — on this
pin the unpinned stock v6 build spills 241 registers (see [v6](a16w16/v6_loop_unroll/README.md)).
The upstream stories differ accordingly: pinning maps to an allocator-policy change, the
scheduler to a backend scheduling pass, and the SALU-level peephole needs a MachineInstr-level pass.

### 2.2 Running Benchmarks

The easiest way to run benchmarks with all optimizations enabled is `run_perf_table.py`:

```bash
# FP16 (a16w16)
python scripts/run_perf_table.py --kernel a16w16 --versions 8 --configs llir+amdgcnas --K 8192 --dtype fp16 --rocprof

# BF8 (a8w8)
python scripts/run_perf_table.py --kernel a8w8 --configs llir+amdgcnas --K 16384 --rocprof

# MXFP4 (a4w4)
python scripts/run_perf_table.py --kernel a4w4 --versions 1 --configs llir+amdgcnas --K 32768 --rocprof
```

This script automatically:
- Turns the scheduler off for `base` (`--schedule-hint ""`) and enables amdgcnas for `llir+amdgcnas`
- Times each config with `bench.py`'s timing ([`docs/benchmarking.md`](../../../docs/benchmarking.md)); `--rocprof` adds a kernel-trace cross-check with rocprofv3
- Calculates and reports TFLOPS, VGPRs, spills, and MFMA efficiency

### 2.3 Manual Workflow

To run benchmarks manually, run `bench.py` from the kernel directory. The kernels that use the scheduler enable it themselves, so the `llir` config is the default; `TRITON_AMDGCNAS_PLUGIN=1` adds amdgcnas (the full `llir+amdgcnas` config), and `--schedule-hint ""` turns the scheduler off for `base`:

```bash
# Enable amdgcnas (once per shell); the scheduler is on by default in v5+, a8w8 and a4w4
export TRITON_AMDGCNAS_PLUGIN=1                # amdgcnas

# FP16 (from kernels/gemm/intra_wave/a16w16/)
python bench.py --version 8 --K 8192 --dtype fp16

# BF8 (from kernels/gemm/intra_wave/a8w8/)
python bench.py --K 16384

# MXFP4 (from kernels/gemm/intra_wave/a4w4/)
python bench.py --version 1 --K 32768

# stock LLVM scheduling (the `base` config), any of the three
python bench.py --version 10 --K 8192 --dtype fp16 --schedule-hint ""
```

`bench.py` times the kernel by the tutorial's timing rules ([`docs/benchmarking.md`](../../../docs/benchmarking.md)):
a CUDA graph of back-to-back dispatches over rotating sets (inputs and output, enough to be cold)
is replayed for a 0.25 s warm-up and then a 1 s measurement window, and the mean time per
dispatch is reported with TFLOPS, the percentage of the peak at the measured clock, the window's
per-XCD clock and power, and a pass/fail check per rule.

`--rocprof` is the profiler mode: no timing, just `--warmup-dispatches` + `--iters` dispatches
back to back for an external tool (counters with `rocprofv3 --pmc`). A thread trace is taken in
the timed run itself: `run_perf_table.py` traces the dispatch in the middle of the window. To
cross-check the timing with kernel timestamps, run the timing itself under the kernel trace (no
`AMD_SERIALIZE_KERNEL`) and take the dispatches of the measurement window, which
`run_perf_table.py --rocprof` does for you:

```bash
# with TRITON_AMDGCNAS_PLUGIN from §2.3 still exported
python ../../../scripts/run_perf_table.py --kernel a16w16 --versions 8 --configs llir+amdgcnas \
  --K 8192 --dtype fp16 --rocprof
```

## 3. FP16: The Optimization Journey

The [a16w16/](a16w16/) directory documents a step-by-step optimization journey from a naive 542 TFLOPS baseline to a near-optimal 1528 TFLOPS implementation—a **~2.8× improvement** through 11 versions (v0–v10).

**Start here** to learn how to write high-performance Gluon kernels. Then proceed to [a8w8/](a8w8/) and [a4w4/](a4w4/) in that order.

## 4. BF8 and MXFP4: Applying the Same Design

The optimization principles from the FP16 journey apply directly to BF8 and MXFP4. The final kernel for all three data types shares the same fundamental design: M+N slicing, 3-stage pipeline, loop unrolling by 2, accumulators pinned to AGPRs, and the MFMA scheduler + amdgcnas optimizations.

| Aspect | FP16 (a16w16) | BF8 (a8w8) | MXFP4 (a4w4) |
|--------|---------------|------------|--------------|
| Tile size | 256x256x64 | 256x256x128 | 256x256x256 |
| MFMA instruction | `v_mfma_f32_16x16x32_f16` | `v_mfma_scale_f32_16x16x128_f8f6f4` | `v_mfma_scale_f32_16x16x128_f8f6f4` |
| cbsz / blgp | N/A | 1 / 1 (E5M2) | 4 / 4 (E2M1) |
| MFMA cycles | 16 | 32 (cbsz/blgp <= 1) | 16 (cbsz/blgp > 1) |
| Scaling | None | None | Per-group e8m0 |

The [a8w8/](a8w8/) directory provides the final optimized BF8 kernel. If you understand the FP16 journey, you will understand the BF8 kernel. The key differences are tile shape, MFMA instruction, and LDS padding.

The [a4w4/](a4w4/) directory implements the MXFP4 kernel, whose genuinely new element is the per-group scale pipeline: every 32 e2m1 elements share an 8-bit e8m0 scale that must be loaded and laid out for `mfma_scaled`. It ships in two versions — `v0_sliceN` stages scales through LDS with a `local_store` → `local_load` round-trip, while the final `v1_sliceMN` loads them straight into LDS via `buffer_load_to_lds` alongside the input tiles (no `local_store`) and uses M+N slicing for a more balanced design. See the [a4w4 README](a4w4/README.md) for full details.
