# Changelog

This file records changes to the tutorial kernels that are driven by upstream
compiler / Triton evolution.

---

## 2026-12-26 — Shorter epilogue, division-free tile mapping and start halves in the latest GEMMs

The newest version of every GEMM (a16w16 v10, a8w8, a4w4 v1, and the 8-wave a16w16, a8w8 and
a4w4 v2) does less work outside its hot loop, and changes which half of a tile each workgroup loads
first. The hot loops are unchanged (the 8-wave a4w4 v2 gets two more scalar instructions), and the
output is bit-identical to the previous kernels.

- **a16w16 v9 is split into two versions.** [`v9_cache_reuse`](kernels/gemm/intra_wave/a16w16/v9_cache_reuse/README.md) keeps v8's
  epilogue and has everything that lets more loads find their data in a cache: the XCD-aware PID
  remapping of the earlier v9, the start halves, and the mapping for larger and smaller grids.
  [`v10_beyond_hotloop`](kernels/gemm/intra_wave/a16w16/v10_beyond_hotloop/README.md) adds what runs outside the loop: the prologue, the
  epilogue and the order of the C stores. `bench.py` runs v10 by default, and `--version 9` now means
  `v9_cache_reuse`. In this entry's tables "a16w16" compares the earlier v9 with v10. In the entries
  below, "v9" is the kernel from before the split, `v9_beyond_hotloop`.
- **Quadrant-major epilogue.** The last two K steps run quadrant by quadrant, and each quadrant is
  stored before the next one starts, so the stores overlap the remaining MFMAs.
- **VGPR results for the last K step** (4-wave kernels): `cd_regclass="v"` on the final MFMAs removes
  every `v_accvgpr_mov`.
- **C stored straight from the MFMA registers.** B's columns are loaded in a permuted order, so each
  lane ends up with 8 consecutive C columns and the LDS round trip for C is gone. The 8-wave kernels
  also stored each element from 4 warps, 3 of them out of range; they now issue 16 stores per wave
  instead of 64.
- **Write-through C stores** (`cache=".wt"`): no write-back at the end of the kernel.
- **Tile mapping without a runtime division**: `get_pids_magic` in
  [`common.py`](kernels/gemm/utils/common.py), with `get_pids` as the fallback.
- **XCDs that share a tile start on different halves of it**: `get_half_starts` in the same file. Only
  the start offsets change. It shortens the launches whose loop waits for memory, and the C stores on
  larger grids. A's half also changes with bit 2 of the tile number, B's with bit 1 ([why](kernels/gemm/intra_wave/a16w16/v10_beyond_hotloop/README.md#5-spread-the-c-stores-over-the-memory)).
- **Grids of up to 256 tiles choose their own mapping**: `tile_mapping` picks `GROUP_SIZE_M` and the XCD bits of the
  start halves from the number of tiles in M and N ([why](kernels/gemm/intra_wave/a16w16/v9_cache_reuse/README.md#43-smaller-grids-which-xcds-share-a-tile)). At 4096x4096 nothing changes.
- **Grids with more than 16 rows of tiles are handed out in blocks of 16x16 tiles**: `get_pids_blocks`
  in the same file. The 256 workgroups that run together then share tiles between XCDs as they do on a
  4096x4096 grid. Kernels keep the old order when the grid does not divide into whole blocks.
- **`K` is a runtime argument in a8w8 and a4w4 v1**, which keeps the new epilogue spill-free at the
  shortest K.
- **amdgcnas** keeps the operand separators it parsed. It used to re-join operands with commas, and
  the assembler rejects `sc0, sc1`. Existing kernels assemble to the same bytes.
- **The maturity radars have new axes.** "Global latency" and "LDS latency" are now "Global prefetch" and
  "LDS prefetch", "L2 locality" is now "Cache reuse", and "Outside the loop" is new.

The design is in [v9 §3 and §4](kernels/gemm/intra_wave/a16w16/v9_cache_reuse/README.md#3-reuse-within-an-xcd-l2) and
[v10 §3 to §5](kernels/gemm/intra_wave/a16w16/v10_beyond_hotloop/README.md#3-a-shorter-prologue).

**Numbers.** One MI355X at its 1400 W power cap and default settings, Triton `gfx950-tutorial-v3.1`,
M = N = 4096, with the method of the entry below. Both versions ran in the same rounds; medians of
five runs (nine at each kernel's shortest K; 11 for a16w16 at K=16384 and 32768, a8w8 from K=8192,
the 8-wave a8w8 at K=32768 and the 8-wave a4w4 at K=8192). Change in TFLOPS:

| kernel | K=512 | 1024 | 2048 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| a16w16 (bf16; fp16 from K=16384) | +17.6% | +11.8% | +5.8% | +1.9% | +1.9% | +18.7% |
| a8w8 | +35.6% | +20.7% | +13.1% | +1.7% | +1.7% | +7.4% |
| a4w4 v1 | — | +33.3% | +13.4% | +5.2% | +2.2% | +0.3% |
| 8-wave a16w16 (bf16; fp16 from K=16384) | +27.7% | +16.6% | +10.3% | +2.5% | +1.2% | +17.3% |
| 8-wave a8w8 | +63.7% | +42.2% | +23.3% | +6.9% | +4.5% | +7.4% |
| 8-wave a4w4 v2 | — | +32.7% | +19.9% | +8.7% | +4.6% | +2.7% |

The 8-wave a4w4 gains at K=8192 and above depend on the load before the run. After a pause, the
earlier version needs 3 to 10 s of load to reach its full speed, longer than the 0.25 s warm-up. The new
one is at full speed right away. Under steady load the gains are +6.9%, +3.0% and +0.5%.

The shorter prologue and epilogue save a fixed amount of work per workgroup, so the gain is largest
at small K. At K=32768 the start halves alone add 20% in a16w16 v10, 18% in the 8-wave
a16w16, 4% in a8w8 and 2% in the 8-wave a8w8, and nothing in the a4w4 kernels. The headline rows,
TFLOPS and in-loop MFMA efficiency (median of three to six traces; one trace scatters by a few points):

| kernel, shape | before | now | TFLOPS | VGPRs / spills |
|---|---|---|---|---|
| a16w16 `llir+amdgcnas`, fp16 K=8192 | 1514, 94.0% | 1528, 96.4% | +0.9% | 456 / 0 → 500 / 0 |
| a16w16 `llir+amdgcnas`, bf16 K=8192 | 1583, 95.0% | 1613, 96.8% | +1.9% | as fp16 |
| a8w8 `llir+amdgcnas`, K=16384 | 3239, 96.5% | 3294, 97.1% | +1.7% | 448 / 0 → 496 / 0 |
| a4w4 v1 `llir+amdgcnas`, K=32768 | 5599, 90.5% | 5618, 91.3% | +0.3% | 464 / 0 → 508 / 0 |
| 8-wave a16w16, fp16 K=8192 | 1457, 97.9% | 1485, 98.7% | +1.9% | 242 / 0 → 249 / 0 |
| 8-wave a16w16, bf16 K=8192 | 1532, 97.0% | 1570, 97.6% | +2.5% | as fp16 |
| 8-wave a8w8, K=16384 | 3096, 97.5% | 3235, 98.1% | +4.5% | 256 / 8 → 252 / 0 |
| 8-wave a4w4 v2, K=32768 | 4989, 97.8% | 5126, 96.5% | +2.7% | 244 / 0 → 256 / 0 |

**fp16 at K=32768** gains the most of the long launches: a16w16 goes from 1316 to 1561 TFLOPS (in-loop
MFMA efficiency 64% -> 93%) and the 8-wave kernel from 1303 to 1528 (67% -> 96%). This comes from the
start halves. Without them the two kernels would lose 2.3% and 0.6% of their earlier TFLOPS at this
shape, because the permuted B columns change which columns one `buffer_load` fetches.

**Larger grids** (M×N), change in TFLOPS, five runs each in the same rounds:

| kernel, shortest K | 8192×4096 | 4096×8192 | 8192×8192 | 12288×8192 | 8192×8192, K=2048 |
|---|---|---|---|---|---|
| a16w16, K=512 (bf16) | +26.1% | +11.7% | +21.8% | +7.1% | +3.8% |
| a8w8, K=512 | +40.1% | +22.2% | +25.6% | +10.5% | +12.6% |
| a4w4 v1, K=1024 | +39.5% | +24.1% | +30.2% | +14.9% | +16.8% |
| 8-wave a16w16, K=512 (bf16) | +30.6% | +21.2% | +27.6% | +17.6% | +9.8% |
| 8-wave a8w8, K=512 | +68.0% | +48.9% | +61.6% | +41.1% | +23.9% |
| 8-wave a4w4 v2, K=1024 | +41.7% | +29.8% | +42.7% | +26.6% | +24.6% |

**Smaller grids** (M×N), change in TFLOPS, five runs each in the same rounds:

| kernel | 2048×2048 | 1024×8192 | 8192×1024 | 2048×4096 | 8192×2048 |
|---|---|---|---|---|---|
| a16w16, K=512 (bf16) | +12.9% | +24.0% | +22.3% | +23.2% | +13.8% |
| a16w16, K=32768 (bf16) | +28.6% | +13.5% | +16.0% | +22.1% | +2.6% |
| a8w8, K=512 | +26.3% | +38.5% | +38.4% | +39.7% | +29.3% |
| a8w8, K=65536 | +26.8% | +16.9% | +16.6% | +23.4% | +4.3% |
| a4w4 v1, K=1024 | +29.2% | +41.0% | +35.5% | +41.8% | +29.0% |
| a4w4 v1, K=131072 | +20.2% | +9.2% | +10.7% | +17.8% | -0.5% |
| 8-wave a16w16, K=512 (bf16) | +33.0% | +38.0% | +39.4% | +41.3% | +24.3% |
| 8-wave a16w16, K=32768 (bf16) | +26.8% | +13.3% | +15.6% | +23.7% | +1.9% |
| 8-wave a8w8, K=512 | +56.6% | +63.1% | +63.2% | +68.0% | +47.9% |
| 8-wave a8w8, K=65536 | +28.3% | +18.8% | +15.4% | +25.3% | +2.4% |
| 8-wave a4w4 v2, K=1024 | +41.4% | +46.5% | +46.7% | +49.1% | +40.1% |
| 8-wave a4w4 v2, K=131072 | +21.2% | +11.8% | +10.3% | +16.8% | +0.6% |

Without the start halves, a16w16 v10, a8w8 and a4w4 v1 would lose up to 2% of their earlier TFLOPS at
8192×8192, because the stores of all workgroups would reach only half of the memory channels at a time.

The blocks matter most where a row is exactly 128 KiB long. At 8192×8192 they add 9% to a16w16 v10 at
K=65536 (bf16), 10% to a8w8 and 6% to the 8-wave a8w8 at K=131072. At the shortest K they cost up to 6%
on that grid.

The a16w16 v9 and v10 READMEs each compare their kernel with the version before it in one chart (bf16,
M = N = 4096 and 8192, K = 512 to 65536). The L2 counter table in the v9 README is re-measured: v8 5.28M ->
4.82M misses per launch, v9 4.10M -> 3.16M.

---

## 2026-12-25 — One timing method for every `bench.py`, one Triton pin (`gfx950-tutorial-v3.1`)

Every `bench.py`, `run_perf_table.py`, `collect_perf.py` and `fa_kernel_time.py` now times with
[`scripts/graph_timer.py`](scripts/graph_timer.py), and every MI355X table in the kernel READMEs,
and every MI300X number in [`kernels/gemm/gfx942/`](kernels/gemm/gfx942/README.md), is re-measured
with it. What the new method does, against the two ways the repository timed
kernels before (the rules and why: [`docs/benchmarking.md`](docs/benchmarking.md)):

| | New method (`graph_timer.py`) | Old: `bench.py` (`triton.testing.do_bench`) | Old: published tables (`run_perf_table.py --rocprof`, `fa_kernel_time.py`) |
|---|---|---|---|
| Input data | `randn` for every GEMM; MXFP4 quantized from `randn` the OCP MX way ([`mxfp4_inputs.py`](kernels/gemm/utils/mxfp4_inputs.py)). A power-bound kernel's speed depends on its data: zeros run 23% faster than `randn`, uniform `[0, 1)` 3-5% faster | `randn` for a16w16; uniform random FP4 codes and scales for a4w4 | the same |
| How dispatches are issued | a CUDA graph of ~20 ms of back-to-back dispatches, replayed with two replays queued: no host launch cost and no gap between dispatches | one Python launch per call, with a cache-clearing kernel and an event pair around each | one Python launch per dispatch with `AMD_SERIALIZE_KERNEL=3`: the host waits for each dispatch, so the GPU idles for the host's launch time before the next: ~25 us for a16w16 v9 (busy 88% of the time), ~137 us with the amdgcnas plugin, whose hook hashes its source files on every launch (busy 56%) |
| What is timed | one CUDA event pair around all the replays of the window: window time / dispatches (a mean); ~0.1 s segments give the spread and drift | an event pair around each call, which also holds the ~5.6 us from the clearing kernel to the GEMM; median of the calls | each dispatch's kernel-trace duration; mean of the last 100 of 1000 |
| Cold caches | rotating sets of every tensor the kernel touches, outputs included: `max(8, ceil(256 MiB / set) + 2)` sets, so every dispatch finds its data out of L2 and the 256 MiB MALL; no flush kernel | one set of inputs, a 256 MB zero-fill before every call; the output is allocated per call | rotating inputs, 512 MB in all (3 sets at a16w16 K=8192); the a8w8, a4w4 and attention outputs were allocated per call, so they did not rotate |
| Dirty lines from setup | one 256 MiB read before timing writes them back | the zero-fill leaves 256 MB dirty before every call: the GEMM after it needs 4-6% more cycles | not handled |
| Warm-up | 0.25 s of replays, then a 1 s window: past the start-up dip (~50 ms) with a margin; the GPU's clock and power have settled before the window | 25 ms and 100 ms, converted to call counts from a 5-call estimate that a one-time stall inflates: ~60 timed calls, 13-28 ms into the load, inside the start-up dip | 1 dispatch; the idle gaps keep the GPU below its power limit (~970 W of 1400 W, ~1980 MHz instead of ~1650 MHz back to back) |
| Profiler | none in the timed run, and the result checks it | none | the timed run is the profiled run |
| ATT (MFMA efficiency) | the new method's own timed run (graph replay, rotating sets) under `rocprofv3 --att`, tracing the dispatch in the middle of the window, at ~1.65 GHz like the rest of the window. ATT serializes that dispatch (a ~0.1 ms idle gap before it), so read its cycle counts, not its time | — | dispatch 15, 2.8 ms into the load, in the start-up power transient at 1.1-1.3 GHz, on one input set already in cache: memory stalls barely show (a16w16 v9 98.3% in-loop, against ~95% in the window); without `--rocprof` the TFLOPS came from the `do_bench` run inside the ATT-profiled process |
| Clock and power | the window's per-XCD effective GFX clock, power, busy and power-limiter time from the firmware metrics table (MI300X and MI350/MI355X); TFLOPS also as a percentage of the peak at that clock | not recorded | not recorded |
| Conditions | input fill, sets, GPU (PCI address, serial number), power cap, clock settings, warm-up and window, versions, and a pass/fail check per rule, in every result (`RESULT` JSON line, `--result-json`) | not recorded | not recorded |
| Triton cache | each run compiles into a private cache, and so does `occ.sh` | the user's cache | `run_perf_table.py` and `occ.sh` deleted `~/.triton/cache` |
| a16w16 v9 `llir+amdgcnas`, 4096x4096x8192 fp16, one MI355X, 3 runs each | **181.3 us, 1516 TFLOPS** (runs 181.1, 181.3, 181.4) | 196.5 us, 1399 TFLOPS: -7.7% (runs 192.1, 197.4, 196.5) | 185.5 us, 1482 TFLOPS: -2.3% (runs 185.5, 185.0, 186.1). With an earlier firmware and driver the same comparison read +3.5% |

`--rotating-buffer-size` is replaced by the set rule (`--sets` overrides it, for experiments, as
`--warmup-s` and `--window-s` override the warm-up and window); the intra-wave a8w8/a4w4
`matmul()` and the attention wrapper take their output buffers. `bench.py --timeline` with
[`scripts/run_timeline.py`](scripts/run_timeline.py) shows the raw data behind the mean: every
dispatch's time over a 2 s run from an idle GPU, from `rocprofv3 --kernel-trace`, plotted against
time. `scripts/calc_kernel_time.py`, which averaged every dispatch of a kernel trace, is removed:
`graph_timer.trace_window_stats` averages the measurement window's dispatches, and
`run_timeline.py` shows them all. `scripts/benchmark_prepared.py`, a dispatch driver for profilers
through a pre-bound launcher, is removed too, with that launcher (`scripts/prepared_kernel.py`)
and the attention `bench.py --prepared` option that also used it: every `bench.py --rocprof`
issues the same back-to-back dispatches over the same sets.

**The tables.** Every MI355X table in the kernel READMEs is re-measured with the new method, and
the READMEs now carry only these numbers: one MI355X at its 1400 W power cap and default settings, the
median of three runs taken interleaved (every configuration once per round), MFMA efficiency from
ATT of the dispatch in the middle of the window. They were measured on Triton `gfx950-tutorial-v3.1`, which
is now the pin for the MI355X kernels too, so one tag builds every kernel in the repository.
`v3.1` is `v3.0` plus five commits (the MFMA scheduler on gfx942, the removal of the
off-by-default `ScalarizePackedFOps` pass, refactors); the tuned `fmha_v4` loop takes the same
cycles per iteration on both (4577 against 4591). The old tables were measured with the old
published-tables path above (serialized `rocprofv3` timing, the mean of the last 100 of 1000
dispatches) on `v3.0`, on one MI355X, with earlier firmware and driver versions and not
necessarily on the same GPU, so **the last column is not the effect of the method alone**: on one GPU
on one day, the old path reads a16w16 v9 2.3% below the new one (the last row of the table above).
Headline rows, old -> new, TFLOPS and in-loop MFMA efficiency per SIMD (the full old tables are in
the READMEs' git history):

| kernel, shape | old (`v3.0`, serialized) | new (`v3.1`, graph replay) | TFLOPS |
|---|---|---|---|
| a16w16 v0 `base`, fp16 K=8192 | 542 | 542 | 0.0% |
| a16w16 v4 `base` | 1056 | 1087 | +2.9% |
| a16w16 v9 `base` | 1354 | 1276 | -5.8% |
| a16w16 v9 `llir` | 1594 | 1500 | -5.9% |
| a16w16 v9 `llir+amdgcnas` | 1600, 98.4% | 1515, 95.2% | -5.3% |
| a16w16 v9 `llir+amdgcnas`, K=16384 | 1657 | 1522, 95.3% | -8.1% |
| a16w16 v9 `llir+amdgcnas`, bf16 K=8192 | 1682, 97.1% | 1583, 95.9% | -5.9% |
| a8w8 `llir+amdgcnas`, K=16384 | 3433, 99.7% | 3241, 95.3% | -5.6% |
| a4w4 v1 `llir+amdgcnas`, K=32768 | 5810, 94.1% | 5596, 90.4% | -3.7% |
| 8-wave a16w16, fp16 K=8192 | 1502, 99.8% | 1452, 98.6% | -3.3% |
| 8-wave a16w16, bf16 K=8192 | 1547, 99.8% | 1534, 97.7% | -0.9% |
| 8-wave a8w8, K=16384 | 3123, 99.9% | 3111, 97.0% | -0.4% |
| 8-wave a4w4 v1, K=32768 | 5047, 81.3% | 5036, 80.7% | -0.2% |
| 8-wave a4w4 v2, K=32768 | 5200, 98.9% | 4906, 98.1% | -5.6% |
| `fmha_v4` tuned | 1285, 89.2% | 1288, 89.5% | +0.2% |
| `fmha_v3` tuned | 1213, 81.0% | 1217, 81.0% | +0.3% |
| `fmha_v4` stock | 1171, 68.7% | 1181, 68.7% | +0.9% |
| `fmha_v3` stock | 1116, 64.7% | 1127, 64.7% | +0.9% |
| ROCm/FlyDSL | 1304, 84.8% | 1278, 84.6% | -2.0% |

- **Power and clock.** Back to back, every scheduled GEMM runs at the 1400 W power cap. The attention
  kernels settle below it, at 1300-1340 W. The unscheduled a16w16 v0-v3 stay below it and run at the
  top clock, ~2390 MHz. In the old path the idle gap before every dispatch kept the GPU below the cap
  (a16w16 v9: ~970 W and ~1980 MHz, against 1400 W and ~1650 MHz back to back). The higher clock did
  not make it faster: memory latency is fixed in nanoseconds, so v9 needs ~366k cycles per dispatch
  there against ~299k back to back. Which of the two wins has changed with the firmware and driver (the
  v9 row of the first table).
- **The GEMMs' MFMA efficiency is lower**, by 0.6-4.4 points at the headline shapes and more at larger K
  (a16w16 v8 at K=16384: 98.1% -> 85.1%), because the trace is now taken in the window at ~1.65 GHz, where
  memory latency costs more cycles, instead of at dispatch 15 in the start-up dip. The attention
  loop does not wait on memory, and its efficiency and cycles per iteration are unchanged.
- **MXFP4** inputs are now `randn` quantized the OCP MX way instead of uniform random codes,
  which accounts for part of the a4w4 change.
- **Claims that changed with the data**, rewritten in the READMEs:
  - 8-wave a4w4: v2 leads v1 only at K=8192 (+1.5%). At K=16384 v1 is ahead by 1.6%, and at K=32768 the
    two are level: v1 leads by 1-3% in the 1 s window and v2 by 1.7% after 6 s of load. v2 issues its
    MFMAs more densely and runs at 1376 MHz against v1's 1704 at the power cap. The 8-wave MXFP4 bar
    of the GEMM summary is v1.
  - 8-wave vs 4-wave: the 4-wave a8w8 now leads at every K (the 8-wave kernel was level with it at
    K=32768), and the two a16w16 kernels are level at K=32768.
  - a16w16 v6 `llir`: 53.5% MFMA efficiency, now below v5's 58.2% (was 89.9%, above v5's 80.4%). It was
    already the slower of the two (1154 vs 1177 TFLOPS now, 1158 vs 1209 before).
  - a16w16 v7 accumulator pins: the stock build is now 1% faster with them (1154 vs 1140; on
    `v2.3` it was 3% slower), and under the scheduler they are worth +7.4% (1373 -> 1475).
  - a16w16 v8 at K=16384 no longer holds its efficiency (v8 85.1%, v7 78.4%; was 98.1% and
    97.3%), and is no faster than v7 there (1369 vs 1398 TFLOPS). v9's L2 locality recovers it
    (1522 TFLOPS, 95.3%).
  - a16w16 v9 over v8: +1.5 points of MFMA efficiency at nearly the same clock (the README
    described a clock gain at unchanged efficiency).
  - `fmha_v4` is now 0.8% ahead of FlyDSL (was 1.4% behind). The `SCALE_ON_Q` fold is worth +1.5% on
    `fmha_v3` and +0.7% on `fmha_v4`, where it is about the size of the run-to-run spread.
- **Run-to-run spread** is under 1.1% on almost every row. The exceptions are the large-K rows of
  a16w16 (8-wave K=32768 5.1%, v8 K=16384 5.0%, v9 K=16384 2.8% and K=32768 1.7%) and the 4-wave
  a8w8 at K=32768 (4.0%).

---

## 2026-10-11 — `gfx950-tutorial-v3.1` for the MI300X (gfx942) kernels

[`gfx950-tutorial-v3.1`](https://github.com/triton-lang/triton/releases/tag/gfx950-tutorial-v3.1)
is upstream Triton `main` at `b575c0c38`, the merge of
[triton-lang/triton#12229](https://github.com/triton-lang/triton/pull/12229): **the MFMA
scheduler runs on gfx942 (MI300X) too**, with each target's LDS bandwidth in its cost model.
**It is the pin for [`kernels/gemm/gfx942/`](kernels/gemm/gfx942/README.md) only; the MI355X
kernels stay on `v3.0`**, where their numbers were measured. Nothing is carried on top, and the
two LLVM pins are unchanged from `v3.0` (core `b010a18d`, AMD codegen `6bc4aaf6`). Every pin
since `v2.3` is a plain upstream commit, so the `gfx950-tutorial` development branch on
`triton-lang/triton` is no longer used; the tags are all there is to build.

GEMM performance on MI300X, M=4096, N=4864, TFLOPS and in-loop per-SIMD MFMA efficiency
(protocol in [`kernels/gemm/gfx942/README.md`](kernels/gemm/gfx942/README.md) §3; `torch` is
hipBLASLt through the same harness):

**fp16**

| K | intra_wave TF | eff | inter_wave TF | eff | torch TF |
|---|---|---|---|---|---|
| 2112 | 587.7 | 90.89% | **609.0** | 99.63% | 593.6 |
| 4160 | 655.6 | 90.88% | **679.5** | 99.72% | 609.3 |
| 8256 | **653.7** | 90.84% | 637.8 | 98.07% | 589.3 |
| 16448 | 654.8 | 90.86% | **662.6** | 99.78% | 608.6 |

**bf16**

| K | intra_wave TF | eff | inter_wave TF | eff | torch TF |
|---|---|---|---|---|---|
| 2112 | 605.8 | 90.89% | **636.7** | 99.63% | 617.9 |
| 4160 | 692.4 | 90.88% | **713.5** | 99.72% | 634.0 |
| 8256 | 694.1 | 90.87% | **701.2** | 98.63% | 641.0 |
| 16448 | 698.5 | 90.86% | **705.5** | 99.78% | 646.0 |

---

## 2026-10-10 — Re-pin to `gfx950-tutorial-v3.0`

[`gfx950-tutorial-v3.0`](https://github.com/triton-lang/triton/releases/tag/gfx950-tutorial-v3.0)
is upstream Triton `main` at `3b0c7f081`, the merge of
[triton-lang/triton#12209](https://github.com/triton-lang/triton/pull/12209): **the GEMM model of
the LLIR scheduler — from here on the MFMA scheduler — is now an opt-in pass in Triton**, `schedule_hint="mfma-schedule"`. Nothing is
carried on top. The two LLVM pins are unchanged from `v2.3` (core `b010a18d`, AMD codegen
`6bc4aaf6`), so the attention plugin keeps its ABI.

### What changed, and why it matters

1. **The GEMM scheduler moved into Triton.**
   `third_party/amd/lib/Target/MFMASchedule/MFMASchedule.cpp` is the plugin's MFMA ↔ memory model
   after its review round: spans cut at pre-existing `sched.barrier`s, a fence in front of each
   memory anchor and after each `cd_regclass` pin, the wider MFMA cycle table, per-block rollback,
   no environment knobs. The intra_wave kernels that used the plugin — a16w16 v5–v9, a8w8, a4w4 v0
   and v1 — now pass `schedule_hint="mfma-schedule"` to their launch themselves (`matmul()` in each
   `matmul_kernel.py`); v0–v4 predate the scheduler and take no such option. The three intra_wave `bench.py`
   lose the `LLVM_PASS_PLUGIN_PATH` dlopen hook and take `--schedule-hint` instead (`""` turns the
   scheduler off); `run_perf_table.py` and `run_counter_collection.py` express `base` as that
   argument and keep only amdgcnas in the environment. The config names (`base`, `llir`,
   `llir+amdgcnas`) do not change. Measured against the `v2.3` plugin on the same build, same GPU,
   back to back, every `llir` and `llir+amdgcnas` row is within ±1.5% and the in-loop MFMA
   efficiency within a point.

2. **The plugin keeps only the co-execution model.**
   `plugins/llir_scheduler/LlirSchedPlugin.cpp` (1463 lines, from 2135) is the MFMA ↔ VALU model the
   attention kernels use: span classification between `ConvertWarpPipeline`'s barriers,
   `sched_group_barrier` declarations, the over-capacity path, memory-stage pacing. A kernel without
   `sched.barrier`s is left untouched. The `.so` is rebuilt against the core LLVM `b010a18d`. The
   plugin has no environment knobs any more: the memory-stage pacing is two `s_nop`s, built in, so
   the attention README's "no `s_nop`" ablation row, which needed `LLIRSCHED_WP_MEMNOP=0`, is
   retired. Its `v2.3` numbers were 1199 / 79.5% (`fmha_v3`) and 1274 / 85.9% (`fmha_v4`): the pacing
   is worth +0.8 and +2.1 points of in-loop efficiency. `fmha_v4` and `fmha_v3` on the co-exec-only
   plugin against the `v2.3` plugin on this build: 1285.1 vs 1286.8 and 1213.1 vs 1213.2 TFLOPS, with
   identical efficiency and cycles per iteration.

### Numbers

Re-measured on one MI355X on 2026-10-10. The `v3.0` build reproduces every `v2.3` number within
noise before any kernel change: `llir` rows within ±1.3%, attention identical to the decimal
(`fmha_v4` tuned 1286.8 vs 1289.0 at 89.2% vs 89.3%, the same 4589 cycles per iteration; every
attention row, FlyDSL included, reads −0.2%, the day's clock), stock `base` rows within their usual
±5%. The tables now carry the `schedule_hint` kernels and the co-exec-only plugin: a16w16 v9 fp16
1354 / 1594 / 1600 (`base` / `llir` / `llir+amdgcnas`), v9 bf16 1682, a8w8 2976 / 3342 / 3433,
a4w4 v1 5188 / 5677 / 5810, `fmha_v4` 1285 at 89.2%, `fmha_v3` 1213 at 81.0%. The FP16 headline
moves from 1605 to 1600 TFLOPS, which is noise.

---

## 2026-09-28 — Re-pin to `gfx950-tutorial-v2.3`

[`gfx950-tutorial-v2.3`](https://github.com/triton-lang/triton/releases/tag/gfx950-tutorial-v2.3)
is upstream Triton `main` at `d19d4ca14`, with **nothing on top**. Everything `v2.2` carried or was
waiting for has landed, so a plain upstream build now reproduces the tutorial.

### What changed, and why it matters

1. **The pin is plain upstream.** The three open items of `v2.2` are closed:

   | item | `v2.2` | `v2.3` |
   |---|---|---|
   | target machine when a pass plugin is loaded | carried [#10849](https://github.com/triton-lang/triton/pull/10849) | merged (`4fd7cc5cf`) |
   | `amdgpu-use-amdgpu-trackers` | carried [#11663](https://github.com/triton-lang/triton/pull/11663): passed only when `waves_per_eu > 1` | upstream no longer passes the flag at all ([#11763](https://github.com/triton-lang/triton/pull/11763)) |
   | AMD codegen LLVM | `ce3529423`; the pin stopped short of `d26ff26e`, which broke register pressure tracking on gfx950 | `6bc4aaf6` = `d26ff26e` plus the fix, "Do not always set DAG.Pressure" ([#12003](https://github.com/triton-lang/triton/pull/12003), [#12016](https://github.com/triton-lang/triton/pull/12016)) |

   The core LLVM stays `b010a18d`, so the llirSched `.so` keeps its ABI. For the tutorial kernels
   the trackers are off on both pins, since none of them requests `waves_per_eu > 1`.
2. **`amdgcnas` LICM fix — the re-pin exposed a wrong-result bug in the plugin.** When LICM hoists
   an instruction whose register is written again inside the loop, it renames the hoisted copy to
   a register that is free *inside the loop*. If the value is also read after the loop, the
   epilogue can overwrite that register before those reads: the accumulator read-backs
   (`v_accvgpr_read_b32`) do. With the register assignment of the new LLVM this hit `intra_wave`
   a4w4 v1, whose `llir+amdgcnas` build returned wrong results (max abs error ~390) at full speed.
   The bug does not depend on the pin; on `v2.2` the renamed register happened to survive. A
   hoisted value that is read outside the loop now takes a register no other block touches, and two
   related holes are closed
   ([plugin README](plugins/amdgcnas/README.md#what-licm-may-hoist)). All 27 `intra_wave`
   configurations check against the reference on both pins, the fix costs nothing (a4w4 v1 still
   hoists 21 instructions, same register count), and every `llir+amdgcnas` number below was
   measured with it.

### What happened to the three v2.1 causes

1. **`amdgpu-use-amdgpu-trackers`** — gone upstream (#11763). Same effect on the tutorial as
   `v2.2`'s #11663; the A/B is below.
2. **`computePSetLimit` underflow** — fixed since `v2.2`, unchanged.
3. **`ConvertWarpPipeline` head barrier** — unchanged upstream. Attention still gets about half of
   the lost efficiency back, from a different change (below).

### Findings on v2.3

Every number was re-measured on a well-performing MI355X with the protocol of the 2026-09-03
refresh, and `v2.2` was re-measured on the same GPU the same day, alternating with `v2.3` row by
row. The comparisons below are against that control. Headline: **542 -> 1605 TFLOPS (~3.0x)** on
a16w16 FP16; a8w8 **3417**, a4w4 v1 **5815**, BF16 v9 **1694**, `fmha_v4` **1289** (0.987x FlyDSL).

- **The GEMMs are at parity with `v2.2`.** The `llir`, `llir+amdgcnas` and `inter_wave` headline
  rows are within 2% of the same-day control, which is the run-to-run spread of those rows. The
  loops of `inter_wave` a16w16 and a8w8 are instruction-for-instruction identical on the two pins;
  the a4w4 ones differ in register assignment only.
- **Attention gains ~2% and 4 to 4.6 points of in-loop MFMA efficiency.** Tuned `fmha_v4`
  1261 -> **1289** (84.7% -> 89.3%; 4836 cycles per iteration on `v2.2`), tuned `fmha_v3`
  1191 -> **1216** (76.9% -> 81.0%; 5330 on `v2.2`); the stock rows move by less than 1%. Both
  tuned kernels now sit about 10.5 points below their budget ceilings (100% and 91.4%), against
  ~5.5 on `v2.0` and ~15 on `v2.1` and `v2.2`. The cause
  is [#11719](https://github.com/triton-lang/triton/pull/11719), a correctness fix to the membar
  filter that makes `ConvertWarpPipeline` close each memory stage with an LDS-synchronizing
  barrier: `s_waitcnt lgkmcnt(0)`, then `s_barrier`, where it used to place a plain `s_barrier`.
  The filter is now direction-aware, so a `ds_read` followed by a direct-to-LDS refill of the
  same buffer counts as a conflict. With a plain barrier LLVM waits for each `ds_read` result
  where it is first used, inside the next compute stage: a staircase of `s_waitcnt lgkmcnt(14)`
  … `lgkmcnt(0)` between the MFMAs. With the local barrier one wait at the end of each memory
  stage covers them all. Per loop body, the LDS waits inside the compute stages go from 42 to 0,
  those at the end of the memory stages from 0 to 4, and the instructions from 594 to 556.
  Confirmed by reverting that one change on the pin, which gives back the `v2.2` loop. The
  trackers, FP fusion and the codegen LLVM were each ruled out: the assembly is identical with
  the trackers forced on and with FP fusion turned back on, and the efficiency follows the Triton
  build when the two AMD codegen LLVMs are swapped (84.7% with `v2.2`'s Triton and either LLVM,
  89.2% with `v2.3`'s). The 8-wave GEMMs have the same barriers and waits on both pins.
- **Turning the trackers off regresses nothing against `v2.2`,** which already had them off for
  these kernels. Forcing them back on, stock `base` build, FP16 K=8192:

  | | trackers off (the pin) | trackers forced on |
  |---|---|---|
  | a16w16 v5 | 1075 | 1042 |
  | a16w16 v6 | **218**, 241 spills | 1043, no spills |
  | a16w16 v7 | 1211, 8 spills | 1187, 68 spills |
  | a16w16 v9 | 1378 | 1386 |

  The unpinned stock v6 is still the one kernel that needs them, and the pinned v7 the one they
  hurt.
- **Pins cost the stock build and pay under llirSched,** as on `v2.2`. On v7, with vs without pins:
  `base` 1207 vs 1244, `llir` 1548 vs 1423.
- **Register counts move with the new codegen LLVM, without effect:** a16w16 v8 and v9 use 456
  VGPRs (448 on `v2.2`), a4w4 v1 464 (452 to 456). `inter_wave` a4w4 v0 spills 26 registers instead
  of 34 and v1 still 12.
- **`inter_wave` a4w4 v0 at K=8192 is 3.6% faster** (3508 -> 3635, three rounds each). At K=32768
  it is +1.3%, within noise.
- **The K=32768 a16w16 rows are lower than published on `v2.2`, and it is not the pin:**
  `intra_wave` v9 reads 1324 / 72.1% (was 1432 / 83.5%) and `inter_wave` 1311 / 72.2% (was
  1328 / 76.5%), but `v2.2` re-measured the same day reads the same: 1321 vs 1327 and 1311 vs 1316
  over three rounds.
- **Stock rows are the noisy ones.** Single runs of the `base` configs, and of a4w4 v0 `llir`,
  differ by up to ~5% on either pin (a4w4 v1 `base` read 4985 to 5245 over four runs). The
  `llir+amdgcnas` rows repeat within 1 to 2%, with one exception: a16w16 v9 at K=16384 has two
  levels, ~1655 and ~1540, and about one run in four lands on the lower one, on both pins (3 of 12
  runs on `v2.2`, 4 of 14 on `v2.3`). v7 at the same shape does not (1566 to 1578 over 16 runs).
- **FP fusion is off by default upstream** ([#11270](https://github.com/triton-lang/triton/pull/11270)).
  The attention kernels compile to the same code either way, and their error against the fp32
  reference is unchanged.
- **Not re-measured:** the L2 counter table in `a16w16/v9_beyond_hotloop` §5.5, and the
  head-barrier experiment of the 2026-09-03 refresh (attention cause 3).

## 2026-09-26 — Re-pin to `gfx950-tutorial-v2.2`

[`gfx950-tutorial-v2.2`](https://github.com/triton-lang/triton/releases/tag/gfx950-tutorial-v2.2)
is upstream Triton `main` at `01c5d2ac6` plus two upstream PRs that are in review. It is the first
pin that carries **no fork-only feature**: the two mechanisms the tutorial used to get from its own
Triton commits now come from upstream.

### What changed, and why it matters

Neither change is here for performance — each does what the fork mechanism it replaces did, within
a couple of percent. They matter because the kernels now rely on upstream Triton for them, which is
a step from tutorial code toward production code.

1. **`cd_regclass` replaces force-agpr.** Keeping MFMA accumulators in AGPRs used to be a
   process-wide switch in the tutorial's Triton fork (`TRITON_FORCE_MFMA_AGPR=1`, which set
   `amdgpu-mfma-vgpr-form=false` for every kernel). It is now a per-MFMA option in upstream Gluon,
   `gl.amd.cdna3.mfma(..., cd_regclass="a")` and `gl.amd.cdna4.mfma_scaled(..., cd_regclass="a")`
   ([triton-lang/triton#11792](https://github.com/triton-lang/triton/pull/11792)), and it is part of
   the kernels themselves from a16w16 v7 on, and in a8w8 and a4w4 — no env var, no config. The
   configs are now `base` / `llir` / `llir+amdgcnas`. Why v7 is where the pins come in:
   [a16w16 v7 §4.2–§4.3](kernels/gemm/intra_wave/a16w16/v7_sliceN/README.md#43-pinning-the-accumulators-cd_regclass).
   The LLIR scheduler is adjusted to the pin asm: it keeps each pin next to its MFMA and fences the
   pinned MFMAs, otherwise the pins turn into `v_accvgpr` copies
   ([plugin README](plugins/llir_scheduler/README.md#register-class-pins)).
2. **`gl.map_elementwise` replaces `gl.warp_predicate`.** `fmha_v4` skips the lazy softmax rescale
   per wave with a branch. That branch used to need `gl.warp_predicate`, a primitive only the
   tutorial's fork had; it is now written with upstream's
   [`map_elementwise`](https://triton-lang.org/main/python-api/generated/triton.language.map_elementwise.html)
   and still lowers to `s_and_saveexec` + `s_cbranch_execz`
   ([attention §5](kernels/attention/README.md#5-fmha_v3--fmha_v4-getting-under-the-budget)). **`fmha_v4`
   without llirSched now builds on upstream Triton alone, ready for production use**; llirSched adds
   the tuned schedule on top.

### The two commits on top of upstream `main`

| commit | why the tutorial needs it |
|---|---|
| [#10849](https://github.com/triton-lang/triton/pull/10849) — always set the target machine when an arch is given | llirSched is an LLVM **pass plugin**; without this, Triton runs O3 with no target machine whenever a plugin is loaded, and codegen regresses (v9 `llir` -11%). It replaces the fork's `LLVM_PASS_PLUGIN_KEEP_TARGET_MACHINE`. |
| [#11663](https://github.com/triton-lang/triton/pull/11663) — pass `amdgpu-use-amdgpu-trackers` only when `waves_per_eu > 1` | The trackers flag is behind the `intra_wave` regression of v2.1 (cause 1 below). |

Both are under review. The next pin will take them from upstream `main`, together with the LLVM fix
for the AMD codegen scheduler. That fix is also why this pin stops at `01c5d2ac6`: four days later
(#11916) upstream moved the AMD codegen to `triton-lang/llvm-project@d26ff26e`, whose gfx1250
co-execution scheduler records a rejected schedule's register pressure in
`GCNSchedStage::checkScheduling()` and, on gfx950, turns stock `intra_wave` loops into AGPR↔VGPR
copy storms (v9 -15%, a4w4 v1 -20%) and makes every `inter_wave` kernel spill. The fix is with the
LLVM team. The core LLVM stays `b010a18d`, so the llirSched `.so` keeps its ABI; the AMD codegen
LLVM is `ce3529423`.

### What happened to the three v2.1 causes

1. **`amdgpu-use-amdgpu-trackers`** — #11663 turns the trackers off for every GEMM here, since none
   requests `waves_per_eu > 1`. That removes the `llir` spill collapses and is right for the pinned
   kernels (v7 `base` spills 8 with the trackers off, 64 with them on). It costs the unpinned stock
   v6, below.
2. **`computePSetLimit` underflow** — fixed through the AMD codegen LLVM (`ce3529423` includes
   llvm#216372). `inter_wave` a4w4 v2 goes 93.9% -> 98.9% loop MFMA efficiency and v1 75.3% -> 81.3%.
3. **`ConvertWarpPipeline` head barrier** — unchanged. The attention ATT figures are identical to
   v2.1, so attention still sits ~9 points of in-loop efficiency below v2.0.

### Findings on v2.2

Every number was re-measured on a well-performing MI355X with the protocol of the 2026-09-03
refresh. Absolute TFLOPS differ by up to ~17% between MI355X parts and drift over weeks, so v2.1 was
re-measured on the same GPU the same day, and the comparisons below are against that. Headline:
**543 -> 1608 TFLOPS (~3.0x)** on a16w16 FP16; a8w8 **3476**, a4w4 v1 **5804**, BF16 v9 **1696**,
`fmha_v4` **1261** (0.967x FlyDSL). Apart from the rows below, like-for-like numbers move by less
than 4% against v2.1.

- **a16w16 v6 `llir` no longer collapses:** 226 TFLOPS with 129 spills on v2.1, **1158** with 8
  on v2.2 (trackers off). a4w4 v0 and v1 under `llir` (now pinned) likewise lose their v2.1 spill
  collapses: 713 -> 5137 and 3423 -> 5648.
- **a16w16 v6 `base` does collapse:** 1130 on v2.1, **219 with 241 spills** on v2.2, because
  #11663 turns the trackers off; forcing them back on gives 1038 with no spills. It is the only row
  that gets much worse, and v6 is unpinned — the pins arrive in v7.
- **Pins cost the stock build and pay under llirSched.** On v7, with vs without pins: `base` 1203
  vs 1237, `llir` 1556 vs 1435.
- **llirSched always places a memory anchor's fence in front of the anchor** (no env var): up to
  +1% on pinned kernels, -2.6% and -1.7% on the unpinned v5 and v6 `llir` rows.
- **`inter_wave/a4w4`: v2 stays ahead of v1 at every K** (+3.0 to +6.6%). On a slower MI355X
  measured the same day, v1 led at K >= 16384: v2 is power-bound and loses more on a slower part.
- **Pinned kernels spill a little outside the loop:** a16w16 v7 8 registers, a4w4 v0 16 (`base`)
  and 28 (`llir`), with no scratch access in the loop.
- **Not re-measured:** the L2 counter table in `a16w16/v9_beyond_hotloop` §5.5, a memory-access
  property of the kernel that the pin does not change.

## 2026-09-03 — Performance refresh on `gfx950-tutorial-v2.1` (plain rocprofv3)

Every performance number in the tutorial re-measured on a **stock** `gfx950-tutorial-v2.1` build
(no local LLVM or Triton patches), on one MI355X (gfx950), with **plain `rocprofv3` and rotating tensors**, 1000 dispatches, last-100
average. **No prepared launch**: kernel-trace timing already excludes host launch overhead, so the
prepared launcher was not buying accuracy, and measured side by side it is not faster either
(a16w16 v9 reads 1587 plain vs 1571 prepared). Every number below is from that one GPU.

**Headline: 525 -> 1587 TFLOPS (~3.0x)** on a16w16 FP16 K=8192. a8w8 **3527**, a4w4 v1 **5843**,
BF16 v9 **1682**.

### Three independent causes, and which kernels each one hits

The v2.1 pin regresses three different groups of kernels for three unrelated reasons. They are
listed here with what was actually done to confirm each, because the three had been conflated.

| # | cause | kernels hit | confirmed by |
|---|---|---|---|
| 1 | **`amdgpu-use-amdgpu-trackers`** — Triton flag, **new in v2.1** | 4-wave `intra_wave` under `llir` **without** `force-agpr` | not passing the flag |
| 2 | **`computePSetLimit` unsigned underflow** — LLVM, fix **missing** from the pin | 8-wave `inter_wave` GEMMs | applying LLVM #216372 |
| 3 | **`ConvertWarpPipeline` head-barrier behaviour changed** — Triton, **narrowed between v2.0 and v2.1** | attention (`fmha_v3` / `fmha_v4`) | building v2.1 with v2.0's `ConvertWarpPipeline.cpp` |

**1 — `amdgpu-use-amdgpu-trackers`.** `make_amdgcn()` appends it unconditionally for
gfx942/gfx950; it is **absent from both `v1.1` and `v2.0`**. Under `llir` without `force-agpr`:
a16w16 v6 spills 129 registers and collapses to **228 TFLOPS** (published 1166, no spills), a4w4 v0
goes 40 -> **186** spills (~710 TFLOPS), a4w4 v1 goes 0 -> **12**. Not passing it (LLVM's default) restores each
to at or above its published number. It costs the `base` config ~4%, so gate it rather than revert.
`force-agpr` masks the whole problem, which is why the headline numbers never showed it.

**2 — `computePSetLimit` underflow.** The limit is computed in **unsigned** arithmetic and wraps
when the reserved-register weight exceeds it, silently disabling pressure checking. Fixed by
[llvm#216372](https://github.com/llvm/llvm-project/pull/216372), merged **16 days after** this
pin's LLVM commit `b010a18d`; the change that *exposes* it,
[#213584](https://github.com/llvm/llvm-project/pull/213584), **is** in the pin. It reaches
`inter_wave` because those kernels set `amdgpu-agpr-alloc=0,0` — the restricted-availability case
the fix's own comment names. Applying it restores MFMA efficiency to published values on
`inter_wave` a16w16, a8w8, a4w4 v1 and v2, **but costs a4w4 v0 ~42% throughput** (4473 -> 2599),
so it is not a clean cherry-pick.

**3 — `ConvertWarpPipeline` head barrier.** `v2.0` placed the loop-carried wrap-around barrier at
the **top** of the loop body unconditionally, so its `setprio` primed cluster 0's priority every
iteration; `v2.1` gates that behind `shouldPlaceBackedgeBarrierAtHead()` and keeps `setprio` at
section ends. Rebuilding v2.1 with `v2.0`'s `ConvertWarpPipeline.cpp` and `warp_pipeline.py` and
changing nothing else recovers `fmha_v4` **1294 -> 1327 TFLOPS** and **85.1% -> 91.7%** in-loop
MFMA (4812 -> 4467 cyc/iter), and `fmha_v3` **1215 -> 1265**, against the v2.0 published
1323 / 94.2%.

### Other findings from the refresh

- **`inter_wave/a4w4` v2 now beats v1** — **5159 / 93.80%** against v1's **4885 / 75.10%**,
  reversing the documented ordering. **This is not just v1 regressing.** Both moved, in opposite
  directions: on one die, v1 went 4930 -> 4798 (-2.7%) while v2 went 4807 -> 4958 (+3.1%). Neither
  cause restores the old order — applying #216372 lifts v1 to 4885 but v2 to 5007, and building
  with `v2.0`'s `ConvertWarpPipeline` lifts v1 to 4958 (spills 14 -> 12, its published count) but
  leaves v2 at 5113. v2 leads in every configuration tested, so **v2 is genuinely the better
  8-wave MXFP4 choice on this pin**, not an artifact of the regressions.

- **The 4-wave route now leads the 8-wave one at every K on a16w16**, reversing the v1.1 reading
  where the 8-wave kernel edged it at K <= 16384. The reversal is on the 4-wave side: those
  numbers rose sharply on v2.1 while the 8-wave ones barely moved.

- **Still unexplained**: a16w16 v5 under `llir+force-agpr` spills ~250 registers regardless of
  cause 1 or cause 2. No published number exists for that cell, so it is not a regression that can
  be demonstrated — just a broken config.


## 2026-08-31 — Re-pin to `gfx950-tutorial-v2.1` (rebase onto current upstream main)

[`gfx950-tutorial-v2.1`](https://github.com/triton-lang/triton/releases/tag/gfx950-tutorial-v2.1)
rebases the tutorial's two carried commits onto current upstream `main` (`c349ce522`), 340
commits ahead of the v1.1/v2.0 fork point. **It is now the single pin for both the GEMM and the
attention kernels**, replacing the v1.1 / v2.0 split.

- **Carried forward, unchanged:** the in-tree hooks for the out-of-tree plugins
  (`TRITON_FORCE_MFMA_AGPR`, `LLVM_PASS_PLUGIN_KEEP_TARGET_MACHINE`) and `gl.warp_predicate`.
  Both cherry-picked onto upstream `main` with no conflicts.

- **LLVM pin: `850a2b1b` → `b010a18d`.** The out-of-tree LLIR-scheduler plugin is ABI-locked to
  the LLVM pin and **has been rebuilt**; `plugins/llir_scheduler/libLlirSched.so` is replaced in
  this change. The v2.0 `.so` **segfaults** against this pin. The plugin source is unchanged.

- **Dropped: the v2.0 warp-pipeline barrier commit** (always-LOCAL cluster barriers,
  wrap-around barrier at the loop top, hard LDS drain). `ConvertWarpPipeline.cpp` is pristine
  upstream at this pin; re-landing that work on top of the current upstream code is follow-up
  work.

- **Known cost of that drop, attention only.** MI355X, rocprofv3 prepared launch, n=3,
  `B=32 HQ=8 S=8192 D=128 bf16`: `fmha_v3` 1249.9 → 1200.1 (**−4.0%**), `fmha_v4`
  1325.2 → 1279.0 (**−3.5%**). **GEMM is unaffected**: `intra_wave/a16w16` v9 at K=8192 fp16
  measures 1349.7 vs 1349.4 on the old pin.

- **Verified on this pin.** Both attention kernels produce bit-identical results across five
  runs and match the old pin's error exactly (7.84e-04 / 9.99e-04); all three `inter_wave` GEMM
  kernels (a16w16 fp16+bf16, a8w8, a4w4) pass every shape; `intra_wave/a16w16` v9 passes with
  the full `llir + force-agpr + amdgcnas` stack. `RewriteMFMAFormStage` was already present in
  the previous LLVM pin, so `force-agpr` is still required.

> [!IMPORTANT]
> **The performance numbers in this repository have not been re-measured on `v2.1`.** They are
> the v1.1 (GEMM) and v2.0 (attention) figures, quoted with the tag they were taken on. A
> follow-up change re-measures everything on this pin using the prepared-launch mechanism added
> in #50.

## 2026-07-29 — New Triton tag `gfx950-tutorial-v2.0` (Gluon `warp_predicate`, warp-pipeline barriers)

[`gfx950-tutorial-v2.0`](https://github.com/triton-lang/triton/releases/tag/gfx950-tutorial-v2.0)
is `gfx950-tutorial-v1.1` plus two commits. **It is the pin for the attention kernels only** —
the GEMM kernels stay on `v1.1`, and their recorded numbers stay as measured there until they
are re-measured on `v2.0`.

- **`gl.warp_predicate`** — a per-wave masked-skip region lowering to `s_and_saveexec` +
  `s_cbranch_execz`, with no cross-wave reduction and no barrier. `kernels/attention/fmha_v4.py`
  does not compile without it: it is what lets a wavefront skip the accumulator rescale when
  none of its own rows advanced their running max.
- **warp-pipeline barriers** — always emit LOCAL cluster barriers rather than the minimal set,
  place the loop-carried wrap-around barrier at the top of the loop body, and force a hard LDS
  drain there with `amdgpu.memory_counter_wait(ds = 0)`. Together these keep `s_waitcnt lgkmcnt`
  out of the MFMA stages.

- **LLVM pin unchanged (`850a2b1b`).** Both tags carry the same LLVM, so the out-of-tree
  LLIR-scheduler plugin (`plugins/llir_scheduler/libLlirSched.so`) is **not** rebuilt, and the
  one `.so` works against either tag. This is the first re-pin where that holds.
- **The barrier change fires for every warp-pipeline kernel**, not just attention, so it was
  checked against `v1.1` before tagging: all four `inter_wave` GEMM kernels (a16w16 fp16/bf16,
  a8w8, a4w4) pass their correctness checks on both tags.

## 2026-07-29 — Flash Attention forward kernels (`kernels/attention/`)

Adds the first non-GEMM section of the tutorial: `fmha_v3` (eager softmax rescale) and `fmha_v4`
(lazy rescale), two Gluon flash-attention forward kernels sharing one 8-wave warp-pipeline
architecture. They extend the `inter_wave` design to a kernel with a **third** category of
instruction competing for the SIMD — the softmax's vector math — which the README works
through as an MFMA ↔ VALU **co-execution** budget.

- **llirSched gains a second scheduling model.** Regions mixing `mfma` with memory keep the
  existing throughput interleave; regions mixing `mfma` with VALU are instead *declared* with
  `sched_group_barrier` and built by AMDGPU's IGroupLP, with a separate algorithm for regions
  whose VALU demand exceeds the available MFMA shadow. Region classification picks between
  them, so the GEMM kernels are unaffected — their assembly is unchanged.
- **`amdgcnas` is not used by these kernels.**
- **Two FA-specific scripts**: `scripts/fa_kernel_time.py` and `scripts/fly_kernel_time.py`
  (times ROCm/FlyDSL under our protocol for a like-for-like comparison).

> [!IMPORTANT]
> These kernels need `gfx950-tutorial-v2.0` — `fmha_v4` does not compile without
> `gl.warp_predicate`. See the re-pin entry above.

## 2026-07-14 — Re-pin to `gfx950-tutorial-v1.1` (upstream merge of the warp-pipeline barrier PR)

The pinned Triton commit moves from `gfx950-tutorial-v1.0` to `gfx950-tutorial-v1.1`.
`v1.1` rebases the tutorial's out-of-tree-plugin support onto current upstream
`triton-lang/triton` `main`, which now carries the merged warp-pipeline barrier work
([#10840](https://github.com/triton-lang/triton/pull/10840)): `ConvertWarpPipeline`
**always** emits a `sched.barrier` (`SchedGroupMask::non_mem_non_sideeffect`) after every
top-level memory op in each warp-pipeline stage — no opt-in flag. The tutorial's local
`fence_loads` / `keep_order` commits are dropped (superseded by the merge).

- **LLVM pin: `62b7cf96` → `850a2b1b`.** The out-of-tree LLIR-scheduler plugin
  (`plugins/llir_scheduler/libLlirSched.so`) is ABI-locked to the LLVM and has been
  **rebuilt** against `850a2b1b`.
- **`inter_wave` a4w4 v1/v2 drop the `fence_loads=True` kwarg** — the barrier is now
  unconditional, so the kwarg is a no-op and is removed.

Perf is preserved by the re-pin (MI355X, rocprof):

- **intra_wave** (`llir+force-agpr+amdgcnas`): a16w16 v9 1418 / 98.6%, a8w8 3231 / 99.5%,
  a4w4 v0 4901 / 81.2%, v1 5180 / 93.9% — matches `v1.0` within noise.
- **inter_wave**: a16w16 1440 / 99.8%, a8w8 2868 / 99.7%, a4w4 v1 4931 / 79.5%,
  v2 4798 / 98.9% — matches. **a4w4 v0 improves 57% → 66% MFMA** (4276 TFLOPS): v0 never
  used the flag, so the now-always-on barrier applies to it too.

## 2026-07-13 — 8-wave warp-pipeline (`inter_wave`) GEMM kernels + `gemm/` reorganization

Adds an **8-wave warp-pipeline** variant of each GEMM — a second scheduling model
alongside the 4-wave `llir + force-agpr + amdgcnas` kernels — and reorganizes
`kernels/gemm/` around the two models.

**The 8-wave kernels** (`inter_wave/a16w16` FP16/BF16, `inter_wave/a8w8` BF8,
`inter_wave/a4w4` MXFP4) launch **8 warps/CTA (2 waves/SIMD)** and schedule the hot
loop at the **wave level** with `warp_pipeline_stage`: the two resident waves per SIMD
are kept out of phase (a ping-pong) so one issues MFMAs while the other issues loads,
then they swap. They run with **no AGPRs** (`amdgpu-agpr-alloc=0,0` via `llvm_fn_attrs`)
and need **no plugins and no env vars** — they build against stock `gfx950-tutorial-v1.0`
(the `a4w4` v1/v2 kernels additionally need a Triton built with warp-pipeline
`fence_loads`, upstream PR #10840). The theory is in
[`docs/warp_pipelining.md`](docs/warp_pipelining.md); the warp-pipeline schedule
and `docs/warp_pipelining.md` are adapted, with permission, from the write-up by
**Jungwook Park**, who designed the Triton AMD `WarpPipeliner` / `ConvertWarpPipeline`
passes.

Performance (MI355X, 4096×4096):

- **FP16** — the 8-wave kernel edges the 4-wave `v9` (~1442 vs 1421 TFLOPS @ K=8192,
  ~99.8% loop MFMA).
- **BF8 / MXFP4** — the tuned 4-wave stack still leads on TFLOPS, but the 8-wave reaches
  comparable MFMA occupancy at roughly **half the VGPRs** (no-AGPR: 242–256 vs ~488).

**Reorganization** (no behavior change to the existing 4-wave kernels):

- `kernels/gemm/{a16w16,a8w8,a4w4}` moved under `kernels/gemm/intra_wave/`; the 8-wave
  kernels live under `kernels/gemm/inter_wave/`.
- `gemm/README` is split into a family overview + per-route READMEs
  (`intra_wave/README`, `inter_wave/README`) and reframed around *where scheduling
  intelligence lives*, with a 4-wave-vs-8-wave bar chart.
- The XCD-aware `get_pids` helper is shared from `kernels/gemm/utils/common.py`
  (used by both routes) instead of being duplicated per kernel.
- 8-wave perf collection is a single `scripts/collect_perf.py --kernel {a16w16,a8w8,a4w4}`
  (the per-dir `collect_perf.py` copies are gone); an `inter_wave/` kernel dir is now just
  `{matmul_kernel, README, bench.py}`, matching `intra_wave/`.

No Triton pin change — the 4-wave kernels keep the `gfx950-tutorial-v1.0` toolchain.

## 2026-07-10 — LLIR scheduler is now the `sched.barrier` variant

The v1.0 out-of-tree LLIR-scheduler plugin is the **`sched.barrier` variant**: it
pins the MFMA↔memory interleave with `llvm.amdgcn.sched.barrier(0)` after each
memory anchor, instead of the earlier in-tree scheduler that disabled LLVM's
`misched` / `post-misched`. It schedules the hot loop differently, so some measured
numbers on the pinned build differ from the earlier in-tree results:

- **Higher in-loop MFMA efficiency** at a slightly lower clock. E.g. a16w16
  `v5 + llirSched`: ~74% → ~80% MFMA efficiency, TFLOPS roughly flat.
- **v6 (loop-unroll) no longer hits the 512-VGPR spill cliff.** The old in-tree
  scheduler spilled ~104 VGPRs on v6 (~19% MFMA efficiency, ~344 TFLOPS); the
  `sched.barrier` variant keeps v6 at 508 VGPRs / ~4 spills / ~88% MFMA efficiency
  / ~1177 TFLOPS. The v6 README §4 is rewritten to this current behavior.

Per-kernel performance tables are being refreshed against the pinned v1.0 build.

## 2026-07-09 — Re-pin to `gfx950-tutorial-v1.0` (out-of-tree scheduler + amdgcnas plugins)

The pinned Triton commit moves from `gfx950-tutorial-v0.3` to
`gfx950-tutorial-v1.0`. Unlike the earlier maintenance re-pins, this one changes
*where* the tutorial's compiler passes live: `v1.0` **removes** the in-tree LLIR
scheduler and the `amdgcnas` post-assembly tool from Triton, and the tutorial now
ships them as out-of-tree plugins in `plugins/`:

The three components each have their own enable knob and their own cumulative
`run_perf_table.py` config (`base` / `llir` / `llir+force-agpr` /
`llir+force-agpr+amdgcnas`):

- **llirSched** → `plugins/llir_scheduler/libLlirSched.so`, an LLVM pass plugin
  loaded via `LLVM_PASS_PLUGIN_PATH` (+ `LLVM_PASS_PLUGIN_KEEP_TARGET_MACHINE=1`).
  Replaces the old `TRITON_ENABLE_LLIR_SCHED=1` env var.
- **force-agpr** → the RA hints, now a single env var `TRITON_FORCE_MFMA_AGPR=1`:
  the kernels set `llvm_fn_attrs="amdgpu-agpr-alloc=256"` (reserve AGPRs) and
  `llvm.cc` sets `amdgpu-mfma-vgpr-form=0` (AGPR-form MFMA). Replaces the earlier
  split `TRITON_LLVM_FN_ATTRS` / `TRITON_ENABLE_AMDGPU_RA_HINTS`.
- **amdgcnas** → now *only* the post-assembly peephole, a pure-Python
  `amdgcn`-stage hook (`TRITON_AMDGCNAS_PLUGIN=1`), reduced to the LICM /
  save-restore / loop-scheduling passes. Replaces `TRITON_ENABLE_AMDGCN_AS=1`.

Triton must be built with `TRITON_EXT_ENABLED=1` for the scheduler plugin to
resolve LLVM symbols. `v1.0` shares `v0.3`'s upstream base (`63a5e1f0e`) and LLVM
pin (`62b7cf96`), so the prebuilt `.so` and all numbers carry over: the plugin
path reproduces the in-tree scheduler's assembly, and the TFLOPS / MFMA-efficiency
numbers and IR/assembly dumps are unchanged within run-to-run noise. Both
`run_perf_table.py` and `run_counter_collection.py` now drive the plugins;
`v0.1`–`v0.3` remain immutable and still reproduce their original numbers.

## 2026-07-08 — Re-pin to `gfx950-tutorial-v0.3` (rebase onto upstream main)

The pinned Triton commit moved from `gfx950-tutorial-v0.2` to
`gfx950-tutorial-v0.3`. `v0.3` carries the **identical** tutorial commit — the
LLIR scheduler, `amdgcnas`, and the RA-hints split — and rebases it onto a newer
`triton-lang/triton` `main` (base `63a5e1f0e`, "[AMD][gfx1250] Enable local
prefetch schedule in pipeliner"). The `gfx950-tutorial` development branch was
force-moved to the rebased commit; `v0.1` and `v0.2` remain immutable and still
reproduce their original numbers.

This is a maintenance re-pin to keep the toolchain building against current
upstream — there is **no kernel change and no perf change**. All TFLOPS and MFMA
efficiency numbers, the v0–v9 progression chart, and the IR/assembly dumps are
unchanged from `v0.2` (within run-to-run noise); only the pinned tag referenced
in the docs (`SUPPORT.md`, `docs/regenerating_ir_dumps.md`, the `kernels/gemm`
READMEs, and the collection scripts) advances to `v0.3`.

## 2026-06-15 — MXFP4 (a4w4): add `v1_sliceMN`, version the directory

The `a4w4/` directory is now versioned like `a16w16/`: the original kernel
becomes `v0_sliceN`, and a new `v1_sliceMN` is added (both kept as a
progression; `bench.py --version` and `run_perf_table.py --versions` select
between them).

`v1_sliceMN` makes two changes over `v0_sliceN`:
- **Async scale pipeline.** Scales stream straight into LDS via
  `buffer_load_to_lds` alongside the input tiles, replacing v0's
  `buffer_load → local_store → local_load` round-trip — no `ds_write`, so the
  LLIR scheduler no longer has to reason about it in the hot loop.
- **M+N slicing.** A is sliced along M and B along N into a 2×2 grid of
  128×128 accumulator quadrants (the `a16w16/v8_sliceMN` pattern), for a more
  balanced buffer-load distribution at large K.

Measured on MI355 at 4096×4096×32768 with `llirSched + amdgcnas`, `v1_sliceMN`
reaches **5387 TFLOPS / 94.5% MFMA efficiency**, up from `v0_sliceN`'s
5265 / 91.6%. The MXFP4 headline in `kernels/gemm/README.md` now reports the
v1 number. No Triton pin change — both kernels use the existing
`gfx950-tutorial-v0.2` toolchain.

## 2026-06-01 — Re-pin to `gfx950-tutorial-v0.2` (rebase onto upstream main)

The pinned Triton commit moved from `gfx950-tutorial-v0.1` to
`gfx950-tutorial-v0.2`. `v0.2` rebases the `gfx950-tutorial` branch (the LLIR
scheduler, `amdgcnas`, and RA hints) onto a current `triton-lang/triton` `main`,
and all perf numbers, the v0–v9 chart, and the IR/assembly dumps in this repo
were refreshed against it. `v0.1` remains immutable and still reproduces the old
numbers.

**MXFP4 MFMA efficiency: 92.41% → ~90%.** Between the two pins, upstream
[triton #10383](https://github.com/triton-lang/triton/pull/10383) migrated
workgroup memory barriers from a bare `s.barrier` to the MMRA-annotated triple
`fence release ; s.barrier ; fence acquire` (the backend-recommended form). The
LLIR scheduler is fence-unaware: it relocates the `s.barrier` and the MFMAs but
not the fences, so the release fence drifts up next to the producing LDS store
and the backend drains LDS (`s_waitcnt lgkmcnt(0)`) *before* the MFMA run
instead of at the barrier, exposing LDS latency the old schedule hid. End-to-end
TFLOPS is essentially unchanged (5255 → 5253); MFMA efficiency drops ~7pp.

The LLIR scheduler now re-glues each barrier's `release`/`acquire` fences back
to the `s.barrier` (`release ; barrier ; acquire`), recovering most of the loss
(85% → ~90%). A residual ~1–2pp vs `v0.1` remains (a single-MFMA spacing
decision at two barriers plus register-allocation drift); it is not a
fence/waitcnt-placement issue. FP16 and BF8 are unchanged within noise (BF8
reaches 99.98% MFMA efficiency at `v0.2`).

Separately, `v0.2` decouples the LLVM machine-scheduler disable from the
`TRITON_ENABLE_LLIR_SCHED` env var: misched is now disabled only when the LLIR
scheduler actually scheduled a kernel (and the option is restored per-compile),
so misched stays enabled when the pass is off or bails out.

## 2026-04-09 — Removed `load_shared_relaxed` in favor of `smem.load()`

All call sites of the form
```python
gl.amd.cdna4.async_copy.load_shared_relaxed(smem, layout)
```
have been replaced with the standard
```python
smem.load(layout)
```

`load_shared_relaxed` existed to inject a no-alias annotation between an LDS
load and any in-flight `buffer_load_to_lds` async copies, so the LLVM backend
wouldn't insert overly conservative `vmcnt` waits. As of OAI-triton commit
[`d78665bc2b`](https://github.com/ROCm/triton/commit/d78665bc2b) on the
`gfx950-tutorial` branch (the asyncMarker / `wait_asyncmark` rework), the
no-alias relationship is now derived automatically from the dependency chain
`async_copy` → `commit_group` → `wait_group` → `local_load`. The relaxed
variant is no longer needed — the standard `smem.load()` lowers to identical
assembly.

Affected: all kernels that use `async_copy` (`a16w16/v2`–`v8`, `a8w8`, `a4w4`).
Requires OAI-triton commit `d78665bc2b` or later.
