# Benchmarking the tutorial's kernels

The GEMM and attention kernels of this tutorial are **power-bound** on MI355X: under sustained
load the socket sits at its power limit and the power-management firmware sets the GFX clock.
How fast a kernel runs therefore depends on how it is measured: the gaps between dispatches, the
cache state, the time since the load started, the input data and anything else running alongside
change the power state, and with it the kernel's speed. The same GEMM read anywhere from about
1,340 to 1,540 TFLOPS on one MI355X depending only on how it was launched.

Every `bench.py` measures time the same way, with
[`scripts/graph_timer.py`](../scripts/graph_timer.py). This page lists the rules it follows, what
each one avoids, how a result shows that it was followed, and how the clock is read from the
firmware.

## 1. Running a benchmark

```bash
cd kernels/gemm/intra_wave/a16w16
TRITON_AMDGCNAS_PLUGIN=1 python bench.py --version 9 --K 8192 --dtype fp16   # 0.25 s warm-up + 1 s window
```

```
[v9_beyond_hotloop 4096x4096x8192 fp16] 185.43 us/dispatch, 1482.4 TFLOPS (84.5% of peak at the measured clock)
    clock 1674 MHz (XCDs 1606-1709), 1400 W, busy 100%, power-limited 100% of the window
    segments 184.84-185.72 us, drift -0.14%; 248 replays x 88 dispatches in 4.05 s after 1 s warm-up (quick)
    8 sets x 160 MiB (randn); GPU 0000:xx:00.0 s/n ...
    checks: all 10 passed
RESULT {...}
```

The `RESULT` line is the full result as JSON (`--result-json FILE` appends it to a file): the time
per dispatch, TFLOPS, the per-XCD clock, power, every segment, the sets, the fill, the GPU, its
power cap and clock settings, the software versions and the checks. Options shared by every
`bench.py`: `--warmup-s`, `--window-s` and `--sets` (change the warm-up, the window or the set
count, for experiments; the checks flag a warm-up shorter than the rule's), `--rocprof` (profiler
mode, §2 rule 6) and `--timeline` (below).

**Timeline mode** is the raw data behind the number. The result above is one mean over a window
that starts after the warm-up; `--timeline` shows the whole run instead. It replays the same graph
over the same sets from an idle GPU for about 2 s, with no CUDA event and nothing timed, and
[`scripts/run_timeline.py`](../scripts/run_timeline.py) runs it under `rocprofv3 --kernel-trace`
and plots every dispatch's time against the time since the run's first dispatch:

```bash
python scripts/run_timeline.py run --cwd kernels/gemm/intra_wave/a16w16 --name a16w16_v9 \
    -- python bench.py --version 9 --K 8192 --dtype fp16
python scripts/run_timeline.py plot timeline/*.csv -o timeline/all.png   # several runs, one plot
```

The plot shows the states of §4 as they happen: the first dispatches at the idle clock, the
start-up dip, the recovery and the settled level, and how much single dispatches scatter around
it. Its times come from the kernel trace, with a profiler attached, so the number to report is
still the timed run's.

## 2. The rules

| # | Rule | What the harness does | What it avoids | Check in the result |
|---|---|---|---|---|
| 1 | Cold data, without a flush kernel | Rotating sets: dispatch `i` uses set `i % n`. A set is every tensor the kernel touches, outputs and scales included. `n = max(8, ceil(256 MiB / set) + 2)`; the count is cut toward the cold minimum if the sets would take more than half of the free memory | A warm cache flatters the kernel. A cache-clearing kernel between dispatches is an extra dispatch and an idle gap that change the power state | `cold sets`, `at least 8 sets`, `outputs in the sets` |
| 2 | Back to back, by graph replay | Dispatches are captured in one CUDA graph of about 20 ms (at least 4 ms) and replayed with two replays queued | Host launch cost and idle gaps between dispatches, which change the power state (and with it the kernel's speed, in either direction) | `graph of at least 4 ms`, `GPU busy through the window` |
| 3 | No dirty lines left from setup | One 256 MiB read just before timing | The write-back of what initializing the buffers left in the cache, charged to the first timed dispatches | (always done) |
| 4 | Past the start-up transient | Replays run for a 0.25 s warm-up, then for a 1 s measurement window | The start-up dip and the slower steps some kernels take in their first 0.25 s (§4). A kernel seldom runs back to back for more than a second in a real workload, so the board's slow warming over minutes is not part of the number | `warm-up before the window`; `drift_pct` |
| 5 | One event pair around the measured region | Time per dispatch = window time / dispatches in the window (a mean). A few more events split the window into ~0.1 s segments, only to report spread and drift | Events around every dispatch, each a command the GPU executes, that add GPU time and gaps | `segment_us` |
| 6 | Nothing else in the timed run | No profiler, no `AMD_SERIALIZE_KERNEL`, no locked clock or lowered power cap. Profilers run separately (`--rocprof`), on dispatches past a warm-up | A profiler or serialization changes the gaps; a locked clock measures cycles, not the time at the power limit | `no profiler attached`, `no serialization`, `clock and power not locked` |
| 7 | The clock it ran at | Per-XCD effective GFX clock, power, busy and power-limiter time over the window, from the firmware metrics table (§3). TFLOPS is also given as a percentage of the peak **at that clock** | A roofline at the boost clock: these kernels run 25-36% below it | `clock measured` |
| 8 | The conditions | Every result records the input fill, the set count and size, the GPU (PCI address, serial number), its power cap and clock settings, the warm-up and window, and the software versions | Numbers that cannot be compared, e.g. across GPUs of the same model, which differ by several percent | (recorded) |

Two more choices follow the same reasoning:

* **Input data.** A power-bound kernel's speed depends on how many bits toggle in its datapath:
  zeros ran 23% faster than `randn` and uniform `[0, 1)` 3-5% faster (§5.6). Every GEMM draws
  `randn`: fp16/bf16 as is, fp8 cast to e5m2, and MXFP4 quantized the OCP MX way (one e8m0 scale
  per 32 values, e2m1 rounded to nearest even;
  [`kernels/gemm/utils/mxfp4_inputs.py`](../kernels/gemm/utils/mxfp4_inputs.py)). The fill is
  part of every result.
* **No instruction-cache flush.** A flush only makes the code come from L2 again, while in a model
  the surrounding kernels usually evict it further, and it is one more kernel between dispatches.
  These kernels are small loops, so their code is not a factor.

The "% of peak at the measured clock" uses the dense MFMA rate per CU per clock: on gfx950
4,096 FLOPs for fp16/bf16, 8,192 for fp8 and 16,384 for MXFP4 (256 CUs at 2.4 GHz give the
MI355X's 2.5, 5.0 and 10.1 PFLOPS); on gfx942 2,048 and 4,096. The clock is the mean of the XCD
clocks.

## 3. Reading the clock from the firmware metrics table

The power-management firmware (PMFW) keeps a metrics table that the amdgpu driver exposes, without
root, as `/sys/bus/pci/devices/<bdf>/pm_metrics`. Every field and unit follows from the
open-source Linux driver:

* The file is `struct amdgpu_pm_metrics`: a 16-byte `struct amdgpu_pmmetrics_header`
  (`structure_size`, `pad`, `mp1_ip_discovery_version`, `pmfw_version`, `pmmetrics_version`)
  followed by the firmware's table
  ([`drivers/gpu/drm/amd/include/kgd_pp_interface.h`](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/include/kgd_pp_interface.h)).
* On MI350/MI355X (MP1 13.0.12) the table is `MetricsTable_t` in
  [`drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_12_pmfw.h`](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_12_pmfw.h);
  `pmmetrics_version` is its `SMU_METRICS_TABLE_VERSION`.
* The units are those
  [`smu_v13_0_12_ppt.c`](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/smu13/smu_v13_0_12_ppt.c)
  uses when it converts the table: energy in 2^-16 J, `Timestamp` in 10 ns, busy and clock
  accumulators in Q10 (x 1024). The driver reads a fresh table from the firmware on every read of
  the file (about 70 us).

The firmware updates the table once per millisecond. `AccumulationCounter` counts those ticks,
and the `...Acc` fields are running totals that it adds to on every tick, so two reads give exact
averages over the time between them. `graph_timer.PmMetrics` reads the table when the window's
first replay starts and when its last replay ends:

| Field | Offset (versions 0x14, 0x15) | Window average |
|---|---|---|
| `AccumulationCounter` (uint64) | 0 | ticks = difference |
| `Timestamp` (uint64, 10 ns) | 52 | seconds = difference x 1e-8 |
| `SocketEnergyAcc` (uint64, 2^-16 J) | 60 | power = difference x 2^-16 / seconds |
| `GfxclkFrequencyAcc[8]` (uint64, MHz x 1024 per tick) | 168 | clock of XCD i = difference / ticks / 1024 |
| `SocketGfxBusyAcc` (uint64, % x 1024 per tick) | 384 | busy % = difference / 1024 / ticks |
| `PptResidencyAcc` (uint32, ticks) | 448 | power-limited % = 100 x difference / ticks |

The offsets of another table version come from the header itself:

```c
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "smu_v13_0_12_pmfw.h"   /* from the driver source */
int main(void) {
  printf("%zu %zu\n", offsetof(MetricsTable_t, GfxclkFrequencyAcc), sizeof(MetricsTable_t));
}
```

`GfxclkFrequencyAcc` is the **effective** clock, the one the kernel's cycles run at: on MI355X it
matched each XCD's `GRBM_COUNT` counter rate (read with rocprofiler-sdk device counting) to
0.1 MHz, under load and at idle. It is not the power limiter's target
(`GfxclkFrequencyLimit`): under load the effective clock sat 8-24% below it. The "current" fields of the same
table (`SocketPower`, `GfxclkFrequency`), which `amd-smi` reports, are filtered with a ~100 ms
time constant and read at one instant; the accumulators need no filtering.

## 4. The states a power-bound kernel goes through

Measured on MI355X (1400 W limit) with a16w16 v9, 4096x4096x8192 fp16, unless noted:

| After the load starts | What happens | Kernel time |
|---|---|---|
| 0 to ~2 ms | the GPU is still at its idle point (2.4 GHz, 0.88 V) | within a few percent of settled |
| ~2 to ~20 ms | the power limiter cuts the clock target within 2 ms, the clock dips to ~1.3 GHz | up to 30-70% slower, depending on the kernel |
| 20 to 50 ms | recovery | within 1-2% |
| 50 to ~250 ms | most kernels are settled; a few still run fast and then step to their settled level: the tuned attention kernels by 6-8% until ~0.2 s, the inter-wave a4w4 v2 GEMM by 3-5% until ~0.25 s (cause not known) | **not measured: the warm-up** |
| 0.25 to 1.25 s | settled: power at the limit | **the measurement window**: within 0.6% of the level at 1.5-2 s for every published kernel |
| 1 to 60 s | the board warms; the clock gives up ~1% | 1.2-1.4% slower at this shape (none at K=4096) |

The window starts at 0.25 s because that is where the last of these steps ends: a window from
50 ms would have read the tuned attention kernels 6% fast. It lasts 1 s because a kernel seldom
runs back to back for longer than that in a real workload, so the minutes-long warming of the
board is left out.

Idle time also matters: gaps of a few milliseconds between dispatches return the GPU to its idle
point, and every burst then replays the start of this table. Timeline mode (§1) draws the first
2 s of this table for any kernel.

## 5. What the earlier timing paths measured

Before these rules the repository timed kernels two ways: `bench.py` called
`triton.testing.do_bench`, and the published tables came from `bench.py --rocprof` under
`rocprofv3 --kernel-trace` with `AMD_SERIALIZE_KERNEL=3`, the mean of the last 100 of 1000
dispatches (`run_perf_table.py --rocprof`, and `fa_kernel_time.py` for attention). The same
kernel on one MI355X, a16w16 v9 `llir+amdgcnas` at 4096x4096x8192 fp16, three runs of each
method, the methods taken in turn:

| Method | us per dispatch | TFLOPS | vs these rules | the three runs (us) |
|---|---|---|---|---|
| These rules: graph replay, 0.25 s warm-up, 1 s window | 183.0 | 1502 | | 182.8, 183.4, 182.9 |
| `bench.py`'s `do_bench` | 201.3 | 1366 | -9.1% | 201.1, 197.7, 205.1 |
| The published tables' path (`run_perf_table.py --rocprof`) | 176.9 | 1554 | +3.5% | 176.9, 176.9, 176.8 |

One reads the kernel 9.1% slow, the other 3.5% fast, for the reasons in §5.1 and §5.3.
Earlier measurements on two other MI355X GPUs of the node (A and B), `llir` build, against
back-to-back graph replay at the settled level, cover more paths (TFLOPS, higher is faster):

| Path | GPU A | GPU B |
|---|---|---|
| Graph replay, back to back, settled (reference) | 1478 | 1491 |
| `bench.py` default: `triton.testing.do_bench` | 1394 | 1359 |
| `do_bench` called a second time in the same process | 1405-1412 | 1444-1449 |
| `triton.testing.do_bench_cudagraph` | 1466-1470 | 1509-1519 |
| `AMD_SERIALIZE_KERNEL=3` from a tight launch loop (17-26 us gaps), last 100 of 1000 | 1451 | 1468 |
| the same through the prepared launcher (`--prepared`) | 1454 | 1501 |
| not serialized, last 100 of 1000 (`collect_perf.py`) | 1480 | 1489 |

### 5.1 `triton.testing.do_bench`

`do_bench(fn, warmup=25, rep=100)` times 5 runs to estimate the kernel time, then converts the
25 ms warm-up and 100 ms measurement into run counts. Three things go wrong for these kernels:

* **The estimate.** On the first call in a process, the 5-run estimate includes a one-time ~8 ms
  host stall (the first launch of its cache-flush kernel happens after the start event), so it is
  6-8x too high: the "25 ms" warm-up becomes ~13 runs (~3 ms) and the measurement ~55-75 runs,
  about 6 to 28 ms after the load starts, inside the start-up dip (1590-1616 MHz in the runs of
  the table above). A second call in the same process gets the estimate right.
* **The flush.** Before every timed run it zero-fills a 256 MiB buffer (~40 us). The kernel that
  follows needs 4-6% more clock cycles, and runs ~3% slower (191.7 vs 185.7 us) although its
  clock is higher (1849 vs 1661 MHz); the zero-fill's dirty lines being written back is the likely
  cause.
* **The events.** Each timed run is bracketed by its own event pair, which also holds the ~5.6 us
  between the flush kernel's end and the GEMM's start: 2.7% at 190 us, **25% at a 20 us kernel**
  (K=512: 698-714 TFLOPS against 753 back to back).

### 5.2 `triton.testing.do_bench_cudagraph`

It captures `rep / estimate` calls (20 ms) in one graph, replays it 10 times and returns the mean
per call. There is no warm-up beyond the 5-call estimate, so the first replay contains the
start-up dip (196-203 us vs 181-188 us), and there is no rotation, so inputs that fit in the
256 MiB cache stay warm (here 2% fast on GPU B).

### 5.3 `AMD_SERIALIZE_KERNEL=3`

It makes the runtime wait for each dispatch to finish before it launches the next, so the GPU sits
idle for the host's launch time before every dispatch, and how long that is depends on the host
and the launch path. In the published tables' path (`bench.py --rocprof`, a Python launch per
dispatch, under `rocprofv3`) the gap for a16w16 v9 was ~25 us with the `base` and `llir` builds
(GPU busy 88-89% of the time) and ~137 us with `llir+amdgcnas`: the amdgcnas plugin's hook, which
Triton calls on every launch, re-reads and hashes the plugin's source files (~0.14 ms). At 137 us
the GPU was busy 56% of the time, drew ~1025 W against its 1400 W limit, never reached the power
limiter, and ran at ~2070 MHz instead of ~1640 MHz back to back. With either gap the kernel read
fast: 3.5% (`llir+amdgcnas`), 4.2% (`llir`) and 5.7% (`base`) above the new method. A serialized
per-dispatch time is the time in a different power state, by an amount nobody controls.

### 5.4 "The last 100 of 1000 dispatches"

Serialized, the 1000 dispatches never bring the GPU to its power limit, so their last 100 are not
the back-to-back state at all. Without serialization (`collect_perf.py` before these rules),
1000 dispatches of 190 us end 0.2 s after the start, before the step that some kernels take at
~0.2 s (§4).

### 5.5 Caches and outputs

* One set of buffers instead of enough to be cold: the intra-wave a8w8 kernel at
  4096x4096x8192 read 5% faster (88.3 vs 93.0 us); a skinny, memory-bound GEMM gains far more.
* The earlier rule rotated only the inputs. The intra-wave a8w8 and a4w4 `matmul()` allocated
  their output on every call, and inside a CUDA graph every dispatch then writes the same buffer:
  1.4% faster (91.7 vs 93.0 us) for a8w8. The output is now part of each set, and the
  `outputs in the sets` check fails for any launch that allocates while the graph is captured.

### 5.6 Input data

Back to back, the same v9 kernel took 186.0 / 184.4 us (GPU A / B) with `randn` inputs,
175.3 / 178.2 us with `rand` (uniform in [0, 1): 3-5% faster) and 151.5 / 151.2 us with zeros
(23% faster).

### 5.7 MFMA efficiency from ATT

> [!NOTE]
> **`rocprofv3 --att` serializes the traced dispatch, so the trace is not the kernel running back
> to back.** "This service serializes all traced kernels, and optionally all non-traced kernels"
> ([rocprofiler-sdk thread trace API](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/api-reference/rocprofiler-sdk_api/modules/thread_trace.html);
> `att-serialize-all` in
> [Using thread trace](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-thread-trace.html)
> extends it to the untraced ones). A traced dispatch starts after the queue has drained and is
> followed by an idle gap while the trace is read out, so on a power-bound kernel the GFX clock
> during it is higher than back to back, and its time is not the kernel's time under load. For a
> compute-bound kernel whose question is the instruction schedule, read in cycles (MFMA
> efficiency, cycles per loop iteration, where the stalls are), the difference can be ignored:
> the schedule does not change with the clock. That is all ATT is used for here; the time
> always comes from the timing run.

The perf-table scripts used to trace dispatch 15: a `do_bench` warm-up run 2.8 ms after the load
started, in the dip (210-223 us against ~190 us later). They also took the TFLOPS column
from the `do_bench` run inside the ATT-profiled process (1283 TFLOPS against 1394 without the
profiler). Now the TFLOPS come from a separate timing run, and the trace is taken inside the new
method itself: the same `bench.py` timed run (graph replay, rotating sets, 0.25 s warm-up, 1 s
window) runs under `rocprofv3 --att`, and the ATT config names the dispatch in the middle of the
window (`graph_timer.att_dispatch`). Dispatch 15 ran at 1.1-1.3 GHz, because the power the load
draws in its first 2 ms makes the firmware cut the clock limit to ~1.4 GHz. In the window it runs
at ~1.65 GHz, and that matters for the cycle counts: memory latency is fixed in nanoseconds (the
memory and fabric clocks have one level each), so at the higher clock more of it shows up as
stall cycles. For a16w16 v9 the in-loop MFMA efficiency is ~98% at dispatch 15 and 93.5-95% in the
window, with inputs read from memory; with inputs that stay in the 256 MiB cache it stays ~98% at
any clock.

The trace is taken on XCD 0. The XCDs run at slightly different clocks, so a trace on another XCD
can give a slightly different efficiency.

### 5.8 The GPU

GPUs of one model differ: two MI355X of one node by 1% back to back and by up to 3% under
`do_bench`, and the eight GPUs of one node by 7.7% under `do_bench`. Compare kernels on one GPU,
alternating the two sides, and quote numbers with the GPU they came from.

## 6. Scripts

* `bench.py` (every kernel directory): correctness check, then the timing above.
  `--rocprof` is the profiler mode: no timing, `--warmup-dispatches` + `--iters` dispatches back
  to back over the same rotating sets, for `rocprofv3 --pmc` or `--kernel-trace`. The scripts
  take a thread trace in the timed run itself (§5.7).
* [`scripts/run_perf_table.py`](../scripts/run_perf_table.py) and
  [`scripts/collect_perf.py`](../scripts/collect_perf.py): TFLOPS from a timing run, MFMA
  efficiency from ATT on a dispatch in the middle of the same timed run's window, VGPRs and
  spills, per config. `--rocprof` adds a second
  timing run under `rocprofv3 --kernel-trace` (no serialization) whose mean kernel duration over
  the window cross-checks the event time (they agreed within 0.1% for v9 and FA). Each run compiles
  into a private Triton cache; the user's cache is never deleted.
* [`scripts/run_timeline.py`](../scripts/run_timeline.py): timeline mode (§1). `run` wraps one
  `bench.py --timeline` in `rocprofv3 --kernel-trace` and writes each dispatch's start, duration
  and gap to the previous one as CSV, with a plot; `plot` puts several runs on one plot, each
  relative to its own settled level (the median of its last 0.5 s) or in microseconds.
* [`scripts/fa_kernel_time.py`](../scripts/fa_kernel_time.py): the attention `bench.py` timing at
  the FA shape. [`scripts/fly_kernel_time.py`](../scripts/fly_kernel_time.py) times FlyDSL's
  kernel with the same sets, warm-up and window, eagerly and from the kernel trace, because its
  launcher is not known to be graph-capturable.

## 7. The published tables

The TFLOPS tables in the kernel READMEs were measured before these rules: serialized `rocprofv3`
timing, the last 100 of 1000 dispatches, Triton `gfx950-tutorial-v3.0`, on one well-performing
MI355X. They compare versions within a table correctly, but not with numbers taken under these
rules or on another GPU.

## 8. ATT on drivers older than KFD ABI 1.20

rocprofiler-sdk 1.4 and later create the thread-trace queue directly through KFD and need the
driver to report the queue's context-save sizes, which KFD does from ABI 1.20 on. On older amdgpu
drivers the queue is rejected:

```
F... resource.cpp:141] AMDKFD_IOC_CREATE_QUEUE failed: Invalid argument
```

The decoder library is not the problem. `export ROCPROFILER_SQTT_FORCE_HSA=1` selects the SDK's
HSA path, which ROCm 7.2 uses; [`scripts/run_att.py`](../scripts/run_att.py) retries with it
automatically.
