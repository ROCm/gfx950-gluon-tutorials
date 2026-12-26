# Benchmarking the tutorial's kernels

Under sustained load, the power-management firmware holds the GFX clock of this tutorial's scheduled
GEMM and attention kernels well below its maximum. On MI355X:

* The scheduled GEMMs are **power-bound**: the socket sits at its 1400 W power cap.
* The attention kernels settle below the cap, at 1300-1340 W, with the power limiter active only part
  of the time (§3).

How fast a kernel runs therefore depends on how it is measured: the gaps between dispatches, the
cache state, the time since the load started, the input data and anything else running alongside
change the power state, and with it the kernel's speed. On one MI355X the same GEMM (a16w16 v9) reads
1,399 TFLOPS timed call by call, 1,482 with serialized dispatches and 1,516 back to back (§5).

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
[v9_beyond_hotloop 4096x4096x8192 fp16] 181.44 us/dispatch, 1515.0 TFLOPS (87.5% of peak at the measured clock)
    clock 1651 MHz (XCDs 1626-1677), 1400 W, busy 100%, power-limited 100% of the window
    segments 180.80-182.11 us, drift +0.12%; 60 replays x 96 dispatches in 1.05 s after 0.25 s warm-up
    8 sets x 160 MiB (randn); GPU 0000:xx:00.0 s/n ...
    checks: all 10 passed
RESULT {...}
```

The `RESULT` line is the full result as JSON (`--result-json FILE` appends it to a file): the time
per dispatch, TFLOPS, the per-XCD clock, power, every segment, the sets, the fill, the GPU, its
power cap and clock settings, the software versions and the checks. Options shared by every
`bench.py`: `--warmup-s`, `--window-s` and `--sets` (change the warm-up, the window or the set
count, for experiments; the checks flag a warm-up shorter than the rule's), `--rocprof` (profiler
mode, §2 rule 6) and `--timeline` (timeline mode, §4).

## 2. The rules

| # | Rule | What the harness does | What it avoids | Check in the result |
|---|---|---|---|---|
| 1 | Cold data, without a flush kernel | Rotating sets: dispatch `i` uses set `i % n`. A set is every tensor the kernel touches, outputs and scales included. `n = max(8, ceil(256 MiB / set) + 2)`; the count is cut toward the cold minimum if the sets would take more than half of the free memory | A warm cache flatters the kernel. A cache-clearing kernel between dispatches is an extra dispatch and an idle gap that change the power state | `cold sets`, `at least 8 sets`, `outputs in the sets` |
| 2 | Back to back, by graph replay | Dispatches are captured in one CUDA graph of about 20 ms (at least 4 ms) and replayed with two replays queued | Host launch cost and idle gaps between dispatches, which change the power state (and with it the kernel's speed, in either direction) | `graph of at least 4 ms`, `GPU busy through the window` |
| 3 | No dirty lines left from setup | One 256 MiB read just before timing | The write-back of what initializing the buffers left in the cache, charged to the first timed dispatches | (always done) |
| 4 | Past the start-up transient | Replays run for a 0.25 s warm-up, then for a 1 s measurement window | The start-up dip and what follows it in the first 0.25 s (§4). A kernel seldom runs back to back for more than a second in a real workload, so the board's slow warming over minutes is not part of the number | `warm-up before the window`; `drift_pct` |
| 5 | One event pair around the measured region | Time per dispatch = window time / dispatches in the window (a mean). A few more events split the window into ~0.1 s segments, only to report spread and drift | Events around every dispatch, each a command the GPU executes, that add GPU time and gaps | `segment_us` |
| 6 | Nothing else in the timed run | No profiler, no `AMD_SERIALIZE_KERNEL`, no locked clock or lowered power cap. Profilers run separately (`--rocprof`), on dispatches past a warm-up | A profiler or serialization changes the gaps; a locked clock measures cycles, not the time at the clock the firmware sets under load | `no profiler attached`, `no serialization`, `clock and power not locked` |
| 7 | The clock it ran at | Per-XCD effective GFX clock, power, busy and power-limiter time over the window, from the firmware metrics table (§3). TFLOPS is also given as a percentage of the peak **at that clock** (formula below the table) | A roofline at the boost clock: these kernels run 26-43% below it | `clock measured` |
| 8 | The conditions | Every result records the input fill, the set count and size, the GPU (PCI address, serial number), its power cap and clock settings, the warm-up and window, and the software versions | Numbers that cannot be compared, e.g. across GPUs of the same model, which can differ by 10% or more | (recorded) |

Rule 7's percentage is the measured TFLOPS over the dense MFMA peak at the measured clock:

```
% of peak = TFLOPS / (CUs x clock x FLOPs per CU per clock)
```

* **CUs**: the device's compute-unit count (256 on MI355X).
* **clock**: the mean of the eight XCDs' effective GFX clocks over the window (§3).
* **FLOPs per CU per clock**: the dense MFMA rate. On gfx950 it is 4,096 for fp16/bf16, 8,192 for
  fp8 and 16,384 for MXFP4 (256 CUs at 2.4 GHz give the MI355X's 2.5, 5.0 and 10.1 PFLOPS); on
  gfx942 it is 2,048 and 4,096.

For the result in §1: 1515.0 / (256 x 1651 MHz x 4096) = 1515.0 / 1731.2 TFLOPS = 87.5%.

Two more choices follow the same reasoning:

* **Input data.** A power-bound kernel's speed depends on how many bits toggle in its datapath:
  zeros ran 23% faster than `randn` and uniform `[0, 1)` 3-5% faster. Every GEMM draws
  `randn`: fp16/bf16 as is, fp8 cast to e5m2, and MXFP4 quantized the OCP MX way (one e8m0 scale
  per 32 values, e2m1 rounded to nearest even;
  [`kernels/gemm/utils/mxfp4_inputs.py`](../kernels/gemm/utils/mxfp4_inputs.py)). The fill is
  part of every result.
* **No instruction-cache flush.** A flush only makes the code come from L2 again, while in a model
  the surrounding kernels usually evict it further, and it is one more kernel between dispatches.
  These kernels are small loops, so their code is not a factor.

## 3. Reading the clock from the firmware metrics table

The power-management firmware (PMFW) keeps a metrics table that the amdgpu driver exposes, without
root, as `/sys/bus/pci/devices/<bdf>/pm_metrics`. The open-source Linux driver defines every field:

* The file is `struct amdgpu_pm_metrics`: a 16-byte `struct amdgpu_pmmetrics_header`
  (`structure_size`, `pad`, `mp1_ip_discovery_version`, `pmfw_version`, `pmmetrics_version`)
  followed by the firmware's table
  ([`drivers/gpu/drm/amd/include/kgd_pp_interface.h`](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/include/kgd_pp_interface.h)).
* The table belongs to the GPU's power-management firmware, and the driver copies it unchanged,
  so its layout depends on the GPU, not on the kernel: `mp1_ip_discovery_version` names the
  firmware (MP1) and `pmmetrics_version` is that firmware's own table version (each MP1 numbers
  its versions separately). On MI350/MI355X (MP1 13.0.12) the table is `MetricsTable_t` in
  [`drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_12_pmfw.h`](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_12_pmfw.h).
  On MI300X (MP1 13.0.6) it is `MetricsTableV0_t` in
  [`smu_v13_0_6_pmfw.h`](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_6_pmfw.h)
  (the firmware only appends fields, so its offsets hold from version 0xF to 0x11; MI300A with
  firmware up to 0x4556900 publishes `MetricsTableV1_t` instead). The kernel only decides whether
  the file exists and how long it is: the driver copies as many bytes as the largest of the tables
  it knows, so the file can be longer than the GPU's own table.
* Energy is in 2^-16 J and the busy accumulator in Q10 (x 1024), as
  [`smu_v13_0_12_ppt.c`](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/pm/swsmu/smu13/smu_v13_0_12_ppt.c)
  converts them. `Timestamp` is in 10 ns (`firmware_timestamp` in `kgd_pp_interface.h`). The driver
  converts the current clock, `GfxclkFrequency`, from Q10 but does not use the clock accumulator; that
  it is in Q10 too is confirmed by the comparison with the clock counters below.
* The driver reads a fresh table from the firmware on every read of the file (we measured about 70 us).
* AMD SMI's [`amdsmi.h`](https://github.com/ROCm/amdsmi/blob/amd-mainline/include/amd_smi/amdsmi.h)
  describes what the fields mean, in `amdsmi_hsmp_metrics_table_t`, whose fields have the same names.

`AccumulationCounter` counts the firmware's updates of the table (ticks), one per millisecond by our
measurement. The `...Acc` fields are running totals that the firmware adds to on every tick,
so two reads give exact averages over the time between them. `graph_timer.PmMetrics` reads the table when the window's
first replay starts and when its last replay ends:

| Field | MI350/MI355X offset (0x14, 0x15) | MI300X offset (0xF-0x11) | Window average |
|---|---|---|---|
| `AccumulationCounter` (ticks) | 0 (uint64) | 0 (uint32, wraps after 49.7 days) | ticks = difference |
| `Timestamp` (uint64, 10 ns) | 52 | 52 | seconds = difference x 1e-8 |
| `SocketEnergyAcc` (uint64, 2^-16 J) | 60 | 60 | power = difference x 2^-16 / seconds |
| `GfxclkFrequencyAcc[8]` (uint64, MHz x 1024 per tick) | 168 | 180 | clock of XCD i = difference / ticks / 1024 |
| `SocketGfxBusyAcc` (uint64, % x 1024 per tick) | 384 | 1288 | busy % = difference / 1024 / ticks |
| `PptResidencyAcc` (uint32, ticks) | 448 | 1352 | power-limited % = 100 x difference / ticks |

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
0.1 MHz, under load and at idle. On MI300X it matched the rate of the GFX clock against the
100 MHz realtime clock that an ATT trace records (`realtime.json`) to 0.2% under load. It is not
`GfxclkFrequencyLimit`, the lowest clock limit that the firmware's controllers set: under load the
effective clock sat 3-24% below it. The "current" fields of the same table (`SocketPower`,
`GfxclkFrequency`), which `amd-smi` reports, follow a change in load with a time constant that we
measured at ~100 ms, so they do not give a window's average; the accumulators do.

`PptResidencyAcc` counts the ticks in which the power limiter (PPT) was active. Read it together with
the power. A power-bound kernel shows 100% at the cap (a16w16 v9: 1400 W). The attention kernels show
about 30-40% (tuned builds) and 70% (stock builds) at 1300-1340 W, below the cap; the table does not
show what else holds their clock.

## 4. The states a kernel goes through under load

**Timeline mode** shows them. A result (§1) is one mean over a window that starts after the
warm-up; `--timeline` shows the whole run instead. It replays the same graph over the same sets
from an idle GPU for about 2 s, with no CUDA event and nothing timed.
[`scripts/run_timeline.py`](../scripts/run_timeline.py) runs it under `rocprofv3 --kernel-trace`
and plots every dispatch's time against the time since the run's first dispatch, with the GFX
clock and power the firmware published every millisecond (§3):

```bash
TRITON_AMDGCNAS_PLUGIN=1 python scripts/run_timeline.py run --cwd kernels/gemm/intra_wave/a16w16 \
    --name a16w16_v9 -- python bench.py --version 9 --K 8192 --dtype fp16
python scripts/run_timeline.py plot timeline/*.csv -o timeline/all.png   # several runs, one plot
```

The figure is one such run on MI355X (1400 W power cap), with the states of the table below
marked. Its time axis is logarithmic, so that the first milliseconds show; `run_timeline.py` draws
the same data on a linear and a logarithmic axis, and adds the cycles per dispatch. There is one
dot per dispatch, and dispatches come at a steady ~5 per ms, so on the logarithmic axis the later
states hold far more dots: 5 in state 1, ~200 in state 3, ~5,500 in the window.

![Dispatch time, GFX clock and socket power of a16w16 v9 over the first 2 s from an idle GPU, with six states marked](images/timeline_a16w16_v9.png)

| # | After the first dispatch | What happens (a16w16 v9, 4096x4096x8192 fp16) | Kernel time (settled level: 180.6 us) |
|---|---|---|---|
| 1 | 0 to ~1 ms | idle point: the firmware's clock limit is still the idle 2.4 GHz | 186-190 us, ~4% above the settled level |
| 2 | ~1 to ~10 ms | the dip: the firmware cuts the clock limit to ~1.45 GHz, the clock falls to ~1.2 GHz and the power to ~900 W, well below the cap | up to 37% slower (248 us at ~4 ms; 37-47% in three runs) |
| 3 | 10 to 50 ms | recovery: the firmware raises the limit again, and the clock rises to ~1.6 GHz and the power to the cap | from ~9% slower at 10-20 ms to 1-2% at 30-50 ms |
| 4 | 50 to 250 ms | nearly settled: from 0.1 s on, every headline kernel is within ~1% of its level in the window, except the inter-wave a4w4 v2 GEMM (1-2% slower) | v9 0.5-1.4% slower at 50-100 ms, then within 1%; **not measured: the warm-up** |
| 5 | 0.25 to 1.25 s | settled: power at the cap | **the measurement window**: within 0.6% of the level at 1.5-2 s for the published headline kernels, except the inter-wave a4w4 v2 GEMM (1.1%) |
| 6 | 1.25 to 2 s | the rest of the timeline run | the settled level (dashed line): the median of the run's last 0.5 s |

The times come from the kernel trace, with a profiler attached, so the number to report is still
the timed run's.

The window starts at 0.25 s to leave the start-up behind with a margin. With an earlier firmware
version the margin was needed: a few kernels ran fast at first and then stepped to their settled
level (the tuned attention kernels by 6-8% until ~0.2 s, the inter-wave a4w4 v2 GEMM by 3-5% until
~0.25 s), so a window from 50 ms would have read them up to 6% fast. It lasts 1 s because a kernel seldom
runs back to back for longer than that in a real workload. Past the figure, over 1 to 60 s, the
board warms and v9 slows by ~0.6% at this shape (0.2% at K=4096); the window leaves that out.

Idle time also matters: gaps of a few milliseconds between dispatches return the GPU to its idle
point, and every burst then goes through states 1 to 3 again.

## 5. What the earlier timing paths measured

Before these rules, `bench.py` timed kernels with `triton.testing.do_bench`, and the published
tables came from `rocprofv3 --kernel-trace` with `AMD_SERIALIZE_KERNEL=3`, the mean of the last
100 of 1000 dispatches. What changed, and what each earlier path read for the same kernel, is in
the [changelog](../CHANGELOG.md). How the scripts take a thread trace now, and why, stays here.

### 5.1 MFMA efficiency from ATT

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
started, in the dip of §4 (210-223 us against ~190 us later). They also took the TFLOPS column
from the `do_bench` run inside the ATT-profiled process (1283 TFLOPS against 1394 without the
profiler). Now the TFLOPS come from a separate timing run, and the trace is taken inside the new
method itself: the same `bench.py` timed run (graph replay, rotating sets, 0.25 s warm-up, 1 s
window) runs under `rocprofv3 --att`, and the ATT config names the dispatch in the middle of the
window (`graph_timer.att_dispatch`). Dispatch 15 ran at 1.1-1.3 GHz, because the power the load
draws in its first 2 ms makes the firmware cut the clock limit to ~1.4 GHz. In the window it runs
at ~1.65 GHz, and that matters for the cycle counts: memory latency is fixed in nanoseconds (the
memory and fabric clocks have one level each), so at the higher clock more of it shows up as
stall cycles. For a16w16 v9 the in-loop MFMA efficiency is ~98% at dispatch 15 and ~95% in the
window, with inputs read from memory; with inputs that stay in the 256 MiB cache it stays ~98% at
any clock.

The trace is taken on XCD 0. The XCDs run at slightly different clocks, so a trace on another XCD
can give a slightly different efficiency.

## 6. Scripts

* `bench.py` (every kernel directory): correctness check, then the timing above.
  `--rocprof` is the profiler mode: no timing, `--warmup-dispatches` + `--iters` dispatches back
  to back over the same rotating sets, for `rocprofv3 --pmc` or `--kernel-trace`. The scripts
  take a thread trace in the timed run itself (§5.1).
* [`scripts/run_perf_table.py`](../scripts/run_perf_table.py) and
  [`scripts/collect_perf.py`](../scripts/collect_perf.py): TFLOPS from a timing run, MFMA
  efficiency from ATT on a dispatch in the middle of the same timed run's window, VGPRs and
  spills, per config. `--rocprof` adds a second
  timing run under `rocprofv3 --kernel-trace` (no serialization) whose mean kernel duration over
  the window cross-checks the event time (they agreed within 0.1% for v9 and FA). Each run compiles
  into a private Triton cache; the user's cache is never deleted.
* [`scripts/run_timeline.py`](../scripts/run_timeline.py): timeline mode (§4). `run` wraps one
  `bench.py --timeline` in `rocprofv3 --kernel-trace` and writes each dispatch's start, duration
  and gap to the previous one as CSV, with a plot; `plot` puts several runs on one plot, each
  relative to its own settled level (the median of its last 0.5 s) or in microseconds.
* [`scripts/fa_kernel_time.py`](../scripts/fa_kernel_time.py): the attention `bench.py` timing at
  the FA shape. [`scripts/fly_kernel_time.py`](../scripts/fly_kernel_time.py) times FlyDSL's
  kernel with the same sets, warm-up and window, eagerly and from the kernel trace, because its
  launcher is not known to be graph-capturable. With `--att`, either script also traces the
  dispatch in the middle of the window, for the in-loop MFMA efficiency, loop fraction and cycles
  per iteration of the attention README's results table.

## 7. ATT on drivers older than KFD ABI 1.20

rocprofiler-sdk 1.4 and later create the thread-trace queue directly through KFD and need the
driver to report the queue's context-save sizes, which KFD does from ABI 1.20 on. On older amdgpu
drivers the queue is rejected:

```
F... resource.cpp:141] AMDKFD_IOC_CREATE_QUEUE failed: Invalid argument
```

The decoder library is not the problem. `export ROCPROFILER_SQTT_FORCE_HSA=1` selects the SDK's
HSA path, which ROCm 7.2 uses; [`scripts/run_att.py`](../scripts/run_att.py) retries with it
automatically.
