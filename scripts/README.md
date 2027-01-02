# Scripts

Helper scripts for profiling and benchmarking the tutorial's Triton/Gluon kernels.

Every `bench.py` times its kernel by one set of rules, implemented in
[`graph_timer.py`](graph_timer.py) and explained, with the measurements behind them, in
[`docs/benchmarking.md`](../docs/benchmarking.md): a CUDA graph of back-to-back dispatches over
rotating sets (inputs and outputs, enough to be cold) is replayed for a 0.25 s warm-up and then a
1 s measurement window, and the mean time per dispatch is reported with TFLOPS, the percentage of
the peak at the measured clock, the window's per-XCD clock and power, and a check per rule.

The first group drives the GEMM kernels; the second belongs to
[`kernels/attention/`](../kernels/attention/README.md).

**GEMM**

| script | what it does |
|---|---|
| [`graph_timer.py`](#graph_timerpy) | the timing every `bench.py` uses (library) |
| [`run_timeline.py`](#run_timelinepy) | timeline mode: every dispatch's time over a 2 s run from idle, from `rocprofv3 --kernel-trace`, plotted |
| [`run_perf_table.py`](#run_perf_tablepy) | the 4-wave (`intra_wave`) perf table — TFLOPS, VGPRs, spills, MFMA efficiency, per compiler config |
| [`collect_perf.py`](#collect_perfpy) | the 8-wave (`inter_wave`) equivalent — TFLOPS + ATT per-SIMD MFMA efficiency + VGPR/spill |
| [`process_json.py`](#process_jsonpy) | MFMA efficiency (**per wave**) from a decoded ATT trace |
| [`run_att.py`](#run_attpy) | drive `rocprofv3` ATT collection and decode |
| [`run_counter_collection.py`](#run_counter_collectionpy) | hardware counter collection |
| [`install_att_decoder.sh`](#install_att_decodersh) | fetch the ROCm 7.0-style ATT trace decoder |
| [`occ.sh`](#occsh) | occupancy / register usage for a compiled kernel |
| [`gen_performance_chart.py`](#gen_performance_chartpy) | regenerate the a16w16 v0→v10 performance chart |
| [`plot_tflops_vs_k.py`](#plot_tflops_vs_kpy) | regenerate the TFLOPS-against-K charts of a16w16 v8, v9 and v10 |
| [`plot_perf_summary.py`](#plot_perf_summarypy) | regenerate the GEMM 4-wave-vs-8-wave summary chart |
| [`plot_scheduling_models.py`](#plot_scheduling_modelspy) | regenerate the three scheduling-model diagrams in `gemm/README.md` |
| [`plot_maturity_radar.py`](#plot_maturity_radarpy) | regenerate the optimization-maturity radar in each GEMM kernel README |

**Attention**

| script | what it does |
|---|---|
| **Measurement** | |
| [`fa_kernel_time.py`](#fa_kernel_timepy) | the reported FA metric — `bench.py`'s timing at the FA shape |
| [`fly_kernel_time.py`](#fly_kernel_timepy) | times ROCm/FlyDSL the way we time ours, so the two can share a table |
| **Figures** | |
| [`plot_fmha_summary.py`](#plot_fmha_summarypy) | regenerate the attention README's summary chart |

## graph_timer.py

The tutorial's timing rules as a library ([`docs/benchmarking.md`](../docs/benchmarking.md) has the
rules and the measurements behind them). A `bench.py` describes its kernel with two functions:

```python
protocol = graph_timer.protocol_from_args(args)  # 0.25 s + 1 s, or --warmup-s/--window-s/--timeline
sets = graph_timer.make_sets(lambda: dict(a=..., b=..., c=...), fill="randn")
result = graph_timer.measure(sets, lambda s: matmul(s["a"], s["b"], s["c"]), protocol,
                             flops=2 * M * N * K, dtype="fp16", label=label)
graph_timer.print_result(result, args.result_json)
```

`make_sets` allocates `max(8, ceil(256 MiB / set) + 2)` rotating sets, where a set is every tensor
the kernel touches, outputs included. `measure` captures about 20 ms of back-to-back dispatches
in a CUDA graph, reads 256 MiB to clear dirty lines, replays the graph for 0.25 s of warm-up and
then a 1 s window, and returns the mean time per dispatch from one event pair around the window,
TFLOPS and the percentage of the peak at the measured clock, the window's per-XCD clock, power,
busy and power-limiter time (from the firmware metrics table on MI300X and MI350/MI355X), the conditions,
and a pass/fail check per rule. `profile()` is the `--rocprof` profiler mode, and
`trace_window_stats()` reads a kernel trace over a result's window.

Every `bench.py` takes `--warmup-s`, `--window-s` and `--sets` (for experiments: they change the
warm-up, the window and the set count, and the checks flag a warm-up shorter than 0.25 s) and
`--result-json FILE` (one JSON line per result); each result is also printed as a `RESULT {...}`
line for scripts. `add_window_args()` and `window_cli()` give a script that runs a `bench.py` the
same three options and pass them on. `--timeline [SECONDS]` runs `timeline()` instead of `measure()`: see
[`run_timeline.py`](#run_timelinepy).

## run_timeline.py

Timeline mode: the raw data behind a kernel-time number. `measure()` reports one mean over a
window after a warm-up; `bench.py --timeline` instead replays the same graph over the same sets
from an idle GPU (1 s idle first) for about 2 s, with no CUDA event (the graph and the replay
count are sized from the host clock, every replay is queued at once, and one synchronize ends
the run). `run_timeline.py run` runs that under `rocprofv3 --kernel-trace`, selects the run's
dispatches from the trace by the run's start and end on the trace's clock (`CLOCK_BOOTTIME`,
`graph_timer.trace_clock_ns`), and writes:

* `<out>/<name>.csv`: one row per dispatch, `start_ms` (since the run's first dispatch),
  `duration_us`, `gap_us` (since the previous dispatch ended), `kernel`, `start_ns`, `end_ns`;
* `<out>/<name>.json`: the bench's `TIMELINE` record (sets, graph, GPU, the run's average clock
  and power from the firmware table) and a summary (first, largest and settled dispatch time);
* `<out>/<name>_pm.csv` (unless `--no-pm`): every 1 ms firmware metrics table from just before
  to just after the run (`graph_timer.PmSampler`, MI300X and MI350/MI355X): each tick's GFX clock (mean,
  lowest and highest XCD), clock limit, power, busy and power-limiter time, on the trace's time
  axis;
* `<out>/<name>.png`: dispatch time against time, on a linear and a log time axis, with the
  clock and power under it when `_pm.csv` exists (each moved by the delay with which the
  firmware publishes it: ~1 ms for the clock, ~0.5 ms for power, estimated per run).

```bash
# one kernel: --cwd is the bench.py's directory, everything after -- is its command line
python scripts/run_timeline.py run --cwd kernels/gemm/intra_wave/a16w16 --name a16w16_v10 \
    -- python bench.py --version 10 --K 8192 --dtype fp16
# a config that needs an environment variable: set it for the whole command
TRITON_AMDGCNAS_PLUGIN=1 python scripts/run_timeline.py run --cwd kernels/gemm/intra_wave/a8w8 \
    --name a8w8_amdgcnas -- python bench.py --K 16384
# several runs on one plot (up to 8): relative to each run's last-0.5 s median, or --absolute;
# --until 0.5 shows only the first 0.5 s
python scripts/run_timeline.py plot timeline/a16w16_v10.csv timeline/a8w8_amdgcnas.csv \
    -o timeline/all.png
```

Options of `run`: `--seconds` (run length, default 2), `--out` (default `timeline/`), `--label`,
`--no-pm` (kernel times only, no firmware polling thread), `--keep-trace`. `plot --overlay` draws
one run's dispatch time, clock and power on one axis, each as the change from its settled level,
in the time windows given by `--windows A:B ...` (ms from the run's start). The times are kernel-trace times with a profiler attached; report the timed
run's number and use the timeline for its shape: where the start-up transient ends, how far
single dispatches scatter, whether the level drifts.

## collect_perf.py

TFLOPS + per-SIMD MFMA efficiency for the **8-wave** (`inter_wave`) GEMM kernels. One tool for
all three; the 4-wave (`intra_wave`) kernels use [`run_perf_table.py`](#run_perf_tablepy)
instead.

- **TFLOPS** — `bench.py`'s timing (above); `--rocprof` adds a second timing run under
  `rocprofv3 --kernel-trace` (no serialization) as a cross-check.
- **MFMA efficiency** — `rocprofv3 --att` via [`run_att.py`](#run_attpy) on one dispatch in the
  middle of the timing's window (the same `bench.py` timed run, graph replay), decoded by
  [`process_json.py`](#process_jsonpy), then **scaled x2** for 2 waves/SIMD so the reported
  figure is per-SIMD (see [`docs/mfma_efficiency.md`](../docs/mfma_efficiency.md)).
- **VGPR / spills** from the kernel the run compiled into a private Triton cache (the user's
  cache is never touched).

Run from the repo root, with no compiler-plugin env vars set:

```bash
python scripts/collect_perf.py --kernel a16w16 --K 8192  --dtype fp16
python scripts/collect_perf.py --kernel a8w8   --K 16384
python scripts/collect_perf.py --kernel a4w4   --version 2 --K 32768
```

Options: `--kernel {a16w16,a8w8,a4w4}`, `--M/--N/--K`, `--version`,
`--warmup-s`, `--window-s`, `--sets` (for experiments),
`--rocprof`, `--skip-att`.

## occ.sh

Occupancy and register usage for a single-kernel script. Compiles the kernel, strips the
assembly down to the informative parts, and reports VGPR/AGPR/SGPR counts and the resulting
waves-per-EU. Assumes a CDNA target.

```bash
./scripts/occ.sh <script-with-one-kernel.py>
```

## gen_performance_chart.py

Regenerates `kernels/gemm/intra_wave/a16w16/images/performance_chart.png` — the v0 → v10
optimization-journey chart. Bars are TFLOPS (left axis), the red line is MFMA efficiency (right
axis), one bar per version. The numbers are a table inside the script; edit it when they change.

## plot_tflops_vs_k.py

Regenerates three charts under `kernels/gemm/intra_wave/a16w16/`: `v8_sliceMN/images/v7_v8_tflops.svg`,
`v9_cache_reuse/images/v8_v9_tflops.svg` and `v10_beyond_hotloop/images/v9_v10_tflops.svg`. Each shows
TFLOPS against K of a version and the one before it in bf16. The v8 chart is for M = N = 4096 and has
the in-loop MFMA efficiency on a second axis; the other two are for M = N = 4096 and 8192. The numbers
are tables inside the script; edit them when they change.

## plot_perf_summary.py

Regenerates `kernels/gemm/images/perf_summary.png` — the 4-wave vs 8-wave grouped bar chart in
[`kernels/gemm/README.md`](../kernels/gemm/README.md), with the per-SIMD loop MFMA efficiency
printed in red inside each bar. The numbers mirror the README and live in a `rows` table inside
the script.

## plot_scheduling_models.py

Regenerates the three scheduling-model diagrams in `kernels/gemm/README.md` §1 —
`sched_intra_wave.png`, `sched_inter_wave.png`, and `sched_warp_spec.png`. All three model the
same SIMD0 workload (2 regions of 4 MFMA, each needing 2 `ds_read` and issuing 2
`buffer_load`), so the drawings are directly comparable.

## plot_maturity_radar.py

Regenerates `images/maturity_radar.png` in each GEMM kernel directory (the a16w16 v0-v10 journey,
a8w8, a4w4, and the inter-wave kernels): a radar of seven scores from 1 (naive) to 5 (optimal):
codegen, global prefetch, LDS prefetch, LDS bank conflicts, scheduling, cache reuse and the
work outside the loop, plus an eighth, clock frequency, for the inter-wave a4w4 series. The scores are a `SCORES` table inside
the script.

## install_att_decoder.sh

One-shot installer for the [`rocprof-trace-decoder`](https://github.com/ROCm/rocprof-trace-decoder)
library that `rocprofv3 --att` (and therefore `run_att.py`, `run_perf_table.py`,
`collect_perf.py` and the attention timing scripts' `--att`) needs at decode time. The decoder
is not bundled with ROCm; it must be fetched separately from the public release page.

### Prerequisites

- `curl` and `tar` in `PATH`
- write access to `/opt/rocm/lib/` (or the `--prefix` you choose)

### Usage

```bash
# default: installs to /opt/rocm/lib/ (no further setup needed)
sudo scripts/install_att_decoder.sh

# alternative prefix; remember to export ROCPROF_ATT_LIBRARY_PATH afterwards
scripts/install_att_decoder.sh --prefix $HOME/.local
export ROCPROF_ATT_LIBRARY_PATH=$HOME/.local/lib/

# pin a different release version
VERSION=0.1.6 scripts/install_att_decoder.sh
```

The default `0.1.6` release is the version this tutorial is tested against.
`run_att.py` looks for `librocprof-trace-decoder.so` under the path in the
`ROCPROF_ATT_LIBRARY_PATH` environment variable; if unset, it falls back to
`/opt/rocm/lib/`, which is where this installer's default prefix lands.

## run_perf_table.py

Runs `bench.py` across kernel versions and scheduler configs, collecting TFLOPS, VGPR count,
spills, and MFMA efficiency, then prints a markdown performance table and the conditions each row
was measured under (us/dispatch, warm-up and window, GPU, power cap, window power and clock).

Per row: a timing run (`bench.py`'s timing); an ATT run of the same timed `bench.py` command that
traces the dispatch in the middle of its window (ATT serializes that dispatch, so it runs at a
slightly higher clock than back to back: its cycle counts are what the MFMA efficiency uses, not
its time); VGPRs and spills from the kernel that run compiled. Each row compiles
into a fresh private Triton cache (`TRITON_CACHE_DIR` in the subprocess environment): the configs
differ only in compile-time hooks that Triton's cache key does not see, and the user's own cache
is left alone.

### Prerequisites

- Requires `rocprofv3` and the ATT decoder library (for MFMA efficiency; `--skip-att` without)

### Usage

```bash
# a16w16 kernels (run from anywhere):
python scripts/run_perf_table.py --kernel a16w16 --versions 5 6 7 8 --configs base llir llir+amdgcnas --K 4096 --dtype fp16

# a8w8 kernel (run from anywhere):
python scripts/run_perf_table.py --kernel a8w8 --configs llir+amdgcnas --K 8192

# with a kernel-trace cross-check of every row:
python scripts/run_perf_table.py --kernel a16w16 --versions 10 --configs llir+amdgcnas --K 8192 --dtype bf16 --rocprof
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--kernel` | `a16w16` | Kernel type to benchmark (`a16w16`, `a8w8`, or `a4w4`) |
| `--versions` | `5 6 7 8` | Kernel versions to benchmark (ignored for a8w8) |
| `--configs` | `base llir llir+amdgcnas` | Scheduler configs to test |
| `--K` | `4096` | K dimension for the GEMM problem |
| `--dtype` | `fp16` | Data type (`fp16` or `bf16`, ignored for a8w8) |
| `--warmup-s` / `--window-s` | `0.25` / `1` | Warm-up and window (change them only for experiments) |
| `--sets` | the rule | Override the rotating-set count (for experiments) |
| `--rocprof` | off | Also time the window with `rocprofv3 --kernel-trace` (no serialization) and add a "Trace TF" column |
| `--skip-att` | off | Skip the ATT run (no MFMA efficiency) |
| `--allow-unreported` | off | Run (version, config) pairs without a published number |

### Configs

Each config adds one component (see [gemm/README.md §2.1](../kernels/gemm/intra_wave/README.md#21-triton-build-the-mfma-scheduler-and-the-amdgcnas-plugin) for the components):

- **base** — `bench.py --schedule-hint ""`: the MFMA scheduler off, stock LLVM scheduling
- **llir** — nothing to set: the kernels pass `schedule_hint="mfma-schedule"` to their launch themselves
- **llir+amdgcnas** — `llir` + `TRITON_AMDGCNAS_PLUGIN=1` (adds the post-assembly peephole)

Keeping MFMA accumulators in AGPRs is not a config: a16w16 v7 and later, a8w8 and a4w4 pass
`cd_regclass="a"` to every MFMA in the kernel source, so every config of those kernels is pinned.

### Examples

Run all a16w16 versions with all configs:

```bash
python scripts/run_perf_table.py
```

Compare v7 and v8 under base and llir configs:

```bash
python scripts/run_perf_table.py --versions 7 8 --configs base llir
```

Run a single version with a specific K and dtype:

```bash
python scripts/run_perf_table.py --versions 8 --configs base --K 8192 --dtype bf16
```

### Output

The script prints a markdown table grouped by config, then one line per row with the conditions:

```
Config: base
| Version              | TFLOPS | VGPRs | Spills | MFMA Eff. |
|----------------------|--------|-------|--------|-----------|
| v5_local_prefetch    |   1095 |   452 |      0 |    50.24% |
| v6_loop_unroll       |    218 |   512 |    241 |     8.71% |
...
Measured under:
  v5_local_prefetch: 250.97 us/dispatch (0.25 s + 1 s), GPU 0000:xx:00.0 (cap 1400 W), 1400 W, 2205 MHz in the window
```

If a run fails (e.g. an assertion in the scheduler), the row shows `FAIL` for the affected columns.

### Driving a profiler directly

`bench.py --rocprof` is the profiler mode: it skips the timing and issues `--warmup-dispatches`
(default 0) + `--iters` (default 1000) dispatches back to back over the rotating sets, for
`rocprofv3 --pmc`, `--kernel-trace` or `--att`. With the correctness check in front, the first
dispatch after the warm-up is dispatch number `--warmup-dispatches + 2` of the kernel
(`+ 1` in `kernels/gemm/gfx942`, which has no check in this mode). `run_perf_table.py` and
`collect_perf.py` take their thread trace in the timed run itself; by hand, this mode with about
1 s of warm-up dispatches reaches the same back-to-back state (see [`run_att.py`](#run_attpy)).
Do not set `AMD_SERIALIZE_KERNEL`: it puts a host round trip before every dispatch and changes the
power state the kernel runs in ([`docs/benchmarking.md`](../docs/benchmarking.md)).

## run_counter_collection.py

Automates hardware performance counter collection using `rocprofv3` across kernel versions and scheduler configs, then prints a summary table of averaged counter values.

### Prerequisites

- Requires `rocprofv3`

### Usage

```bash
python scripts/run_counter_collection.py --counters TCC_EA0_RDREQ_DRAM_sum,TCP_TCC_READ_REQ_sum
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--kernel` | `a16w16` | Kernel type (`a16w16` or `a8w8`) |
| `--versions` | `5 6 7 8` | Kernel versions to benchmark (ignored for a8w8) |
| `--configs` | `base llir llir+amdgcnas` | Scheduler configs to test |
| `--K` | `4096` | K dimension for the GEMM problem |
| `--dtype` | `fp16` | Data type (`fp16` or `bf16`, ignored for a8w8) |
| `--counters` | (required) | Comma-separated list of hardware counters to collect |

### Examples

Collect L2 cache and TCP read counters for v7 and v8:

```bash
python scripts/run_counter_collection.py --versions 7 9 --configs base \
    --counters TCC_EA0_RDREQ_DRAM_sum,TCP_TCC_READ_REQ_sum --K 4096 --dtype fp16
```

### Output

```
Config: base
| Version              | TCC_EA0_RDREQ_DRAM_sum       | TCP_TCC_READ_REQ_sum         | Dispatches |
|----------------------|------------------------------|------------------------------|------------|
| v7_sliceN            |                    2,361,080 |                    8,388,608 |      1,002 |
| v9_cache_reuse       |                    1,574,656 |                    8,388,608 |      1,002 |
```

## run_att.py

Runs `rocprofv3` with Advanced Thread Trace (ATT) on a Python command, then automatically post-processes the trace with `process_json.py` to extract MFMA efficiency and timing breakdowns.

> [!NOTE]
> **`--att` serializes the traced dispatch**, so the trace is not exactly the kernel running back
> to back: the dispatch starts on a drained queue and is followed by an idle gap while the trace is
> read out, so on a power-bound kernel the GFX clock is higher than back to back and the traced
> dispatch's time is not the kernel's time under load. For a compute-bound kernel where the
> question is the cycle-by-cycle schedule (MFMA efficiency, cycles per iteration, stalls), the
> difference can be ignored. Take the time from `bench.py`'s timing run, never from an ATT run
> ([`docs/benchmarking.md`](../docs/benchmarking.md) §5.1).

The `kernel_iteration_range` in `att_matmul.json` picks the dispatch that is traced (the others
are not serialized unless `--att-serialize-all`). `run_perf_table.py` and `collect_perf.py` write
the config themselves and run the same `bench.py` command as the timing, so the trace is taken in
the new method's own run: `graph_timer.att_dispatch(result)` turns the timing run's RESULT
(dispatch time, dispatches before the warm-up) into the number of the dispatch in the middle of
the window. To trace a kernel yourself, do the same: time it once, then run the identical command
under `rocprofv3 --att` with that dispatch number. The early dispatches of a run (the old default
traced dispatch 15) fall inside the power-management start-up transient, at ~1.2 GHz instead of
~1.65 GHz, which hides memory stalls (`docs/benchmarking.md` §5.1).

If `rocprofv3` fails with `AMDKFD_IOC_CREATE_QUEUE failed: Invalid argument`, the
rocprofiler-sdk (1.4 and later) is creating its thread-trace queue through KFD on a driver too old
to report the queue's context-save sizes (KFD ABI 1.20). `run_att.py` then retries with
`ROCPROFILER_SQTT_FORCE_HSA=1`, which selects the SDK's HSA path (the one ROCm 7.2 uses); export
it yourself when calling `rocprofv3 --att` directly. The decoder library is not the problem in
that case.

### Prerequisites

- Requires `rocprofv3` and the ATT decoder library
- Requires an `att_matmul.json` config file in the current directory

> [!IMPORTANT]
> The script sets `ROCPROF_ATT_LIBRARY_PATH` to an example path that may not match your system.
> Update the `ROCPROF_ATT_LIBRARY_PATH` default in `run_att.py` (in `run_rocprof_att()`) to point to your ATT decoder library location.

### Usage

```bash
python scripts/run_att.py --att-output <output_dir> <python_command>
```

### Options

| Flag | Required | Description |
|------|----------|-------------|
| `--att-output` | Yes | Output directory for rocprofv3 ATT traces |

### Examples

Profile a16w16 kernel v8 on a dispatch in the back-to-back state: a v8 dispatch at K=4096 takes
about 0.1 ms, so 10,000 warm-up dispatches are about 1 s; with the correctness check in front, the
first dispatch after them is number 10,002, which `att_matmul.json` must name
(`"kernel_iteration_range": "[10002]"`, `"kernel_include_regex": "v8_sliceMN"`):

```bash
cd kernels/gemm/intra_wave/a16w16
python ../../../../scripts/run_att.py --att-output tmp \
  python bench.py --K 4096 --dtype fp16 --version 8 --rocprof --warmup-dispatches 10000 --iters 3
```

### What It Does

1. Runs `rocprofv3 --att` with the specified Python command
2. Locates the generated `ui_*` output directory
3. Calls `process_json.py` to analyze the traces and print results

Give it an empty `--att-output` directory: if earlier runs left `ui_*` directories there, it
decodes the first one it finds (with a warning), which need not be this run's.
`run_perf_table.py`, `collect_perf.py` and `fa_kernel_time.py --att` clear theirs first.

## process_json.py

Analyzes ATT trace output (`code.json` and wave timing files) to compute loop timing breakdowns and MFMA efficiency. Called automatically by `run_att.py`.

```bash
python scripts/process_json.py path/to/ui_output_dir
```

---

# Attention scripts

Everything below belongs to [`kernels/attention/`](../kernels/attention/README.md). All of
them want that section's environment in front of them — the llirSched plugin and
`disable-machine-sink` — and `FA_MODULE=fmha_v3` (default) or `fmha_v4` to pick the kernel.

## fa_kernel_time.py

The reported FA throughput metric, and the counterpart of `run_perf_table.py` on the GEMM side:
`kernels/attention/bench.py`'s timing (graph replay of back-to-back dispatches over rotating
(q, k, v, o) sets, 0.25 s warm-up, 1 s window; [`docs/benchmarking.md`](../docs/benchmarking.md))
at the FA shape, with the FA FLOP count. `--kernel-trace` adds a second run under
`rocprofv3 --kernel-trace` and its mean kernel duration over the window, as a cross-check.
`--att` adds an ATT run of the same command that traces the dispatch in the middle of the window
(as `run_perf_table.py` does) and prints the in-loop MFMA efficiency **per SIMD** (the per-wave
figure x 2: two waves share a SIMD), the fraction of the kernel spent in the loop, and the cycles
per loop iteration: the attention README's efficiency columns.

```bash
FA_MODULE=fmha_v4 python scripts/fa_kernel_time.py \
  --batch 32 --seqlen 8192 --hq 8 --hk 8 --d 128 --att
```

| Flag | Default | Description |
|---|---|---|
| `--batch` / `--seqlen` / `--hq` / `--hk` / `--d` | `1 / 16320 / 64 / 64 / 128` | problem shape; `--hq != --hk` is GQA/MQA |
| `--dtype` | `bf16` | `bf16` or `fp16` |
| `--layout` | `bhsd` | `bhsd` or `bshd` |
| `--warmup-s` / `--window-s` | `0.25` / `1` | warm-up and window (change them only for experiments) |
| `--scale-on-q` | `1` | `0` applies `qk_scale` per element inside VEC1 instead of pre-scaling Q |
| `--sets` | rule | override `bench.py`'s rotating-set count (for experiments) |
| `--kernel-trace` | off | add a second run under the kernel trace and its mean over the window (no serialization) |
| `--att` | off | add an ATT run on the dispatch in the middle of the window: in-loop MFMA efficiency per SIMD, loop fraction, cycles per iteration (needs the [ATT decoder](#install_att_decodersh)) |

## fly_kernel_time.py

Times ROCm/FlyDSL's `flash_attn_dualwave_swp` the way this repo times its own kernels, which is
the only reason its numbers can share a table with ours. FlyDSL's own benchmark averages a shallower
window, which leaves the kernel in its thermal transient: six consecutive runs of one config
measured 1236.9, 1242.8, 1165.9, 1167.7, 1159.3 and 1157.5 TFLOPS. Same warm-up and window
(0.25 s + 1 s), same rotating-set rule, no serialization; FlyDSL's launcher is not known to be
capturable in a CUDA graph, so the dispatches are issued eagerly and the result is the mean
`rocprofv3 --kernel-trace` duration of the dispatches inside the window. Checks the output
against `scaled_dot_product_attention` before timing. `--att` adds the same ATT run as
`fa_kernel_time.py --att`: the dispatch loop runs again under `rocprofv3 --att`, tracing the
dispatch that falls in the middle of the window (from the mean kernel time just measured), and
the same three figures are printed.

```bash
FLYDSL_ROOT=/path/to/FlyDSL python scripts/fly_kernel_time.py \
  --batch 32 --seqlen 8192 --hq 8 --d 128
```

Needs a [ROCm/FlyDSL](https://github.com/ROCm/FlyDSL) checkout (`pip install -e .` per its own
README). `--eager-rescale` selects the `fmha_v3`-equivalent path; `--setprio`, `--stagger`,
`--waves-per-eu` and `--causal` expose its builder's knobs, whose shipped defaults are its
optimum. Note the builder defaults to `causal=True` while this script passes `causal=False`
to match our kernels.

## plot_fmha_summary.py

Regenerates `kernels/attention/images/results.png`, the summary chart at the top of the
attention README. Same shape as `plot_perf_summary.py` for GEMM: grouped TFLOPS bars with the
per-SIMD in-loop MFMA efficiency in red inside each bar. The numbers live in a `groups` table
at the top of the file — edit it when they change and re-run.

```bash
python scripts/plot_fmha_summary.py
```
