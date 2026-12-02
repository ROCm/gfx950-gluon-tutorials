# Scripts

Helper scripts for profiling and benchmarking the tutorial's Triton/Gluon kernels.

Every `bench.py` times its kernel by one set of rules, implemented in
[`graph_timer.py`](graph_timer.py) and explained, with the measurements behind them, in
[`docs/benchmarking.md`](../docs/benchmarking.md): a CUDA graph of back-to-back dispatches over
rotating sets (inputs and outputs, enough to be cold) is replayed for a warm-up time and then a
measurement window, and the mean time per dispatch is reported with TFLOPS, the percentage of
the peak at the measured clock, the window's per-XCD clock and power, and a check per rule.
`--protocol quick` (default, 1 s + 4 s) is for A/B work; `--protocol sustained` (60 s + 30 s) is
the level a kernel holds indefinitely and is what published numbers should use.

The first group drives the GEMM kernels; the second belongs to
[`kernels/attention/`](../kernels/attention/README.md).

**GEMM**

| script | what it does |
|---|---|
| [`graph_timer.py`](#graph_timerpy) | the timing protocol every `bench.py` uses (library) |
| [`run_perf_table.py`](#run_perf_tablepy) | the 4-wave (`intra_wave`) perf table — TFLOPS, VGPRs, spills, MFMA efficiency, per compiler config |
| [`collect_perf.py`](#collect_perfpy) | the 8-wave (`inter_wave`) equivalent — TFLOPS + ATT per-SIMD MFMA efficiency + VGPR/spill |
| [`calc_kernel_time.py`](#calc_kernel_timepy) | kernel time from a `rocprofv3 --kernel-trace` CSV |
| [`process_json.py`](#process_jsonpy) | MFMA efficiency (**per wave**) from a decoded ATT trace |
| [`run_att.py`](#run_attpy) | drive `rocprofv3` ATT collection and decode |
| [`run_counter_collection.py`](#run_counter_collectionpy) | hardware counter collection |
| [`install_att_decoder.sh`](#install_att_decodersh) | fetch the ROCm 7.0-style ATT trace decoder |
| [`occ.sh`](#occsh) | occupancy / register usage for a compiled kernel |
| [`gen_performance_chart.py`](#gen_performance_chartpy) | regenerate the a16w16 v0→v9 performance chart |
| [`plot_perf_summary.py`](#plot_perf_summarypy) | regenerate the GEMM 4-wave-vs-8-wave summary chart |
| [`plot_scheduling_models.py`](#plot_scheduling_modelspy) | regenerate the three scheduling-model diagrams in `gemm/README.md` |

**Attention**

| script | what it does |
|---|---|
| **Measurement** | |
| [`fa_kernel_time.py`](#fa_kernel_timepy) | the reported FA metric — `bench.py`'s timing protocol at the FA shape |
| [`fly_kernel_time.py`](#fly_kernel_timepy) | times ROCm/FlyDSL under *our* protocol, so the two can share a table |
| **Figures** | |
| [`plot_fmha_summary.py`](#plot_fmha_summarypy) | regenerate the attention README's summary chart |

## graph_timer.py

The tutorial's timing rules as a library ([`docs/benchmarking.md`](../docs/benchmarking.md) has the
rules and the measurements behind them). A `bench.py` describes its kernel with two functions:

```python
sets = graph_timer.make_sets(lambda: dict(a=..., b=..., c=...), fill="randn")
result = graph_timer.measure(sets, lambda s: matmul(s["a"], s["b"], s["c"]), protocol,
                             flops=2 * M * N * K, dtype="fp16", label=label)
graph_timer.print_result(result, args.result_json)
```

`make_sets` allocates `max(8, ceil(256 MiB / set) + 2)` rotating sets, where a set is every tensor
the kernel touches, outputs included. `measure` captures about 20 ms of back-to-back dispatches
in a CUDA graph, reads 256 MiB to clear dirty lines, replays the graph for the warm-up time and
then the window, and returns the mean time per dispatch from one event pair around the window,
TFLOPS and the percentage of the peak at the measured clock, the window's per-XCD clock, power,
busy and power-limiter time (from the firmware metrics table on MI350/MI355X), the conditions,
and a pass/fail check per rule. `profile()` is the `--rocprof` profiler mode, and
`trace_window_stats()` reads a kernel trace over a result's window.

Every `bench.py` takes `--protocol {quick,sustained}`, `--warmup-s`, `--window-s`, `--sets` and
`--result-json FILE` (one JSON line per result); each result is also printed as a `RESULT {...}`
line for scripts.

## collect_perf.py

TFLOPS + per-SIMD MFMA efficiency for the **8-wave** (`inter_wave`) GEMM kernels. One tool for
all three; the 4-wave (`intra_wave`) kernels use [`run_perf_table.py`](#run_perf_tablepy)
instead.

- **TFLOPS** — `bench.py`'s timing (above); `--rocprof` adds a second timing run under
  `rocprofv3 --kernel-trace` (no serialization) as a cross-check.
- **MFMA efficiency** — `rocprofv3 --att` via [`run_att.py`](#run_attpy) on one dispatch taken
  after `--att-warmup-s` (default 1 s) of back-to-back dispatches, decoded by
  [`process_json.py`](#process_jsonpy), then **scaled x2** for 2 waves/SIMD so the reported
  figure is per-SIMD (see [`docs/mfma_efficiency.md`](../docs/mfma_efficiency.md)).
- **VGPR / spills** from the kernel the run compiled into a private Triton cache (the user's
  cache is never touched).

Run from the repo root, with no compiler-plugin env vars set:

```bash
python scripts/collect_perf.py --kernel a16w16 --K 8192  --dtype fp16
python scripts/collect_perf.py --kernel a8w8   --K 16384
python scripts/collect_perf.py --kernel a4w4   --version 1 --K 32768
# published numbers: the sustained protocol (60 s warm-up + 30 s window)
python scripts/collect_perf.py --kernel a16w16 --K 8192 --dtype fp16 --protocol sustained
```

Options: `--kernel {a16w16,a8w8,a4w4}`, `--M/--N/--K`, `--version`, `--protocol`,
`--warmup-s`, `--window-s`, `--sets` (override the rotating-set count),
`--att-warmup-s`, `--rocprof`, `--skip-timing`, `--skip-att`.

## occ.sh

Occupancy and register usage for a single-kernel script. Compiles the kernel, strips the
assembly down to the informative parts, and reports VGPR/AGPR/SGPR counts and the resulting
waves-per-EU. Assumes a CDNA target.

```bash
./scripts/occ.sh <script-with-one-kernel.py>
```

## gen_performance_chart.py

Regenerates `kernels/gemm/intra_wave/a16w16/images/performance_chart.png` — the v0 → v9
optimization-journey chart. Bars are TFLOPS (left axis), the red line is MFMA efficiency (right
axis), one bar per version. The numbers are a table inside the script; edit it when they change.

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

## install_att_decoder.sh

One-shot installer for the [`rocprof-trace-decoder`](https://github.com/ROCm/rocprof-trace-decoder)
library that `rocprofv3 --att` (and therefore `run_att.py`, `run_perf_table.py
--rocprof`) needs at decode time. The decoder is not bundled with ROCm; it must
be fetched separately from the public release page.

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
was measured under (us/dispatch, protocol, GPU, power cap, window power and clock).

Per row: a timing run (`bench.py`'s protocol); an ATT run whose traced dispatch follows
`--att-warmup-s` of back-to-back dispatches, so the MFMA efficiency describes the kernel in the
same state as the TFLOPS; VGPRs and spills from the kernel that run compiled. Each row compiles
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

# Published numbers: the sustained protocol, plus a kernel-trace cross-check of every row:
python scripts/run_perf_table.py --kernel a16w16 --versions 9 --configs llir+amdgcnas --K 8192 --dtype bf16 --protocol sustained --rocprof
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--kernel` | `a16w16` | Kernel type to benchmark (`a16w16`, `a8w8`, or `a4w4`) |
| `--versions` | `5 6 7 8` | Kernel versions to benchmark (ignored for a8w8) |
| `--configs` | `base llir llir+amdgcnas` | Scheduler configs to test |
| `--K` | `4096` | K dimension for the GEMM problem |
| `--dtype` | `fp16` | Data type (`fp16` or `bf16`, ignored for a8w8) |
| `--protocol` | `quick` | `quick` (1 s warm-up + 4 s window) or `sustained` (60 s + 30 s) |
| `--warmup-s` / `--window-s` | protocol's | Override the warm-up time / window length |
| `--rocprof` | off | Also time the window with `rocprofv3 --kernel-trace` (no serialization) and add a "Trace TF" column |
| `--att-warmup-s` | `1.0` | Seconds of back-to-back dispatches before the ATT-traced one |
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
| v5_local_prefetch    |   1001 |   452 |      0 |    57.98% |
| v6_loop_unroll       |   1022 |   444 |      0 |    59.50% |
...
Measured under:
  v5_local_prefetch: 274.61 us/dispatch, protocol quick, GPU 0000:xx:00.0 (cap 1400 W), 1400 W, 1702 MHz in the window
```

If a run fails (e.g. an assertion in the scheduler), the row shows `FAIL` for the affected columns.

### Driving a profiler directly

`bench.py --rocprof` is the profiler mode: it skips the timing and issues `--warmup-dispatches`
(default 0) + `--iters` (default 1000) dispatches back to back over the rotating sets, for
`rocprofv3 --pmc` or `--att`. With the correctness check in front, the first dispatch after the
warm-up is dispatch number `--warmup-dispatches + 2` of the kernel, which is the
`kernel_iteration_range` an ATT config names to trace a dispatch in the back-to-back state.
Do not set `AMD_SERIALIZE_KERNEL`: it puts a host round trip before every dispatch and changes the
power state the kernel runs in ([`docs/benchmarking.md`](../docs/benchmarking.md)).

[`benchmark_prepared.py`](benchmark_prepared.py) is the same kind of dispatch driver for the
final intra- and inter-wave kernels through a pre-bound launcher
([`prepared_kernel.py`](prepared_kernel.py)); it issues `--warmup + --iters` dispatches and times
nothing:

```bash
rocprofv3 --pmc SQ_INSTS_VALU SQ_INSTS_MFMA -f csv -d counters -- \
  python scripts/benchmark_prepared.py --route intra --kernel a16w16 --version 9 --dtype bf16 \
  --K 8192 --sets 3 --warmup 10 --iters 100
```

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
| v9_beyond_hotloop    |                    1,574,656 |                    8,388,608 |      1,002 |
```

## run_att.py

Runs `rocprofv3` with Advanced Thread Trace (ATT) on a Python command, then automatically post-processes the trace with `process_json.py` to extract MFMA efficiency and timing breakdowns.

The `kernel_iteration_range` in `att_matmul.json` picks the dispatch that is traced; ATT
serializes that dispatch (not the others, unless `--att-serialize-all`), so it runs after an idle
gap, at a lower average power and a higher GFX clock than back to back: read its cycles, not its
time ([`docs/benchmarking.md`](../docs/benchmarking.md) §5.7). `run_perf_table.py` and
`collect_perf.py` write the config themselves and name a dispatch that follows a 1 s warm-up
(`--att-warmup-s`), because the early dispatches of a run (the old default traced dispatch 15)
fall inside the power-management start-up transient.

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

## process_json.py

Analyzes ATT trace output (`code.json` and wave timing files) to compute loop timing breakdowns and MFMA efficiency. Called automatically by `run_att.py`.

```bash
python scripts/process_json.py path/to/ui_output_dir
```

## calc_kernel_time.py

Calculates average kernel execution time from a rocprofv3 kernel trace CSV file. It averages
every matching dispatch, including the start-up transient at the beginning of a run; for a
kernel's performance use `bench.py`'s timing, or `run_perf_table.py --rocprof`, which takes the
trace's dispatches inside the measurement window only.

### Usage

```bash
python scripts/calc_kernel_time.py <csv_file> <kernel_name> [--unit ns|us|ms]
```

### Options

| Argument | Description |
|----------|-------------|
| `csv_file` | Path to the kernel trace CSV file generated by `rocprofv3 --kernel-trace` |
| `kernel_name` | Kernel name to filter (substring match) |
| `--unit` | Time unit for output: `ns`, `us` (default), or `ms` |

### Example

```bash
# Collect kernel trace (-f csv is required: rocprofv3 on ROCm 7.0+
# defaults to a binary format that calc_kernel_time.py cannot read).
rocprofv3 --kernel-trace -f csv -d out -- python bench.py --version 8 --K 8192 --dtype fp16 --rocprof

# Calculate average kernel time
python scripts/calc_kernel_time.py out/kernel_trace.csv matmul_kernel
```

### Output

```
Kernel : matmul_kernel
File   : out/kernel_trace.csv
Matches: 1000
Avg    : 245.67 us
Min    : 243.12 us
Max    : 248.91 us
```

To convert to TFLOPS: `TFLOPS = 2 × M × N × K / (time_in_seconds × 10^12)`

---

# Attention scripts

Everything below belongs to [`kernels/attention/`](../kernels/attention/README.md). All of
them want that section's environment in front of them — the llirSched plugin and
`disable-machine-sink` — and `FA_MODULE=fmha_v3` (default) or `fmha_v4` to pick the kernel.

## fa_kernel_time.py

The reported FA throughput metric, and the counterpart of `run_perf_table.py` on the GEMM side:
`kernels/attention/bench.py`'s timing protocol (graph replay of back-to-back dispatches over
rotating (q, k, v, o) sets, warm-up, measurement window; [`docs/benchmarking.md`](../docs/benchmarking.md))
at the FA shape, with the FA FLOP count. `--kernel-trace` adds a second run under
`rocprofv3 --kernel-trace` and its mean kernel duration over the window, as a cross-check.

```bash
FA_MODULE=fmha_v4 python scripts/fa_kernel_time.py \
  --batch 32 --seqlen 8192 --hq 8 --hk 8 --d 128 --protocol sustained
```

| Flag | Default | Description |
|---|---|---|
| `--batch` / `--seqlen` / `--hq` / `--hk` / `--d` | `1 / 16320 / 64 / 64 / 128` | problem shape; `--hq != --hk` is GQA/MQA |
| `--dtype` | `bf16` | `bf16` or `fp16` |
| `--layout` | `bhsd` | `bhsd` or `bshd` |
| `--protocol` | `quick` | `quick` (1 s + 4 s) or `sustained` (60 s + 30 s); `--warmup-s` / `--window-s` override |
| `--scale-on-q` | `1` | `0` applies `qk_scale` per element inside VEC1 instead of pre-scaling Q |
| `--sets` | rule | override `bench.py`'s rotating-set count (for experiments) |
| `--kernel-trace` | off | add a second run under the kernel trace and its mean over the window (no serialization) |

## fly_kernel_time.py

Times ROCm/FlyDSL's `flash_attn_dualwave_swp` under *this* repo's protocol, which is the only
reason its numbers can share a table with ours. FlyDSL's own benchmark averages a shallower
window, which leaves the kernel in its thermal transient: six consecutive runs of one config
measured 1236.9, 1242.8, 1165.9, 1167.7, 1159.3 and 1157.5 TFLOPS. Same warm-up and window
(`--protocol`), same rotating-set rule, no serialization; FlyDSL's launcher is not known to be
capturable in a CUDA graph, so the dispatches are issued eagerly and the result is the mean
`rocprofv3 --kernel-trace` duration of the dispatches inside the window. Checks the output
against `scaled_dot_product_attention` before timing.

```bash
FLYDSL_ROOT=/path/to/FlyDSL python scripts/fly_kernel_time.py \
  --batch 32 --seqlen 8192 --hq 8 --d 128 --protocol sustained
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
