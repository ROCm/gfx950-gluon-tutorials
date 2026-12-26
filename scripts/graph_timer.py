##############################################################################
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
##############################################################################

"""Kernel time and TFLOPS for every bench.py, by the rules in docs/benchmarking.md.

A bench.py describes its kernel with two functions and hands everything else to this module::

    protocol = graph_timer.protocol_from_args(args)  # 0.25 s + 1 s unless overridden
    sets = graph_timer.make_sets(lambda: dict(a=..., b=..., c=...), fill="randn")
    result = graph_timer.measure(sets, lambda s: matmul(s["a"], s["b"], s["c"]), protocol,
                                 flops=2 * M * N * K, dtype="fp16", label=...)
    graph_timer.print_result(result, args.result_json)

``make_set`` returns one set: every tensor the kernel touches, outputs and scales included.
``launch(s)`` enqueues exactly one dispatch on set ``s``, with no host synchronization and no
allocation (it is captured in a CUDA graph).

The rules, each with what it avoids (docs/benchmarking.md has the measurements):

1. Rotating sets instead of a cache flush (``make_sets``). Dispatch ``i`` uses set ``i % n``, so
   each dispatch finds its data gone from L2 and the 256 MiB last-level cache (MALL) without an
   extra kernel between dispatches. ``n = ceil(256 MiB / set) + 2`` sets are cold in the worst
   access order, and at least 8 sets average out where each allocation lands in memory. A set
   counts every tensor, so outputs rotate too.
2. Graph replay. Dispatches are captured in one CUDA graph of about 20 ms (at least 4 ms) and
   replayed back to back with two replays queued, so no host launch or idle gap sits between
   dispatches and the replay's own cost stays below 0.1%.
3. One 256 MiB read before timing, which writes back the dirty lines that initializing the
   buffers left in the cache.
4. Past the start-up transient. The replays run for a 0.25 s warm-up, then for a 1 s
   measurement window (``WARMUP_S``, ``WINDOW_S``; ``--warmup-s`` and ``--window-s`` change them
   for experiments). The start-up dip is over within ~50 ms and the slower steps a few kernels
   take later within ~0.25 s; a kernel seldom runs back to back for more than a second in a real
   workload, so the slow warming of the board over the following minutes is left out.
5. One event pair around the window. Time per dispatch = window time / dispatches in it (a mean).
   A few more events split the window into segments of about 0.1 s, only to report spread and
   drift; each costs a few microseconds of GPU time per segment.
6. Nothing else in the run: no profiler, no AMD_SERIALIZE_KERNEL, no locked clock. Profilers run
   separately on a dispatch past the warm-up (``profile``).
7. The clock the kernel ran at. The window's per-XCD GFX clock, power, busy time and power-limiter
   time come from the firmware metrics table (``PmMetrics``), and TFLOPS is also given as a
   percentage of the peak at that clock, not at the boost clock.
8. The conditions: input fill, set count and size, GPU (address, serial number), power cap,
   clock policy and versions go into every result, with a pass/fail check per rule.

Timeline mode (``--timeline``, ``timeline``) is the raw view instead of a number: the same graph
replays from an idle GPU for about 2 s, with no CUDA event, under ``rocprofv3 --kernel-trace``;
``scripts/run_timeline.py`` turns the trace into each dispatch's time over the run.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import struct
import threading
import time
from dataclasses import dataclass, field

MIB = 2**20
LLC_MIB = 256  # last-level cache (MALL, "Infinity Cache") of MI300X and MI350/MI355X
MIN_SETS = 8
SET_MEMORY_FRACTION = 0.5  # rotating sets may take up to this share of free device memory
TARGET_REPLAY_MS = 20.0
MIN_REPLAY_MS = 4.0
MIN_DISPATCHES = 16
MAX_DISPATCHES = 4096
FLUSH_READ_MIB = 256
WARMUP_S = 0.25  # replays before the measurement window
WINDOW_S = 1.0  # the measurement window
SEGMENT_S = 0.1  # spread/drift segments inside the window
IN_FLIGHT = 2  # replays queued ahead of the GPU
TIMELINE_S = 2.0  # timeline mode: run length
TIMELINE_IDLE_S = 1.0  # timeline mode: idle time before the first dispatch
TIMELINE_PM_LEAD_S = 0.1  # timeline mode: firmware tables kept from this long before the run
TIMELINE_PM_TAIL_S = 0.05  # ... and after it
PM_POLL_S = 250e-6  # firmware table polling period (the table changes every 1 ms)

# Dense MFMA FLOPs per clock per CU, from the product peak: peak = CUs x clock x this.
# MI355X: 256 CUs x 2.4 GHz x 4096 = 2.5 PFLOPS fp16/bf16, x 8192 = 5.0 fp8, x 16384 = 10.1 MXFP4.
# MI300X: 304 CUs x 2.1 GHz x 2048 = 1.3 PFLOPS fp16/bf16, x 4096 = 2.6 fp8.
FLOPS_PER_CLOCK_PER_CU = {
    "gfx950": {"fp16": 4096, "bf16": 4096, "fp8": 8192, "fp6": 16384, "fp4": 16384},
    "gfx942": {"fp16": 2048, "bf16": 2048, "fp8": 4096},
}


@dataclass(frozen=True)
class Protocol:
    warmup_s: float = WARMUP_S
    window_s: float = WINDOW_S
    timeline: bool = False  # timeline mode: window_s is the run length, nothing is timed


def add_window_args(parser) -> None:
    """Add --warmup-s, --window-s and --sets (a parser or an argument group).

    Scripts that run a ``bench.py`` take these too and pass them on with ``window_cli``.
    """
    parser.add_argument(
        "--warmup-s",
        type=float,
        default=WARMUP_S,
        help=f"warm-up before the window (default {WARMUP_S:g} s; change it only for experiments)",
    )
    parser.add_argument(
        "--window-s",
        type=float,
        default=WINDOW_S,
        help=f"measurement window (default {WINDOW_S:g} s; change it only for experiments)",
    )
    parser.add_argument(
        "--sets",
        type=int,
        default=None,
        help="override the number of rotating sets (for experiments; the result's checks say "
        "whether the count is enough to be cold)",
    )


def window_cli(args) -> list[str]:
    """The ``bench.py`` flags for the ``add_window_args`` options in ``args``."""
    cli = ["--warmup-s", f"{args.warmup_s:g}", "--window-s", f"{args.window_s:g}"]
    return cli + (["--sets", str(args.sets)] if args.sets is not None else [])


def add_timing_args(parser: argparse.ArgumentParser, *, timeline: bool = True) -> None:
    """Add --warmup-s, --window-s, --sets, --timeline and --result-json to a bench.py parser.

    ``timeline=False`` leaves out --timeline, for a script that does not time through ``measure``.
    """
    g = parser.add_argument_group("timing (see docs/benchmarking.md)")
    add_window_args(g)
    if timeline:
        g.add_argument(
            "--timeline",
            type=float,
            nargs="?",
            const=TIMELINE_S,
            default=None,
            metavar="SECONDS",
            help=f"timeline mode: no timing; replay the graph from an idle GPU for SECONDS "
            f"(default {TIMELINE_S:g}) with no CUDA event, for rocprofv3 --kernel-trace "
            "(scripts/run_timeline.py)",
        )
    g.add_argument(
        "--result-json", default=None, help="append each result as one JSON line to this file"
    )


def protocol_from_args(args) -> Protocol:
    seconds = getattr(args, "timeline", None)
    if seconds is not None:
        if seconds <= 0:
            raise ValueError("--timeline must be > 0 seconds")
        return Protocol(0.0, seconds, timeline=True)
    if args.warmup_s < 0 or args.window_s <= 0:
        raise ValueError("--warmup-s must be >= 0 and --window-s > 0")
    return Protocol(args.warmup_s, args.window_s)


# ----------------------------------------------------------------------------------- sets


def cold_sets(set_bytes: int) -> int:
    """Sets that leave a set cold when it comes around again, in the worst access order.

    Between two visits to a set only the other sets pass through the 256 MiB cache, so together
    they must fill it: ceil(256 MiB / set) + 1, plus one for the cases that still kept 1-4% of the
    data (3 for a set of 256 MiB or more).
    """
    return math.ceil(LLC_MIB * MIB / max(1, set_bytes)) + 2


def tensor_bytes(obj) -> int:
    """Bytes of the distinct storages of every tensor in ``obj`` (nested dict/list/tuple)."""
    import torch

    seen = {}

    def walk(o):
        if isinstance(o, torch.Tensor):
            st = o.untyped_storage()
            seen[st.data_ptr()] = st.nbytes()
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)

    walk(obj)
    return sum(seen.values())


@dataclass
class Sets:
    """Rotating sets: ``sets[i]`` is what ``make_set`` returned the i-th time."""

    sets: list
    set_bytes: int
    cold: int  # sets needed to be cold
    target: int  # max(MIN_SETS, cold)
    fill: str
    memory_limited: bool = False
    overridden: bool = False
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.sets)

    def __getitem__(self, i):
        return self.sets[i]


def make_sets(make_set, *, fill: str, n: int | None = None, device=None) -> Sets:
    """Allocate rotating sets: max(8, cold_sets(set)), or ``n`` if given.

    The count is cut toward ``cold_sets`` (never below it) when the sets would take more than half
    of the free device memory; ``fill`` names how the inputs were initialized (e.g. "randn").
    """
    import torch

    first = make_set()
    set_bytes = tensor_bytes(first)
    cold = cold_sets(set_bytes)
    target = max(MIN_SETS, cold)
    limited = False
    if n is None:
        free, _ = torch.cuda.mem_get_info(device)
        fit = int(SET_MEMORY_FRACTION * (free + set_bytes) // max(1, set_bytes))
        n = min(target, max(cold, fit))
        limited = n < target
    elif n < 1:
        raise ValueError("--sets must be >= 1")
    sets = [first] + [make_set() for _ in range(n - 1)]
    return Sets(
        sets, set_bytes, cold, target, fill, limited, overridden=n != target and not limited
    )


# ----------------------------------------------------------------------------------- GPU state


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _hwmon(bdf: str, name: str):
    for p in glob.glob(f"/sys/bus/pci/devices/{bdf}/hwmon/hwmon*/{name}"):
        v = _read(p)
        if v is not None:
            try:
                return int(v) / 1e6
            except ValueError:
                pass
    return None


def gpu_info(device) -> dict:
    """The GPU (name, arch, CUs, PCI address, serial number) and its power and clock settings."""
    import torch

    props = torch.cuda.get_device_properties(device)
    bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    sysfs = f"/sys/bus/pci/devices/{bdf}"
    sclk = None
    od = _read(f"{sysfs}/pp_od_clk_voltage")
    if od and "OD_SCLK:" in od:
        lines = od.split("OD_SCLK:")[1].strip().splitlines()
        mhz = [
            int(x.split(":")[1].strip().lower().replace("mhz", "")) for x in lines[:2] if ":" in x
        ]
        sclk = mhz if len(mhz) == 2 else None
    return {
        "name": props.name,
        "product": _read(f"{sysfs}/product_name"),
        "arch": getattr(props, "gcnArchName", ""),
        "cus": props.multi_processor_count,
        "bdf": bdf,
        "serial": _read(f"{sysfs}/serial_number"),
        "visible_devices": os.environ.get("HIP_VISIBLE_DEVICES")
        or os.environ.get("CUDA_VISIBLE_DEVICES"),
        "power_cap_w": _hwmon(bdf, "power1_cap"),
        "power_cap_default_w": _hwmon(bdf, "power1_cap_default"),
        "perf_level": _read(f"{sysfs}/power_dpm_force_performance_level"),
        "od_sclk_mhz": sclk,
        "driver": _read("/sys/module/amdgpu/version"),
    }


def software_info() -> dict:
    import torch

    info = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
    try:
        import triton

        info["triton"] = triton.__version__
    except ImportError:
        pass
    return info


def run_environment() -> dict:
    """Environment settings that change what a timing measures."""
    serialize = {
        k: os.environ[k]
        for k in (
            "AMD_SERIALIZE_KERNEL",
            "AMD_SERIALIZE_COPY",
            "HIP_LAUNCH_BLOCKING",
            "CUDA_LAUNCH_BLOCKING",
        )
        if os.environ.get(k, "0") not in ("", "0")
    }
    # A profiler registers a tool library with the runtime (rocprofv3 sets ROCP_TOOL_LIBRARIES and
    # preloads librocprofiler-sdk-tool; older tools use HSA_TOOLS_LIB). Profiler settings alone
    # (ROCPROFILER_*, ROCPROF_ATT_LIBRARY_PATH) do not attach anything.
    profiler = [k for k in ("ROCP_TOOL_LIBRARIES", "HSA_TOOLS_LIB") if os.environ.get(k)]
    if "rocprof" in os.environ.get("LD_PRELOAD", ""):
        profiler.append("LD_PRELOAD")
    try:
        with open("/proc/self/maps") as f:
            tools = {
                line.split()[-1].rsplit("/", 1)[-1]
                for line in f
                if any(
                    t in line for t in ("rocprofiler-sdk-tool", "rocprof-sys", "librocprofiler64")
                )
            }
        profiler += sorted(tools)
    except OSError:
        pass
    return {"serialize": serialize, "profiler": profiler}


class PmMetrics:
    """Window averages from the power-management firmware's metrics table (MI300X, MI350/MI355X).

    ``/sys/bus/pci/devices/<bdf>/pm_metrics`` is readable without root. The open-source Linux
    amdgpu driver defines every field:

    * the file is ``struct amdgpu_pm_metrics``: a 16-byte ``struct amdgpu_pmmetrics_header``
      (structure_size, pad, mp1_ip_discovery_version, pmfw_version, pmmetrics_version), then the
      firmware's table, copied as the firmware wrote it (drivers/gpu/drm/amd/include/
      kgd_pp_interface.h; smu_v13_0_6_get_pm_metrics in smu_v13_0_6_ppt.c);
    * the table is defined by the GPU's power-management firmware, so the layout is chosen by the
      MP1 IP version and the table version together (each MP1 numbers its versions separately):
      on MI350/MI355X (MP1 13.0.12) it is ``MetricsTable_t`` in
      drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_12_pmfw.h, versions 0x14 and 0x15; on
      MI300X (MP1 13.0.6) it is ``MetricsTableV0_t`` in smu_v13_0_6_pmfw.h, versions 0xF to
      0x11 (the firmware only appends fields, so these offsets hold across them). Compile
      ``offsetof(<table>, field)`` against the header to check another version. MI300A shares
      MP1 13.0.6, but with firmware up to 0x4556900 it publishes ``MetricsTableV1_t``
      (smu_v13_0_6_get_metrics_version), which is not decoded;
    * units, the same on both: energy in 2^-16 J and the busy accumulator in Q10 (x 1024), as
      smu_v13_0_12_ppt.c converts them; Timestamp in 10 ns (kgd_pp_interface.h); the clock
      accumulator in Q10 (x 1024), confirmed by the counter comparison below.

    The firmware updates the table once per millisecond, as measured ("tick", counted by
    AccumulationCounter), and adds each XCD's GFX clock and the socket's busy percentage to
    running totals, so two reads give exact averages over the time between them. The clock is the
    effective clock, the one the kernel's cycles run at (on MI355X it matches each XCD's GRBM_COUNT
    counter rate to 0.1 MHz; on MI300X, the rate of the GFX clock against the 100 MHz realtime
    clock in an ATT trace to 0.2%), not the firmware's clock limit (GfxclkFrequencyLimit). The
    driver re-reads the table on every read of the file (about 70 us).
    """

    HEADER = struct.Struct("<HHIII")
    # field: (byte offset in MetricsTable_t, struct format)
    LAYOUT_13_0_12 = {
        "acc": (0, "Q"),  # AccumulationCounter: ticks
        "ts": (52, "Q"),  # Timestamp: 10 ns
        "energy": (60, "Q"),  # SocketEnergyAcc: 2^-16 J
        "clkacc": (168, "8Q"),  # GfxclkFrequencyAcc[8]: MHz x 1024 per tick, per XCD
        "busyacc": (384, "Q"),  # SocketGfxBusyAcc: percent x 1024 per tick
        "ppt": (448, "I"),  # PptResidencyAcc: ticks with the power limiter (PPT) active
        "limit": (92, "I"),  # GfxclkFrequencyLimit: MHz x 1024, filtered (see PmSampler)
        "temp": (8, "I"),  # MaxSocketTemperature: degrees C x 1024
    }
    # MetricsTableV0_t: the same fields and units at other offsets, and a 32-bit tick counter
    LAYOUT_13_0_6 = {
        "acc": (0, "I"),  # AccumulationCounter: ticks (wraps after 49.7 days)
        "ts": (52, "Q"),
        "energy": (60, "Q"),
        "clkacc": (180, "8Q"),
        "busyacc": (1288, "Q"),
        "ppt": (1352, "I"),
        "limit": (104, "I"),
        "temp": (4, "I"),
    }
    # (MP1 IP version >> 8, table version): (layout, sizeof the table)
    LAYOUTS = {
        (0x0D000C, 0x14): (LAYOUT_13_0_12, 1284),
        (0x0D000C, 0x15): (LAYOUT_13_0_12, 1284),
        (0x0D0006, 0x0F): (LAYOUT_13_0_6, 2268),
        (0x0D0006, 0x10): (LAYOUT_13_0_6, 2268),
        (0x0D0006, 0x11): (LAYOUT_13_0_6, 2268),
    }

    def __init__(self, bdf: str):
        self.path = f"/sys/bus/pci/devices/{bdf}/pm_metrics"
        self.layout = None
        self.version = None
        self.mp1 = None
        self.pmfw = None
        try:
            raw = self._raw()
            size, _, mp1, pmfw, version = self.HEADER.unpack_from(raw, 0)
            self.version = version
            self.mp1 = ".".join(str((mp1 >> s) & 0xFF) for s in (24, 16, 8))
            self.pmfw = ".".join(str((pmfw >> s) & 0xFF) for s in (24, 16, 8, 0))
            layout, table_bytes = self.LAYOUTS.get((mp1 >> 8, version), (None, 0))
            old_mi300a = (
                mp1 >> 8 == 0x0D0006
                and pmfw <= 0x4556900
                and "MI300A" in (_read(f"/sys/bus/pci/devices/{bdf}/product_name") or "")
            )
            if layout and size >= self.HEADER.size + table_bytes and not old_mi300a:
                self.layout = layout
                self.acc_mod = 2 ** (8 * struct.calcsize(layout["acc"][1]))
        except (OSError, struct.error):
            pass

    @property
    def ok(self) -> bool:
        return self.layout is not None

    def _raw(self) -> bytes:
        fd = os.open(self.path, os.O_RDONLY)
        try:
            return os.read(fd, 4096)
        finally:
            os.close(fd)

    def read(self):
        if not self.ok:
            return None
        b = self._raw()
        out = {}
        for key, (off, fmt) in self.layout.items():
            v = struct.unpack_from("<" + fmt, b, self.HEADER.size + off)
            out[key] = v if len(v) > 1 else v[0]
        out["acc_mod"] = self.acc_mod
        return out

    @staticmethod
    def average(r0, r1) -> dict | None:
        if r0 is None or r1 is None:
            return None
        ticks = (r1["acc"] - r0["acc"]) % r1["acc_mod"]  # the counter wraps
        if not ticks:
            return None
        seconds = (r1["ts"] - r0["ts"]) * 1e-8
        xcd = [(c1 - c0) / ticks / 1024 for c0, c1 in zip(r0["clkacc"], r1["clkacc"])]
        return {
            "power_w": (r1["energy"] - r0["energy"]) * 2.0**-16 / seconds,
            "clock_mhz": statistics.fmean(xcd),
            "clock_mhz_xcd": xcd,
            "busy_pct": (r1["busyacc"] - r0["busyacc"]) / 1024 / ticks,
            "power_limited_pct": 100.0 * ((r1["ppt"] - r0["ppt"]) % 2**32) / ticks,
            "ticks": ticks,
        }


def trace_clock_ns() -> int:
    """Host time on the clock of rocprofv3's timestamps (CLOCK_BOOTTIME), in ns.

    Kernel-trace timestamps are on KFD's system clock (ktime_get_boottime_ns), and rocprofiler-sdk
    reads CLOCK_BOOTTIME too. It runs with time.monotonic_ns but also counts the time the host was
    suspended, so the two differ on a host that has been suspended since boot.
    """
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


class PmSampler:
    """Every firmware metrics table (one per 1 ms tick) over a stretch of time, on the host clock.

    A thread reads the table every ``period_s`` (each read is an SMU message of about 70 us) and
    keeps the first read that returns each new table: that table was published after the
    previous read started and before this read ended. A line host = a + b * Timestamp (the
    firmware's 10 ns clock) through those intervals places every table to about +-0.2 ms. Two
    consecutive tables give one tick's averages (``PmMetrics.average``), plus the tick's own
    clock limit: the published GfxclkFrequencyLimit was measured to follow y <- 0.99 y + 0.01 x per
    tick, so the limit the firmware set in a tick is x = (y1 - 0.99 y0) / 0.01. Host time is
    ``trace_clock_ns``, the clock of rocprofv3's kernel trace.
    """

    EMA = 0.01  # weight of the newest tick in the table's filtered fields

    def __init__(self, pm: PmMetrics, period_s: float = PM_POLL_S):
        self.pm, self.period = pm, period_s
        self.tables = []  # (earliest_ns, latest_ns, table)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        last, prev_t0 = None, None
        while not self._stop.is_set():
            t0 = trace_clock_ns()
            r = self.pm.read()
            t1 = trace_clock_ns()
            if r["acc"] != last:
                if prev_t0 is not None:
                    self.tables.append((prev_t0, t1, r))
                last = r["acc"]
            prev_t0 = t0
            time.sleep(self.period)

    def stop(self) -> dict | None:
        """Stop and return one entry per tick (lists, host ns), or None with too few tables."""
        self._stop.set()
        self._thread.join()
        rows = self.tables
        if len(rows) < 3:
            return None
        x = [r["ts"] - rows[0][2]["ts"] for _, _, r in rows]
        mid = [(lo + hi) / 2 for lo, hi, _ in rows]
        mx, my = statistics.fmean(x), statistics.fmean(mid)
        b = sum((xi - mx) * (yi - my) for xi, yi in zip(x, mid)) / sum((xi - mx) ** 2 for xi in x)
        off_lo = max(lo - b * xi for (lo, _, _), xi in zip(rows, x))
        off_hi = min(hi - b * xi for (_, hi, _), xi in zip(rows, x))
        a = (off_lo + off_hi) / 2 if off_lo <= off_hi else my - b * mx
        host = [a + b * xi for xi in x]
        keys = ("t_start_ns", "t_end_ns", "ticks", "clock_mhz", "clock_min_mhz", "clock_max_mhz")
        keys += ("limit_mhz", "power_w", "busy_pct", "ppt_pct", "temp_c")
        out = {k: [] for k in keys}
        for i in range(1, len(rows)):
            r0, r1 = rows[i - 1][2], rows[i][2]
            w = PmMetrics.average(r0, r1)
            if w is None:
                continue
            y0, y1 = r0["limit"] / 1024, r1["limit"] / 1024
            limit = (y1 - (1 - self.EMA) * y0) / self.EMA if w["ticks"] == 1 else None
            xcd = w["clock_mhz_xcd"]
            vals = (int(host[i - 1]), int(host[i]), w["ticks"], w["clock_mhz"], min(xcd), max(xcd))
            vals += (limit, w["power_w"], w["busy_pct"], w["power_limited_pct"], r1["temp"] / 1024)
            for k, v in zip(keys, vals):
                out[k].append(round(v, 2) if isinstance(v, float) else v)
        out["placement_us"] = round((off_hi - off_lo) / 2 / 1e3, 1)  # half-width; < 0 if loose
        out["missed_ticks"] = sum(t - 1 for t in out["ticks"])
        return out


def peak_tflops(arch: str, dtype: str | None, cus: int, clock_mhz: float | None):
    """Dense MFMA peak at ``clock_mhz``, or None when the arch/dtype/clock is unknown."""
    per_cu = FLOPS_PER_CLOCK_PER_CU.get(arch.split(":")[0], {}).get(dtype or "")
    if not per_cu or not clock_mhz:
        return None
    return cus * clock_mhz * 1e6 * per_cu / 1e12


# ----------------------------------------------------------------------------------- timing


def _capture(launch, sets, n, stream):
    import torch

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for i in range(n):
            launch(sets[i % len(sets)])
    return g


def _flush_dirty_lines(device):
    """Read 256 MiB so the cache writes back what initialization and compilation left dirty."""
    import torch

    buf = torch.empty(FLUSH_READ_MIB * MIB // 4, dtype=torch.int32, device=device)
    buf.sum()
    torch.cuda.synchronize(device)
    del buf


def measure(
    sets: Sets, launch, protocol: Protocol, *, flops=None, dtype=None, label="", device=None
) -> dict:
    """Time ``launch`` back to back by graph replay over ``sets``. Returns a result dict.

    ``dtype`` names the MFMA input type ("fp16", "bf16", "fp8", "fp4") for the peak at clock.
    A timeline protocol runs ``timeline`` instead.
    """
    import torch

    if protocol.timeline:
        return timeline(
            sets, launch, protocol.window_s, flops=flops, dtype=dtype, label=label, device=device
        )
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    gpu = gpu_info(device)
    n_sets = len(sets)

    # One dispatch per set outside the graph: compiles the kernel and touches every set.
    for s in sets.sets:
        launch(s)
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device)
    # Dispatch time from the second replay of a short graph: only to size the real graph.
    n0 = n_sets * math.ceil(MIN_DISPATCHES / n_sets)
    g0 = _capture(launch, sets, n0, stream)
    with torch.cuda.stream(stream):
        g0.replay()
        s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record()
        g0.replay()
        e0.record()
    e0.synchronize()
    est_us = s0.elapsed_time(e0) * 1e3 / n0
    del g0
    d = min(MAX_DISPATCHES, max(MIN_DISPATCHES, math.ceil(TARGET_REPLAY_MS * 1e3 / est_us)))
    d = n_sets * math.ceil(d / n_sets)  # a multiple of the sets: each replay continues the rotation
    allocs = torch.cuda.memory_stats(device).get("allocation.all.allocated", 0)
    graph = _capture(launch, sets, d, stream)
    allocs = torch.cuda.memory_stats(device).get("allocation.all.allocated", 0) - allocs
    torch.cuda.synchronize(device)

    pm = PmMetrics(gpu["bdf"])
    env = run_environment()
    _flush_dirty_lines(device)

    queue = []  # flow-control events of the queued replays

    def replay():
        graph.replay()
        e = torch.cuda.Event()
        e.record()
        queue.append(e)
        if len(queue) > IN_FLIGHT:
            queue.pop(0).synchronize()  # keep the host at most IN_FLIGHT replays ahead

    def mark():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    with torch.cuda.stream(stream):
        t0 = time.monotonic()
        while time.monotonic() - t0 < protocol.warmup_s:
            replay()
        marks = [(mark(), 0)]  # (event, replays before it in the window)
        # Queue the window's first replay before waiting, so the GPU stays busy while the host
        # reads the table and launches the next one.
        replay()
        replays = 1
        marks[0][0].synchronize()  # the window starts when the GPU gets here
        pm0, w0 = pm.read(), trace_clock_ns()
        seg_start = w0
        while True:
            now = trace_clock_ns()
            if (now - w0) / 1e9 >= protocol.window_s:
                break
            if (now - seg_start) / 1e9 >= SEGMENT_S:
                marks.append((mark(), replays))
                seg_start = now
            replay()
            replays += 1
        marks.append((mark(), replays))
    marks[-1][0].synchronize()
    pm1, w1 = pm.read(), trace_clock_ns()
    torch.cuda.synchronize(device)

    window_ms = marks[0][0].elapsed_time(marks[-1][0])
    time_us = window_ms * 1e3 / (replays * d)
    seg_us = [
        a.elapsed_time(b) * 1e3 / ((rb - ra) * d)
        for (a, ra), (b, rb) in zip(marks, marks[1:])
        if rb > ra
    ]
    half = len(seg_us) // 2
    drift = (
        (statistics.fmean(seg_us[half:]) / statistics.fmean(seg_us[:half]) - 1) * 100
        if half
        else 0.0
    )
    pmw = PmMetrics.average(pm0, pm1) or {}
    clock = pmw.get("clock_mhz")
    peak = peak_tflops(gpu["arch"], dtype, gpu["cus"], clock)
    tflops = flops / (time_us * 1e-6) / 1e12 if flops else None
    result = {
        "label": label,
        "time_us": time_us,
        "tflops": tflops,
        "flops": flops,
        "dtype": dtype,
        "peak_tflops_at_clock": peak,
        "pct_of_peak_at_clock": 100 * tflops / peak if (tflops and peak) else None,
        "power_w": pmw.get("power_w"),
        "clock_mhz": clock,
        "clock_mhz_xcd": pmw.get("clock_mhz_xcd"),
        "busy_pct": pmw.get("busy_pct"),
        "power_limited_pct": pmw.get("power_limited_pct"),
        "segment_us": seg_us,
        "segment_min_us": min(seg_us) if seg_us else time_us,
        "segment_max_us": max(seg_us) if seg_us else time_us,
        "drift_pct": drift,
        "warmup_s": protocol.warmup_s,
        "window_s": protocol.window_s,
        "window_gpu_s": window_ms / 1e3,
        "replays": replays,
        "dispatches_per_replay": d,
        "replay_ms": window_ms / replays,
        "allocations_in_graph": allocs,
        "estimate_us": est_us,
        # the kernel's dispatches before the warm-up replays: one per set, two sizing replays
        "dispatches_before_warmup": n_sets + 2 * n0,
        "sets": n_sets,
        "set_mib": sets.set_bytes / MIB,
        "sets_cold": sets.cold,
        "sets_target": sets.target,
        "sets_memory_limited": sets.memory_limited,
        "fill": sets.fill,
        "pm_table": {"mp1": pm.mp1, "version": pm.version, "pmfw": pm.pmfw, "decoded": pm.ok},
        "window_trace_ns": [w0, w1],  # trace_clock_ns
        "gpu": gpu,
        "software": software_info(),
        "environment": env,
    }
    result["checks"] = checks(result)
    return result


def timeline(
    sets: Sets,
    launch,
    seconds: float = TIMELINE_S,
    *,
    flops=None,
    dtype=None,
    label="",
    device=None,
    idle_s: float = TIMELINE_IDLE_S,
) -> dict:
    """Replay ``launch`` back to back for about ``seconds`` from an idle GPU, untimed.

    The raw view of what ``measure`` averages: run it under ``rocprofv3 --kernel-trace``
    (``scripts/run_timeline.py``) and each dispatch's start and end come from the trace. Same sets
    and graph as ``measure``, but no CUDA event anywhere: the graph is sized from the host clock,
    every replay is queued at once, and one synchronize ends the run. Before the first replay the
    GPU sits idle for ``idle_s``, so every kernel's run starts from the same idle state and shows
    the start-up transient (docs/benchmarking.md section 4). The returned dict (``mode`` =
    "timeline") gives the run's ``run_trace_ns``, on ``trace_clock_ns`` (rocprofv3's clock), which
    selects the run's dispatches from the trace.
    """
    import torch

    device = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    gpu = gpu_info(device)
    n_sets = len(sets)
    for s in sets.sets:  # compiles the kernel and touches every set
        launch(s)
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device)

    def host_time(g):  # host seconds around one replay, after one replay to warm it
        with torch.cuda.stream(stream):
            g.replay()
        torch.cuda.synchronize(device)
        t = time.perf_counter()
        with torch.cuda.stream(stream):
            g.replay()
        torch.cuda.synchronize(device)
        return time.perf_counter() - t

    # Size the graph from a short one, and the replay count from the graph itself, so the run
    # comes out near ``seconds`` (host time includes the launch, which only matters for sizing).
    n0 = n_sets * math.ceil(MIN_DISPATCHES / n_sets)
    g0 = _capture(launch, sets, n0, stream)
    est_us = host_time(g0) * 1e6 / n0
    del g0
    d = min(MAX_DISPATCHES, max(MIN_DISPATCHES, math.ceil(TARGET_REPLAY_MS * 1e3 / est_us)))
    d = n_sets * math.ceil(d / n_sets)
    graph = _capture(launch, sets, d, stream)
    replay_s = host_time(graph)
    replays = max(1, math.ceil(seconds / replay_s))

    pm = PmMetrics(gpu["bdf"])
    env = run_environment()
    _flush_dirty_lines(device)
    # Every 1 ms firmware table from shortly before the run to shortly after it (PmSampler),
    # unless TIMELINE_PM=0 (run_timeline.py run --no-pm): kernel time only, no polling thread.
    sample = os.environ.get("TIMELINE_PM", "1") != "0"
    sampler = PmSampler(pm) if pm.ok and sample else None
    lead = min(TIMELINE_PM_LEAD_S, idle_s)
    time.sleep(idle_s - lead)
    if sampler:
        sampler.start()
    time.sleep(lead)

    pm0, t0 = pm.read(), trace_clock_ns()
    with torch.cuda.stream(stream):
        for _ in range(replays):
            graph.replay()
    torch.cuda.synchronize(device)
    pm1, t1 = pm.read(), trace_clock_ns()
    pmw = PmMetrics.average(pm0, pm1) or {}
    pm_ticks = None
    if sampler:
        time.sleep(TIMELINE_PM_TAIL_S)
        pm_ticks = sampler.stop()
    return {
        "mode": "timeline",
        "label": label,
        "flops": flops,
        "dtype": dtype,
        "timeline_s": seconds,
        "idle_before_s": idle_s,
        "run_s": (t1 - t0) / 1e9,
        "run_trace_ns": [t0, t1],
        "replays": replays,
        "dispatches_per_replay": d,
        "dispatches": replays * d,
        "estimate_us": replay_s * 1e6 / d,
        "power_w": pmw.get("power_w"),
        "clock_mhz": pmw.get("clock_mhz"),
        "clock_mhz_xcd": pmw.get("clock_mhz_xcd"),
        "busy_pct": pmw.get("busy_pct"),
        "power_limited_pct": pmw.get("power_limited_pct"),
        "sets": n_sets,
        "set_mib": sets.set_bytes / MIB,
        "sets_cold": sets.cold,
        "fill": sets.fill,
        "pm_table": {"mp1": pm.mp1, "version": pm.version, "pmfw": pm.pmfw, "decoded": pm.ok},
        "pm_ticks": pm_ticks,
        "gpu": gpu,
        "software": software_info(),
        "environment": env,
    }


def checks(r: dict) -> list[dict]:
    """One pass/fail entry per rule (docs/benchmarking.md), so a result shows how it was taken."""
    gpu, env = r["gpu"], r["environment"]
    out = []

    def add(rule, ok, detail):
        out.append({"rule": rule, "ok": bool(ok), "detail": detail})

    add(
        "cold sets",
        r["sets"] >= r["sets_cold"],
        f"{r['sets']} sets of {r['set_mib']:.0f} MiB, {r['sets_cold']} needed to be cold",
    )
    add(
        "at least 8 sets",
        r["sets"] >= MIN_SETS,
        f"{r['sets']} sets" + (" (memory-limited)" if r["sets_memory_limited"] else ""),
    )
    # A launch that allocates its output allocates once per dispatch while capturing, and the
    # graph's memory pool then hands every dispatch the same buffer: the output does not rotate.
    allocs, d = r["allocations_in_graph"], r["dispatches_per_replay"]
    add(
        "outputs in the sets",
        allocs < d,
        f"{allocs} allocations while capturing {d} dispatches"
        + (
            ": the launch allocates its output, so every dispatch writes one buffer"
            if allocs >= d
            else ""
        ),
    )
    add(
        "graph of at least 4 ms",
        r["replay_ms"] >= MIN_REPLAY_MS,
        f"{r['dispatches_per_replay']} dispatches, {r['replay_ms']:.1f} ms per replay",
    )
    add(
        "warm-up before the window",
        r["warmup_s"] >= WARMUP_S,
        f"{r['warmup_s']:g} s warm-up (rule: {WARMUP_S:g} s), {r['window_gpu_s']:.2f} s window",
    )
    add("no serialization", not env["serialize"], ", ".join(env["serialize"]) or "none set")
    add("no profiler attached", not env["profiler"], ", ".join(env["profiler"]) or "none found")
    level_ok = gpu["perf_level"] in (None, "auto")
    cap_ok = gpu["power_cap_w"] is None or gpu["power_cap_w"] == gpu["power_cap_default_w"]
    add(
        "clock and power not locked",
        level_ok and cap_ok,
        f"perf level {gpu['perf_level']}, SCLK range {gpu['od_sclk_mhz']} MHz, power cap "
        f"{gpu['power_cap_w']} W (default {gpu['power_cap_default_w']} W)",
    )
    if r["busy_pct"] is not None:
        add("GPU busy through the window", r["busy_pct"] >= 99.0, f"{r['busy_pct']:.1f}% busy")
    add(
        "clock measured",
        r["clock_mhz"] is not None,
        f"firmware table version {r['pm_table']['version']} (MP1 {r['pm_table']['mp1']})"
        + ("" if r["pm_table"]["decoded"] else " not decoded (MI300X and MI350/MI355X are)"),
    )
    return out


def print_result(result: dict, result_json: str | None = None) -> None:
    """A summary, the failed checks, then ``RESULT <json>`` for scripts (run_perf_table.py, ...).

    A timeline result prints ``TIMELINE <json>`` instead (scripts/run_timeline.py reads it).
    """
    r = result
    if r.get("mode") == "timeline":
        line = (
            f"[{r['label']}] timeline: {r['replays']} replays x {r['dispatches_per_replay']} "
            f"dispatches in {r['run_s']:.2f} s after {r['idle_before_s']:g} s idle, no timing"
        )
        if not r["environment"]["profiler"]:
            line += " (no profiler attached: run it under scripts/run_timeline.py)"
        print(line, flush=True)
        print("TIMELINE " + json.dumps(r), flush=True)
        if result_json:
            with open(result_json, "a") as f:
                f.write(json.dumps(r) + "\n")
        return
    parts = [f"[{r['label']}] {r['time_us']:.2f} us/dispatch"]
    if r.get("tflops"):
        parts[0] += f", {r['tflops']:.1f} TFLOPS"
        if r.get("pct_of_peak_at_clock"):
            parts[0] += f" ({r['pct_of_peak_at_clock']:.1f}% of peak at the measured clock)"
    if r.get("clock_mhz") is not None:
        xcd = r["clock_mhz_xcd"]
        parts.append(
            f"clock {r['clock_mhz']:.0f} MHz (XCDs {min(xcd):.0f}-{max(xcd):.0f}), "
            f"{r['power_w']:.0f} W, busy {r['busy_pct']:.0f}%, "
            f"power-limited {r['power_limited_pct']:.0f}% of the window"
        )
    parts.append(
        f"segments {r['segment_min_us']:.2f}-{r['segment_max_us']:.2f} us, drift "
        f"{r['drift_pct']:+.2f}%; {r['replays']} replays x {r['dispatches_per_replay']} dispatches "
        f"in {r['window_gpu_s']:.2f} s after {r['warmup_s']:g} s warm-up"
    )
    parts.append(
        f"{r['sets']} sets x {r['set_mib']:.0f} MiB ({r['fill']}); GPU {r['gpu']['bdf']} "
        f"s/n {r['gpu']['serial']}"
    )
    failed = [c for c in r["checks"] if not c["ok"]]
    parts.append(
        "checks: all " + str(len(r["checks"])) + " passed"
        if not failed
        else "CHECKS FAILED: " + "; ".join(f"{c['rule']} ({c['detail']})" for c in failed)
    )
    print("\n    ".join(parts), flush=True)
    print("RESULT " + json.dumps(r), flush=True)
    if result_json:
        with open(result_json, "a") as f:
            f.write(json.dumps(r) + "\n")


def parse_results(text: str) -> list[dict]:
    """The RESULT lines of a bench.py run's output."""
    return [json.loads(line[7:]) for line in text.splitlines() if line.startswith("RESULT ")]


def parse_timelines(text: str) -> list[dict]:
    """The TIMELINE lines of a bench.py --timeline run's output."""
    return [json.loads(line[9:]) for line in text.splitlines() if line.startswith("TIMELINE ")]


# ----------------------------------------------------------------------------------- profilers


def profile(sets: Sets, launch, warmup_dispatches: int, iters: int) -> None:
    """Eager dispatches for an external profiler (rocprofv3 --pmc / --kernel-trace).

    Issues ``warmup_dispatches`` and then ``iters`` dispatches back to back, set ``i % n`` for
    dispatch ``i``; the first warm-up dispatch compiles the kernel. No timing is taken: a profiler
    changes the gaps between dispatches, so its run is not the timed run. ATT does not use this
    mode: it traces a dispatch of the timed run itself (``att_dispatch``).
    """
    import torch

    for i in range(warmup_dispatches + iters):
        launch(sets[i % len(sets)])
    torch.cuda.synchronize()


def att_dispatch(result: dict, checks: int = 1) -> int:
    """The kernel's dispatch number (1-based) in about the middle of a timed run's window.

    For ATT's ``kernel_iteration_range``: run the same bench.py command (same arguments, so the
    same sets and graph) under ``rocprofv3 --att`` and trace this dispatch, so the trace is taken
    in the back-to-back state the window measures. ``result`` is the RESULT of a timed run;
    ``checks`` the dispatches bench.py issues before timing (its correctness check). Only the
    traced dispatch is serialized: the GPU idles for some 100 us before it, too short to leave the
    power-limited state, so the clock in the trace is within a few percent of the window's.
    """
    at_s = result["warmup_s"] + result["window_s"] / 2
    ahead = math.ceil(at_s * 1e6 / result["time_us"])
    return checks + result["dispatches_before_warmup"] + ahead + 1


def trace_window_stats(csv_path: str, kernel: str, t0_ns: int, t1_ns: int):
    """Mean and median kernel-trace duration (us) of ``kernel`` dispatches that start in [t0, t1].

    rocprofv3 timestamps are on ``trace_clock_ns``'s clock, so a RESULT's ``window_trace_ns``
    selects the dispatches of the measurement window. Returns (mean_us, median_us, count). The
    trace has a floor of about 4 us; use it for kernels longer than that.
    """
    import csv

    durations = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if kernel in row["Kernel_Name"]:
                start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
                if t0_ns <= start <= t1_ns:
                    durations.append((end - start) / 1e3)
    if not durations:
        return None, None, 0
    return statistics.fmean(durations), statistics.median(durations), len(durations)
