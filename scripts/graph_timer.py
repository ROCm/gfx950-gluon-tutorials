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
   access order (2 when one set is 256 MiB or more), and at least 8 sets average out where each
   allocation lands in memory. A set counts every tensor, so outputs rotate too.
2. Graph replay. Dispatches are captured in one CUDA graph of about 20 ms (at least 4 ms) and
   replayed back to back with two replays queued, so no host launch or idle gap sits between
   dispatches and the replay's own cost stays below 0.1%.
3. One 256 MiB read before timing, which writes back the dirty lines that initializing the
   buffers left in the cache.
4. Steady state. The replays run for a warm-up time, then for a measurement window
   (``--protocol``: ``quick`` = 1 s + 4 s, ``sustained`` = 60 s + 30 s).
5. One event pair around the window. Time per dispatch = window time / dispatches in it (a mean).
   A few more events split the window into segments of about 0.5 s, only to report spread and
   drift; each costs a few microseconds of GPU time per segment.
6. Nothing else in the run: no profiler, no AMD_SERIALIZE_KERNEL, no locked clock. Profilers run
   separately on a dispatch past the warm-up (``profile``).
7. The clock the kernel ran at. The window's per-XCD GFX clock, power, busy time and power-limiter
   time come from the firmware metrics table (``PmMetrics``), and TFLOPS is also given as a
   percentage of the peak at that clock, not at the boost clock.
8. The conditions: input fill, set count and size, GPU (address, serial number), power cap,
   clock policy and versions go into every result, with a pass/fail check per rule.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import struct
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
SEGMENT_S = 0.5
IN_FLIGHT = 2  # replays queued ahead of the GPU

# Dense MFMA FLOPs per clock per CU, from the product peak: peak = CUs x clock x this.
# MI355X: 256 CUs x 2.4 GHz x 4096 = 2.5 PFLOPS fp16/bf16, x 8192 = 5.0 fp8, x 16384 = 10.1 MXFP4.
# MI300X: 304 CUs x 2.1 GHz x 2048 = 1.3 PFLOPS fp16/bf16, x 4096 = 2.6 fp8.
FLOPS_PER_CLOCK_PER_CU = {
    "gfx950": {"fp16": 4096, "bf16": 4096, "fp8": 8192, "fp6": 16384, "fp4": 16384},
    "gfx942": {"fp16": 2048, "bf16": 2048, "fp8": 4096},
}


@dataclass(frozen=True)
class Protocol:
    name: str
    warmup_s: float
    window_s: float


PROTOCOLS = {
    "quick": Protocol("quick", 1.0, 4.0),
    "sustained": Protocol("sustained", 60.0, 30.0),
}
DEFAULT_PROTOCOL = "quick"


def add_timing_args(parser: argparse.ArgumentParser) -> None:
    """Add --protocol, --warmup-s, --window-s, --sets and --result-json to a bench.py parser."""
    g = parser.add_argument_group("timing (see docs/benchmarking.md)")
    g.add_argument(
        "--protocol",
        choices=sorted(PROTOCOLS),
        default=DEFAULT_PROTOCOL,
        help="quick: 1 s warm-up + 4 s window (A/B work); sustained: 60 s + 30 s (published "
        f"numbers). Default: {DEFAULT_PROTOCOL}",
    )
    g.add_argument("--warmup-s", type=float, default=None, help="override the warm-up time")
    g.add_argument("--window-s", type=float, default=None, help="override the window length")
    g.add_argument(
        "--sets",
        type=int,
        default=None,
        help="override the number of rotating sets (for experiments; the result's checks say "
        "whether the count is enough to be cold)",
    )
    g.add_argument(
        "--result-json", default=None, help="append each result as one JSON line to this file"
    )


def protocol_from_args(args) -> Protocol:
    p = PROTOCOLS[args.protocol]
    warmup = p.warmup_s if args.warmup_s is None else args.warmup_s
    window = p.window_s if args.window_s is None else args.window_s
    if warmup < 0 or window <= 0:
        raise ValueError("--warmup-s must be >= 0 and --window-s > 0")
    name = p.name if (warmup, window) == (p.warmup_s, p.window_s) else "custom"
    return Protocol(name, warmup, window)


# ----------------------------------------------------------------------------------- sets


def cold_sets(set_bytes: int) -> int:
    """Sets that leave a set cold when it comes around again, in the worst access order.

    Between two visits to a set only the other sets pass through the 256 MiB cache, so together
    they must fill it: ceil(256 MiB / set) + 1, plus one for the cases that still kept 1-4% of the
    data. One set of 256 MiB or more is cold with 2.
    """
    if set_bytes >= LLC_MIB * MIB:
        return 2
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
    """Window averages from the power-management firmware's metrics table (MI350/MI355X).

    ``/sys/bus/pci/devices/<bdf>/pm_metrics`` is readable without root. Every field follows from
    the open-source Linux amdgpu driver:

    * the file is ``struct amdgpu_pm_metrics``: a 16-byte ``struct amdgpu_pmmetrics_header``
      (structure_size, pad, mp1_ip_discovery_version, pmfw_version, pmmetrics_version), then the
      firmware's table (drivers/gpu/drm/amd/include/kgd_pp_interface.h);
    * on MI350/MI355X (MP1 13.0.12) the table is ``MetricsTable_t`` in
      drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_12_pmfw.h, versions 0x14 and 0x15 have
      the offsets below (compile ``offsetof(MetricsTable_t, field)`` against the header to check
      another version);
    * units as smu_v13_0_12_ppt.c converts them: energy in 2^-16 J, Timestamp in 10 ns, clock and
      busy accumulators in Q10 (x 1024).

    The firmware updates the table once per millisecond ("tick", counted by AccumulationCounter)
    and adds each XCD's GFX clock and the socket's busy percentage to running totals, so two reads
    give exact averages over the time between them. The clock is the effective clock, the one the
    kernel's cycles run at (it matches each XCD's GRBM_COUNT counter rate to 0.1 MHz), not the
    power limiter's target. The driver re-reads the table on every read of the file (about 70 us).
    """

    HEADER = struct.Struct("<HHIII")
    # field: (byte offset in MetricsTable_t, struct format)
    LAYOUT_13_0_12 = {
        "acc": (0, "Q"),  # AccumulationCounter: ticks
        "ts": (52, "Q"),  # Timestamp: 10 ns
        "energy": (60, "Q"),  # SocketEnergyAcc: 2^-16 J
        "clkacc": (168, "8Q"),  # GfxclkFrequencyAcc[8]: MHz x 1024 per tick, per XCD
        "busyacc": (384, "Q"),  # SocketGfxBusyAcc: percent x 1024 per tick
        "ppt": (448, "I"),  # PptResidencyAcc: ticks with the PPT power limiter active
    }
    LAYOUTS = {0x14: LAYOUT_13_0_12, 0x15: LAYOUT_13_0_12}
    TABLE_BYTES = 1284

    def __init__(self, bdf: str):
        self.path = f"/sys/bus/pci/devices/{bdf}/pm_metrics"
        self.layout = None
        self.version = None
        self.pmfw = None
        try:
            raw = self._raw()
            size, _, _, pmfw, version = self.HEADER.unpack_from(raw, 0)
            self.version = version
            self.pmfw = ".".join(str((pmfw >> s) & 0xFF) for s in (24, 16, 8, 0))
            if version in self.LAYOUTS and size >= self.HEADER.size + self.TABLE_BYTES:
                self.layout = self.LAYOUTS[version]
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
        return out

    @staticmethod
    def average(r0, r1) -> dict | None:
        if r0 is None or r1 is None or r1["acc"] <= r0["acc"]:
            return None
        ticks = r1["acc"] - r0["acc"]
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
    """
    import torch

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
        marks[0][0].synchronize()  # the window starts when the GPU gets here
        pm0, w0 = pm.read(), time.monotonic_ns()
        replays, seg_start = 0, w0
        while True:
            replay()
            replays += 1
            now = time.monotonic_ns()
            if (now - w0) / 1e9 >= protocol.window_s:
                break
            if (now - seg_start) / 1e9 >= SEGMENT_S:
                marks.append((mark(), replays))
                seg_start = now
        marks.append((mark(), replays))
    marks[-1][0].synchronize()
    pm1, w1 = pm.read(), time.monotonic_ns()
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
        "protocol": protocol.name,
        "warmup_s": protocol.warmup_s,
        "window_s": protocol.window_s,
        "window_gpu_s": window_ms / 1e3,
        "replays": replays,
        "dispatches_per_replay": d,
        "replay_ms": window_ms / replays,
        "allocations_in_graph": allocs,
        "estimate_us": est_us,
        "sets": n_sets,
        "set_mib": sets.set_bytes / MIB,
        "sets_cold": sets.cold,
        "sets_target": sets.target,
        "sets_memory_limited": sets.memory_limited,
        "fill": sets.fill,
        "pm_table": {"version": pm.version, "pmfw": pm.pmfw, "decoded": pm.ok},
        "window_monotonic_ns": [w0, w1],
        "gpu": gpu,
        "software": software_info(),
        "environment": env,
    }
    result["checks"] = checks(result)
    return result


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
        r["warmup_s"] >= 1.0,
        f"{r['warmup_s']:g} s warm-up, {r['window_gpu_s']:.2f} s window ({r['protocol']})",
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
        f"firmware table version {r['pm_table']['version']}"
        + ("" if r["pm_table"]["decoded"] else " not decoded (MI350/MI355X only)"),
    )
    return out


def print_result(result: dict, result_json: str | None = None) -> None:
    """A summary, the failed checks, then ``RESULT <json>`` for scripts (run_perf_table.py, ...)."""
    r = result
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
        f"in {r['window_gpu_s']:.2f} s after {r['warmup_s']:g} s warm-up ({r['protocol']})"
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


# ----------------------------------------------------------------------------------- profilers


def profile(sets: Sets, launch, warmup_dispatches: int, iters: int) -> None:
    """Eager dispatches for an external profiler (rocprofv3 --pmc / --att / --kernel-trace).

    Issues ``warmup_dispatches`` and then ``iters`` dispatches back to back, set ``i % n`` for
    dispatch ``i``; the first warm-up dispatch compiles the kernel. With a bench.py correctness
    check in front, the first dispatch after the warm-up is that kernel's dispatch number
    ``checks + warmup_dispatches + 1`` (1-based), which is what an ATT ``kernel_iteration_range``
    has to name to trace a dispatch in the back-to-back state. No timing is taken: a profiler
    changes the gaps between dispatches, so its run is not the timed run.
    """
    import torch

    for i in range(warmup_dispatches + iters):
        launch(sets[i % len(sets)])
    torch.cuda.synchronize()


def warmup_dispatches_for(seconds: float, dispatch_us: float) -> int:
    """Dispatches that keep the GPU busy for ``seconds`` at ``dispatch_us`` each."""
    return max(0, math.ceil(seconds * 1e6 / max(dispatch_us, 1e-3)))


def trace_window_stats(csv_path: str, kernel: str, t0_ns: int, t1_ns: int):
    """Mean and median kernel-trace duration (us) of ``kernel`` dispatches that start in [t0, t1].

    rocprofv3 timestamps share time.monotonic_ns's clock, so a RESULT's ``window_monotonic_ns``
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
