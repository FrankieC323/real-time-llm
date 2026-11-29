"""Local measured telemetry and conservative preflight checks; unknowns stay null."""
from __future__ import annotations

import csv
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import uuid


def host_memory():
    if os.name == "nt":
        from ctypes import wintypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (key, ctypes.c_ulonglong) for key in ("total", "available", "page_total", "page_available",
                                                     "virtual_total", "virtual_available", "extended")]
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (key, ctypes.c_size_t) for key in ("peak_rss", "rss", "pool_peak", "pool", "nonpool_peak",
                                                 "nonpool", "pagefile", "peak_pagefile")]
        status, counters = MemoryStatus(), Counters()
        status.length = ctypes.sizeof(status)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        available = kernel.GlobalMemoryStatusEx(ctypes.byref(status))
        measured = psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), ctypes.sizeof(counters))
        return {"available_bytes": status.available if available else None,
                "total_bytes": status.total if available else None,
                "rss_bytes": counters.rss if measured else None,
                "process_lifetime_peak_rss_bytes": counters.peak_rss if measured else None,
                "cpu_temperature_c": None}
    try:
        import resource
        from pathlib import Path
        values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        resident = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        return {"available_bytes": int(values["MemAvailable"].split()[0])*1024,
                "total_bytes": int(values["MemTotal"].split()[0])*1024,
                "rss_bytes": int(resident["VmRSS"].split()[0])*1024,
                "process_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                "cpu_temperature_c": None}
    except (OSError, KeyError, ImportError):
        return dict.fromkeys(("available_bytes", "total_bytes", "rss_bytes", "process_lifetime_peak_rss_bytes", "cpu_temperature_c"))


GPU_FIELDS = ("name", "driver_version", "memory.total", "memory.used", "utilization.gpu",
              "temperature.gpu", "power.draw", "power.limit", "clocks.sm", "clocks.mem", "pstate")


def gpu_snapshot():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
                                 "--format=csv,noheader,nounits", "--id=0"],
                                capture_output=True, text=True, timeout=5, check=True)
        row = next(csv.reader(io.StringIO(result.stdout)))
        values = {}
        for key, value in zip(GPU_FIELDS, row):
            value = value.strip()
            try:
                values[key] = float(value) if key not in ("name", "driver_version", "pstate") else value
            except ValueError:
                values[key] = None
        return {"at_monotonic": time.perf_counter(), "values": values, "raw_csv": result.stdout.strip()}
    except (OSError, subprocess.SubprocessError, StopIteration) as exc:
        return {"at_monotonic": time.perf_counter(), "values": {}, "error": str(exc)}


def check_limits(snapshot, *, require_gpu=False):
    values = snapshot["values"]
    temperature, power = values.get("temperature.gpu"), values.get("power.draw")
    if require_gpu and temperature is None:
        raise RuntimeError("CUDA stopped: GPU temperature telemetry is unavailable")
    if temperature is not None and temperature >= 80:
        raise RuntimeError("Resource stop: GPU temperature reached 80 C")
    if power is not None and power > 75:
        raise RuntimeError("Resource stop: measured GPU power exceeds the 75 W campaign cap")


class Monitor:
    def __init__(self):
        self.samples = []
        self.stopped = threading.Event()
        self.thread = None
        self.failure = None
        self.log_path = Path(".research-lab/artifacts/telemetry") / f"monitor-{uuid.uuid4().hex}.json"

    def sample(self):
        gpu = gpu_snapshot()
        self.samples.append({"gpu": gpu, "host": host_memory()})
        try:
            check_limits(gpu)
        except RuntimeError as exc:
            self.failure = str(exc)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        pending = self.log_path.with_suffix(".tmp")
        pending.write_text(json.dumps({"samples": self.samples, "resource_failure": self.failure}), encoding="utf-8")
        pending.replace(self.log_path)

    def check(self):
        if self.failure:
            raise RuntimeError(self.failure)

    def __enter__(self):
        self.sample()
        self.check()
        def poll():
            while not self.stopped.wait(.5):
                self.sample()
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join(timeout=6)
        self.sample()

    def result(self):
        power = [(s["gpu"]["at_monotonic"], s["gpu"]["values"].get("power.draw")) for s in self.samples]
        energy = None
        if len(power) >= 2 and all(p is not None for _, p in power):
            energy = sum((t1-t0)*(p0+p1)/2 for (t0,p0),(t1,p1) in zip(power,power[1:]))
        return {"samples": self.samples, "sampling_interval_seconds": .5,
                "raw_log": self.log_path.as_posix(),
                "gpu_board_energy_joules_sampled": energy, "cpu_energy_joules": None,
                "notes": "GPU board energy is trapezoidal sampled power including idle/other activity, not process energy. RSS peak is process-lifetime. Sampling adds overhead; CUDA events are recorded separately."}
