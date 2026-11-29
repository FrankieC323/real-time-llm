"""Float32 matmul microbenchmark. Unknown quantities are reported as null."""
from __future__ import annotations
import math
import platform
import statistics
import time
import os
import numpy as np
from .resources import exclusive_resource

def benchmark(size=128, repeat=3, device="cpu", seed=17, allow_large=False):
    if size < 2 or size > 8192 or (size > 4096 and not allow_large):
        raise ValueError("size must be 2-4096 (or <=8192 with allow_large)")
    if not (1 <= repeat <= 20):
        raise ValueError("repeat must be 1-20")
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((size, size), dtype=np.float32)
    b = rng.standard_normal((size, size), dtype=np.float32)
    reference = a.astype(np.float64) @ b.astype(np.float64)
    times = []
    if device == "cpu":
        operation = lambda: a @ b
        operation()
        for _ in range(repeat):
            start = time.perf_counter()
            output = operation()
            times.append(time.perf_counter() - start)
        hardware = platform.processor() or platform.machine()
    elif device == "cuda":
        if os.environ.get("RESEARCH_GPU_EXCLUSIVE") != "1":
            raise RuntimeError(
                "CUDA benchmark blocked: set RESEARCH_GPU_EXCLUSIVE=1 only when "
                "local-model inference and competing GPU work are stopped"
            )
        with exclusive_resource("gpu"):
            try:
                import torch
            except ImportError as e:
                raise RuntimeError("Install PyTorch for CUDA benchmarking") from e
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            torch.backends.cuda.matmul.allow_tf32 = False
            ta = torch.from_numpy(a).to("cuda")
            tb = torch.from_numpy(b).to("cuda")
            _ = ta @ tb
            torch.cuda.synchronize()
            for _ in range(repeat):
                start = time.perf_counter()
                out = ta @ tb
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            output = out.cpu().numpy()
            hardware = torch.cuda.get_device_name(0)
    else:
        raise ValueError("device must be cpu or cuda")
    difference = output.astype(np.float64) - reference
    median = statistics.median(times)
    return {
        "kind": "matmul", "size": size, "dtype": "float32",
        "seed": seed, "device": device, "hardware": hardware, "repeats": repeat,
        "timings_seconds": times, "median_seconds": median,
        "p95_seconds": sorted(times)[math.ceil(.95 * len(times)) - 1],
        "gflops": (2 * size**3 / median) / 1e9,
        "max_abs_error_vs_float64": float(np.max(np.abs(difference))),
        "relative_frobenius_error_vs_float64": float(np.linalg.norm(difference) / max(float(np.linalg.norm(reference)), 1e-30)),
        "peak_memory_mb": None, "energy_joules": None, "model_accuracy": None,
        "notes": "Kernel microbenchmark only; does not measure transfers, end-to-end LLM, memory or energy."
    }
