"""Bounded same-semantics numerical baselines and a controlled local Qwen fixture.

None of these workloads purport to reconstruct the unprovided historical code.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import time
from urllib.request import Request, build_opener, HTTPRedirectHandler

import numpy as np

from .experiments import provenance
from .resources import exclusive_resource
from .telemetry import Monitor, check_limits, gpu_snapshot, host_memory

SIZES = (128, 512, 1024, 2048, 4096, 8000)
FIXTURE_PROTOCOL_ID = "controlled-qwen-numeric-fixture-v2"
BASELINE_PROTOCOL = {
    "id": "dense-matmul-breakdown-f32-v2", "operation": "C=A@B; alpha=1 beta=0",
    "dtype": "float32", "distribution": "numpy.default_rng(PCG64).standard_normal",
    "cpu_threads": 1, "tf32": False, "warmups": 1,
    "allocation_scope": "host output and all GPU input/output tensors before any transfer",
    "h2d_scope": "blocking copy API into preallocated device input buffers; includes dispatch",
    "d2h_scope": "blocking copy API into preallocated host output; includes dispatch",
    "output": "complete float32 matrix, NPY serialization hashed without retaining output bytes",
    "trial_scope": "prepared input copy, allocation, transfers, synchronized compute, output serialization and correctness; excludes RNG/reference/backend setup",
    "cpu_compute_scope": "preallocated NumPy matmul API wall time",
    "cuda_compute_scope": "preallocated torch.mm CUDA events plus separate synchronized host wall time",
    "historical_comparability": False,
}


def positive_int(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be {low}-{high}")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_):
        raise RuntimeError("Local Ollama redirects are prohibited")


def local_request(endpoint, payload=None, timeout=60):
    if endpoint not in ("tags", "ps", "chat", "show", "version"):
        raise ValueError("Unregistered Ollama endpoint")
    request = Request("http://127.0.0.1:11434/api/" + endpoint,
                      data=json.dumps(payload).encode() if payload is not None else None,
                      headers={"Content-Type": "application/json"})
    with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
        raw = response.read(2**20 + 1)
    if len(raw) > 2**20:
        raise ValueError("Oversized Ollama response")
    return json.loads(raw)


def require_idle_gpu():
    if os.environ.get("RESEARCH_GPU_EXCLUSIVE") != "1":
        raise RuntimeError("Set RESEARCH_GPU_EXCLUSIVE=1 only after stopping competing GPU work")
    snapshot = gpu_snapshot()
    check_limits(snapshot, require_gpu=True)
    # Inspect actual residency as well as taking the cooperating file lock.
    if local_request("ps", timeout=5).get("models"):
        raise RuntimeError("CUDA blocked: Ollama still has resident models")
    values = snapshot["values"]
    if values.get("memory.used") is None or values["memory.used"] > 512 or values.get("utilization.gpu", 100) > 5:
        raise RuntimeError("CUDA blocked: GPU is busy or idle/residency telemetry unavailable")
    return snapshot


def prepare_cuda():
    start = time.perf_counter()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.init()
    torch.cuda.synchronize()
    return torch, {"initialization_seconds": time.perf_counter()-start,
                   "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                   "device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0))}


def memory_preflight(size, memory_mb, *, available=None, cuda_free=None):
    # Includes input copies, host output, temporary high precision and serialization
    # buffers; GPU memory is budgeted separately. This is an estimate, not RSS.
    estimated = 128*2**20 + 64*size*size
    available = host_memory()["available_bytes"] if available is None else available
    if estimated > memory_mb*2**20 or available is None or estimated*1.5 > available:
        raise RuntimeError("Host memory preflight failed before matrix allocation")
    gpu_estimate = 512*2**20 + 12*size*size
    if cuda_free is not None and gpu_estimate > cuda_free*.7:
        raise RuntimeError("VRAM preflight failed before matrix allocation")
    return {"estimated_host_bytes": estimated, "available_host_bytes": available,
            "estimated_cuda_bytes": gpu_estimate if cuda_free is not None else None,
            "available_cuda_bytes": cuda_free}


def projection64(matrix, vectors):
    result = np.empty((matrix.shape[0], vectors.shape[1]), dtype=np.float64)
    for start in range(0, len(matrix), 128):
        result[start:start+128] = matrix[start:start+128].astype(np.float64) @ vectors
    return result


def reference_setup(a, b, seed):
    if len(a) <= 1024:
        return {"mode": "full_float64", "reference": a.astype(np.float64) @ b.astype(np.float64)}
    rng = np.random.default_rng(seed + 101)
    rows = np.sort(rng.choice(len(a), size=32, replace=False))
    vectors = rng.choice([-1., 1.], size=(len(a), 4))
    return {"mode": "sampled_rows_and_random_projection", "rows": rows,
            "reference": a[rows].astype(np.float64) @ b.astype(np.float64),
            "vectors": vectors, "projection": projection64(a, projection64(b, vectors)),
            "probe_seed": seed+101}


def correctness(a, b, output, reference):
    selected = output if reference["mode"] == "full_float64" else output[reference["rows"]]
    difference = selected.astype(np.float64) - reference["reference"]
    absolute = float(np.linalg.norm(difference))
    relative = absolute / max(float(np.linalg.norm(reference["reference"])), 1e-30)
    max_error = float(np.max(np.abs(difference)))
    full = reference["mode"] == "full_float64"
    projection_residual = None
    if not full:
        residual = projection64(output, reference["vectors"]) - reference["projection"]
        projection_residual = float(np.linalg.norm(residual)/max(float(np.linalg.norm(reference["projection"])), 1e-30))
    finite = bool(np.isfinite(output).all())
    return {"mode": reference["mode"], "finite": finite,
            "absolute_frobenius_error": absolute if full else None,
            "relative_frobenius_error": relative if full else None,
            "max_abs_error": max_error if full else None,
            "sampled_absolute_frobenius_error": None if full else absolute,
            "sampled_relative_frobenius_error": None if full else relative,
            "sampled_max_abs_error": None if full else max_error,
            "sampled_rows": None if full else reference["rows"].tolist(),
            "projection_relative_residual": projection_residual,
            "probe_seed": reference.get("probe_seed"), "projection_vectors": None if full else 4,
            "relative_threshold": 1e-4,
            "passed": finite and math.isfinite(relative) and relative <= 1e-4 and
                      (projection_residual is None or (math.isfinite(projection_residual) and projection_residual <= 1e-4)),
            "limitation": None if full else "Sampled rows/projections do not certify every output element; full-matrix errors remain null"}


class HashWriter:
    def __init__(self):
        self.digest = hashlib.sha256()
        self.length = 0

    def write(self, data):
        self.digest.update(data)
        self.length += len(data)
        return len(data)


def serialize_output(output):
    sink = HashWriter()
    np.lib.format.write_array(sink, output, allow_pickle=False)
    return {"format": "npy", "sha256": sink.digest.hexdigest(), "bytes": sink.length,
            "retention": "streamed to SHA256 sink; complete output not retained"}


def numerical_trial(a, b, reference, torch=None):
    start = time.perf_counter()
    aa, bb = a.copy(), b.copy()
    phases = {"input_copy_marshalling_seconds": time.perf_counter()-start}
    stamp = time.perf_counter()
    output = np.empty_like(a)
    if torch is not None:
        ta, tb = [torch.empty(a.shape, dtype=torch.float32, device="cuda") for _ in range(2)]
        device_output = torch.empty(a.shape, dtype=torch.float32, device="cuda")
        host_output = torch.from_numpy(output)
    phases["array_allocation_seconds"] = time.perf_counter()-stamp
    phases["h2d_seconds"], phases["d2h_seconds"], phases["cuda_event_seconds"] = None, None, None
    if torch is not None:
        stamp = time.perf_counter()
        ta.copy_(torch.from_numpy(aa))
        tb.copy_(torch.from_numpy(bb))
        torch.cuda.synchronize()
        phases["h2d_seconds"] = time.perf_counter()-stamp
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        stamp = time.perf_counter()
        begin.record()
        torch.mm(ta, tb, out=device_output)
        end.record()
        torch.cuda.synchronize()
        phases["compute_wall_seconds"] = time.perf_counter()-stamp
        phases["cuda_event_seconds"] = begin.elapsed_time(end)/1000
        stamp = time.perf_counter()
        host_output.copy_(device_output)
        torch.cuda.synchronize()
        phases["d2h_seconds"] = time.perf_counter()-stamp
    else:
        stamp = time.perf_counter()
        np.matmul(aa, bb, out=output)
        phases["compute_wall_seconds"] = time.perf_counter()-stamp
    stamp = time.perf_counter()
    serialized = serialize_output(output)
    phases["output_serialization_seconds"] = time.perf_counter()-stamp
    stamp = time.perf_counter()
    errors = correctness(a, b, output, reference)
    phases["correctness_seconds"] = time.perf_counter()-stamp
    phases["prepared_pipeline_seconds"] = time.perf_counter()-start
    return {"phases": phases, "correctness": errors, "output": serialized}


def baseline(payload):
    if set(payload) != {"size", "device", "seed", "repeat", "memory_mb", "protocol_id"} or payload.get("protocol_id") != BASELINE_PROTOCOL["id"]:
        raise ValueError("Invalid numerical baseline payload")
    size, device, seed, repeat, memory_mb = (payload[k] for k in ("size", "device", "seed", "repeat", "memory_mb"))
    if type(size) is not int or size not in SIZES or device not in ("cpu", "cuda"):
        raise ValueError("Unsupported size/device")
    positive_int(seed, 0, 2**32-102, "seed")
    positive_int(repeat, 3, 10, "repeat")
    positive_int(memory_mb, 256, 8192, "memory_mb")
    with exclusive_resource("gpu"), exclusive_resource("cpu-experiment"):
        idle = require_idle_gpu() if device == "cuda" else gpu_snapshot()
        torch, backend = prepare_cuda() if device == "cuda" else (None, {"implementation": "numpy.matmul out=", "initialization_seconds": None})
        preflight = memory_preflight(size, memory_mb, cuda_free=torch.cuda.mem_get_info()[0] if torch else None)
        if torch:
            torch.cuda.reset_peak_memory_stats()
        with Monitor() as monitor:
            stamp = time.perf_counter()
            rng = np.random.default_rng(seed)
            a = rng.standard_normal((size, size), dtype=np.float32)
            b = rng.standard_normal((size, size), dtype=np.float32)
            generation = time.perf_counter()-stamp
            input_hashes = [hashlib.sha256(memoryview(x).cast("B")).hexdigest() for x in (a,b)]
            stamp = time.perf_counter()
            reference = reference_setup(a, b, seed)
            reference_seconds = time.perf_counter()-stamp
            monitor.check()
            first = numerical_trial(a,b,reference,torch)
            # Warm the complete declared pipeline, not a different operation.
            for _ in range(BASELINE_PROTOCOL["warmups"]):
                monitor.check()
                numerical_trial(a,b,reference,torch)
            trials = []
            for _ in range(repeat):
                monitor.check()
                trials.append(numerical_trial(a,b,reference,torch))
            allocated = torch.cuda.max_memory_allocated() if torch else None
            reserved = torch.cuda.max_memory_reserved() if torch else None
        monitor.check()
        phases = trials[0]["phases"]
        medians = {key: statistics.median(t["phases"][key] for t in trials)
                   for key in phases if all(t["phases"][key] is not None for t in trials)}
        eligible = {k:v for k,v in medians.items() if k not in ("prepared_pipeline_seconds", "cuda_event_seconds")}
        return {"protocol": BASELINE_PROTOCOL, "payload": payload, "provenance": provenance(),
                "backend": backend, "gpu_preflight": idle, "memory_preflight": preflight,
                "input_sha256": input_hashes, "input_generation_seconds": generation,
                "reference_setup_seconds": reference_seconds, "first_call": first,
                "trials": trials, "phase_medians_seconds": medians,
                "dominant_measured_phase": max(eligible, key=eligible.get),
                "torch_peak_allocated_bytes": allocated, "torch_peak_reserved_bytes": reserved,
                "telemetry": monitor.result(), "historical_speedup": None,
                "status": "measured" if all(t["correctness"]["passed"] for t in [first,*trials]) else "correctness_failed"}


def read_fixture(path):
    path = Path(path)
    if path.stat().st_size > 65536:
        raise ValueError("Fixture too large")
    raw = path.read_bytes()
    fixture = json.loads(raw)
    if (set(fixture) != {"id", "operation", "dtype", "seed", "A", "B", "system"}
            or fixture["operation"] != "matmul" or fixture["dtype"] != "float32"
            or not isinstance(fixture["system"], str) or len(fixture["system"]) > 2000):
        raise ValueError("Unsupported fixture schema")
    positive_int(fixture["seed"], 0, 2**32-1, "seed")
    a, b = np.asarray(fixture["A"], dtype=np.float32), np.asarray(fixture["B"], dtype=np.float32)
    if (a.ndim != 2 or b.shape != a.shape or a.shape[0] != a.shape[1] or not 2 <= len(a) <= 8
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Fixture requires finite square 2-8 matrices")
    return raw, fixture, a, b


def local_model_metadata(model):
    if model != "qwen2.5:3b":
        raise ValueError("Controlled fixture permits only the explicitly installed qwen2.5:3b; no cloud model")
    matches = [m for m in local_request("tags")["models"] if m.get("name") == model]
    if not matches or matches[0].get("remote_host") or matches[0].get("remote_model"):
        raise RuntimeError("Required model is not an installed local model")
    metadata = local_request("show", {"model": model})
    if metadata.get("remote_host") or not metadata.get("details", {}).get("parameter_size", "").startswith("3"):
        raise RuntimeError("Model identity is not a verified local 3B model")
    return {"tag": matches[0], "details": metadata.get("details"), "model_info": metadata.get("model_info"),
            "ollama_version": local_request("version"), "template_sha256": hashlib.sha256(metadata.get("template", "").encode()).hexdigest()}


def parse_product(value, shape):
    if not isinstance(value, dict) or set(value) != {"product"}:
        raise ValueError("Model must return only the product matrix")
    data = value["product"]
    if (not isinstance(data, list) or len(data) != shape[0]
            or any(not isinstance(row, list) or len(row) != shape[1] for row in data)
            or any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e20 for row in data for x in row)):
        raise ValueError("Invalid numeric product; no code or expressions accepted")
    return np.array(data, dtype=np.float32)


def fixture_trial(path, backend, *, model=None, torch=None, keep_alive=120):
    stamp = time.perf_counter()
    start = stamp
    raw, fixture, a, b = read_fixture(path)
    phases = {"input_parse_allocation_seconds": time.perf_counter()-stamp}
    response, request = None, None
    if backend == "qwen":
        stamp = time.perf_counter()
        shape = len(a)
        request = {"model": model, "stream": False, "keep_alive": keep_alive,
                   "messages": [{"role": "system", "content": fixture["system"]},
                                {"role": "user", "content": json.dumps({"A": fixture["A"], "B": fixture["B"]}, separators=(",", ":"))}],
                   "format": {"type": "object", "additionalProperties": False, "required": ["product"],
                              "properties": {"product": {"type": "array", "minItems": shape, "maxItems": shape,
                                  "items": {"type": "array", "minItems": shape, "maxItems": shape, "items": {"type": "number"}}}}},
                   "options": {"seed": fixture["seed"], "temperature": 0, "num_ctx": 2048, "num_predict": 128}}
        phases["request_marshalling_seconds"] = time.perf_counter()-stamp
        stamp = time.perf_counter()
        response = local_request("chat", request)
        phases["model_http_wall_seconds"] = time.perf_counter()-stamp
        # Server durations are nested diagnostics, not additive wall-time phases.
        stamp = time.perf_counter()
        try:
            output = parse_product(json.loads(response["message"]["content"]), a.shape)
            parse_error = None
        except (ValueError, TypeError, KeyError) as exc:
            output, parse_error = None, str(exc)
        phases["model_output_parse_seconds"] = time.perf_counter()-stamp
    else:
        stamp = time.perf_counter()
        output = np.empty_like(a)
        if torch:
            aa,bb = [torch.empty(a.shape,dtype=torch.float32,device="cuda") for _ in range(2)]
            device_output = torch.empty(a.shape,dtype=torch.float32,device="cuda")
            host_output = torch.from_numpy(output)
        phases["array_allocation_seconds"] = time.perf_counter()-stamp
        if torch:
            stamp = time.perf_counter()
            aa.copy_(torch.from_numpy(a))
            bb.copy_(torch.from_numpy(b))
            torch.cuda.synchronize()
            phases["h2d_seconds"] = time.perf_counter()-stamp
        stamp = time.perf_counter()
        if torch:
            torch.mm(aa, bb, out=device_output)
            torch.cuda.synchronize()
        else:
            np.matmul(a,b,out=output)
        phases["compute_wall_seconds"] = time.perf_counter()-stamp
        if torch:
            stamp = time.perf_counter()
            host_output.copy_(device_output)
            torch.cuda.synchronize()
            phases["d2h_seconds"] = time.perf_counter()-stamp
        parse_error = None
    stamp = time.perf_counter()
    serialized = json.dumps({"product": output.tolist()}, separators=(",", ":"), allow_nan=False) if output is not None else None
    phases["output_json_serialization_seconds"] = time.perf_counter()-stamp
    phases["application_latency_seconds"] = time.perf_counter()-start
    stamp = time.perf_counter()
    accuracy = correctness(a,b,output,reference_setup(a,b,fixture["seed"])) if output is not None else {"passed": False, "reason": parse_error}
    phases["verification_seconds"] = time.perf_counter()-stamp
    phases["verified_end_to_end_seconds"] = time.perf_counter()-start
    additive = {k:v for k,v in phases.items() if k not in ("application_latency_seconds", "verified_end_to_end_seconds")}
    return {"phases": phases, "correctness": accuracy, "fixture_sha256": hashlib.sha256(raw).hexdigest(),
            "output_json": serialized, "request": request, "raw_response": response,
            "dominant_measured_phase": max(additive,key=additive.get),
            "server_diagnostics_seconds": {key: response[key]/1e9 for key in
                ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")
                if response and type(response.get(key)) in (int,float)},
            "parse_error": parse_error}


def controlled_fixture(payload):
    if set(payload) != {"fixture", "backend", "repeat", "model", "protocol_id"} or payload.get("protocol_id") != FIXTURE_PROTOCOL_ID:
        raise ValueError("Invalid controlled fixture payload")
    path, backend, repeat, model = (payload[k] for k in ("fixture", "backend", "repeat", "model"))
    if backend not in ("cpu", "cuda", "qwen"):
        raise ValueError("Unknown fixture backend")
    positive_int(repeat, 3, 5, "repeat")
    _, fixture, _, _ = read_fixture(path)
    with exclusive_resource("gpu"), exclusive_resource("cpu-experiment"):
        idle = require_idle_gpu() if backend in ("cuda", "qwen") else gpu_snapshot()
        metadata = local_model_metadata(model) if backend == "qwen" else None
        torch, cuda = prepare_cuda() if backend == "cuda" else (None,None)
        if torch:
            torch.cuda.reset_peak_memory_stats()
        with Monitor() as monitor:
            try:
                first = fixture_trial(path,backend,model=model,torch=torch)
                resident_during = local_request("ps") if backend == "qwen" else None
                trials = []
                for _ in range(repeat):
                    monitor.check()
                    trials.append(fixture_trial(path,backend,model=model,torch=torch))
            finally:
                if backend == "qwen":
                    local_request("chat", {"model": model, "messages": [], "keep_alive": 0}, timeout=30)
        monitor.check()
        keys = trials[0]["phases"]
        medians = {k: statistics.median(t["phases"][k] for t in trials) for k in keys}
        return {"protocol": {"id": FIXTURE_PROTOCOL_ID, "operation": "complete C=A@B",
                    "dtype": "float32", "fixture_id": fixture["id"], "llm_role": "generate numeric result, never code",
                    "scope": "application input file parsing through complete canonical JSON output; verification timed separately and also included in verified end-to-end",
                    "original_workload_reproduced": False, "repeat": repeat,
                    "warmups": "first request reported separately; subsequent requests are warm-cache trials"},
                "backend": backend, "payload": payload, "provenance": provenance(), "model": metadata,
                "cuda": cuda, "gpu_preflight": idle, "first_call": first, "trials": trials,
                "ollama_resident_during": resident_during,
                "phase_medians_seconds": medians, "telemetry": monitor.result(),
                "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch else None,
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch else None,
                "ollama_resident_after": local_request("ps").get("models") if backend == "qwen" else None,
                "historical_speedup": None,
                "status": "measured" if all(t["correctness"]["passed"] for t in [first,*trials]) else "correctness_failed"}


def execute_workload(kind, payload):
    if kind == "numerical_baseline":
        return baseline(payload)
    if kind == "qwen_fixture":
        return controlled_fixture(payload)
    raise ValueError("Unregistered workload kind")


def compare_measurements(first, second):
    """Compare correct equivalent workloads only; never the unverified historical report."""
    invalid = {"status": "inconclusive", "reason": "Missing, incorrect or mathematically incompatible measurements",
               "latency_ratio": None, "historical_speedup": None}
    try:
        if first["status"] != "measured" or second["status"] != "measured" or first["protocol"] != second["protocol"]:
            return invalid
        for key in ("commit_sha", "hardware", "os", "python", "numpy", "source_sha256"):
            value = first["provenance"].get(key)
            if not value or value != second["provenance"].get(key):
                return invalid
        if first["protocol"]["id"] == BASELINE_PROTOCOL["id"]:
            if first["input_sha256"] != second["input_sha256"]:
                return invalid
            for key in ("size", "seed", "repeat"):
                if first["payload"][key] != second["payload"][key]:
                    return invalid
            metric = "prepared_pipeline_seconds"
        else:
            if first["first_call"]["fixture_sha256"] != second["first_call"]["fixture_sha256"]:
                return invalid
            metric = "verified_end_to_end_seconds"
        for result in (first,second):
            if not result["provenance"].get("commit_sha") or not all(t["correctness"]["passed"] for t in [result["first_call"],*result["trials"]]):
                return invalid
        values = [r["phase_medians_seconds"][metric] for r in (first,second)]
        if not all(math.isfinite(v) and v > 0 for v in values):
            return invalid
        return {"status": "compared", "metric": metric, "latency_ratio": values[0]/values[1],
                "scope": "First measured median / second; includes declared pipeline and verification only, no historical comparison",
                "historical_speedup": None}
    except (KeyError,TypeError,ValueError,ZeroDivisionError):
        return invalid
