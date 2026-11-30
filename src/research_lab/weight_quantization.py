"""Issue #10: one fixed GEMV, weight bit width is the only treatment.

Trusted dequantization followed by the SAME FP16 torch.mm in every case.
No fusion, graphs, tuning, model generated code, or shape/group sweeps.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from .cuda_matmul import event_trial
from .experiments import provenance
from .native_cuda import NativeCUDA
from .resources import exclusive_resource
from .telemetry import Monitor, gpu_snapshot
from .workloads import memory_preflight, prepare_cuda, require_idle_gpu

PROTOCOL_ID = 'weight-only-gemv-v1'
K = N = 4096
GROUP = 128
SEED = 17
REPEATS = 100
WARMUPS = 10
FORMATS = ('fp16', 'int8', 'int4')


def validate(payload):
    if set(payload) != {'protocol_id', 'stage'} or payload['protocol_id'] != PROTOCOL_ID:
        raise ValueError('Closed, versioned quantization payload required')
    if payload['stage'] not in ('int8', 'int4'):
        raise ValueError('Unsupported quantization stage')


def inputs():
    rng = np.random.default_rng(SEED)
    a = rng.standard_normal((1, K), dtype=np.float32).astype(np.float16)
    w = rng.standard_normal((K, N), dtype=np.float32).astype(np.float16)
    return a, w


def digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def array_artifact(array):
    """Retain small measured outputs/references, not merely their checksums."""
    path = Path('.research-lab/artifacts/quantization-arrays')/(digest(array)+'.npy')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.save(path,array,allow_pickle=False)
    return {'path':path.as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'array_sha256':digest(array),'shape':list(array.shape),'dtype':str(array.dtype)}


def pack_int4(codes):
    flat = np.asarray(codes).ravel()
    if not np.issubdtype(flat.dtype, np.integer) or np.any(flat < -7) or np.any(flat > 7):
        raise ValueError('Symmetric signed INT4 codes must be integers in [-7,7]')
    nibbles = (flat.astype(np.uint8) & 15)
    packed = nibbles[::2].copy()
    packed[:len(flat)//2] |= nibbles[1::2] << 4
    return packed


def unpack_int4(packed, count):
    if type(count) is not int or count < 0 or packed.dtype != np.uint8 or packed.ndim != 1 or len(packed) != (count+1)//2:
        raise ValueError('Invalid packed INT4 length/dtype/count')
    codes = np.empty(len(packed)*2, dtype=np.int8)
    codes[::2] = packed & 15
    codes[1::2] = packed >> 4
    codes[codes >= 8] -= 16
    return codes[:count]


def quantize_codes(grouped, scales, limit):
    return np.clip(np.rint(grouped / scales[:, None, :]), -limit, limit).astype(np.int8)


def quantize(weights, bits):
    if bits not in (8,4):
        raise ValueError('Only signed INT8 and INT4 are registered')
    if weights.ndim != 2 or weights.shape[0] % GROUP or not np.isfinite(weights).all():
        raise ValueError('Finite K-by-N weights, K divisible by 128 required')
    # Groups run along K independently for each output column, not across columns.
    grouped = weights.astype(np.float32).reshape(-1, GROUP, weights.shape[1])
    limit = (1 << (bits-1))-1
    scales = np.max(np.abs(grouped), axis=1) / np.float32(limit)
    scales[scales == 0] = 1  # Zero groups have exact zero codes, finite metadata.
    codes = quantize_codes(grouped,scales,limit).reshape(weights.shape)
    return (codes.copy() if bits==8 else pack_int4(codes)), scales.astype('<f4')


def dequantize(packed, scales, shape, bits):
    if bits not in (8,4):
        raise ValueError('Unsupported bit width')
    codes = packed.reshape(shape) if bits==8 else unpack_int4(packed,math.prod(shape)).reshape(shape)
    return (codes.reshape(-1, GROUP, shape[1]).astype(np.float32) * scales[:, None, :]).reshape(shape).astype(np.float16)


def errors(actual, reference, threshold):
    x, ref = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    finite = bool(np.isfinite(x).all() and np.isfinite(ref).all())
    if not finite:
        return {'finite': False, 'nan_count': int(np.isnan(x).sum()), 'inf_count': int(np.isinf(x).sum()),
                'max_absolute': None, 'relative_l2': None, 'absolute_percentiles': None,
                'relative_l2_threshold': threshold, 'passed': False}
    diff = np.abs(x-ref)
    norm = float(np.linalg.norm(ref.ravel()))
    relative = float(np.linalg.norm(diff.ravel())) / norm if norm else (0.0 if not diff.any() else None)
    return {'finite': True, 'nan_count': 0, 'inf_count': 0, 'max_absolute': float(diff.max()),
            'relative_l2': relative, 'absolute_percentiles': dict(zip(('p50','p90','p95','p99','p100'),
                [float(v) for v in np.percentile(diff, [50,90,95,99,100])])),
            'relative_l2_threshold': threshold, 'passed': relative is not None and relative <= threshold}


def persist_arrays(name, packed, scales):
    meta = {'format': name, 'shape': [K,N], 'group_size': GROUP, 'group_axis': 0,
            'scale_dtype': 'little-endian-float32' if scales is not None else None,
            'zero_points': None, 'packing': 'two-complement-low-nibble-first' if name=='int4' else 'row-major', 'version': 1}
    header = json.dumps(meta, sort_keys=True, separators=(',', ':')).encode()
    key = digest(packed)
    root = Path('.research-lab/artifacts/quantized-weights')/key
    root.mkdir(parents=True, exist_ok=True)
    (root/'metadata.json').write_bytes(header)
    packed.tofile(root/'weights.bin')
    if scales is not None:
        scales.tofile(root/'scales.bin')
    return {'path': root.as_posix(), 'packed_data_bytes': packed.nbytes,
            'scale_bytes': 0 if scales is None else scales.nbytes, 'zero_point_bytes': 0,
            'metadata_bytes': len(header), 'persistent_disk_bytes': packed.nbytes+(0 if scales is None else scales.nbytes)+len(header),
            'gpu_persistent_weight_bytes': packed.nbytes+(0 if scales is None else scales.nbytes),
            'packed_sha256': key, 'scales_sha256': None if scales is None else digest(scales),
            'metadata_sha256': hashlib.sha256(header).hexdigest(), 'metadata': meta}


def benchmark_quantization(payload):
    validate(payload)
    formats = FORMATS if payload['stage']=='int4' else FORMATS[:2]
    with exclusive_resource('gpu'), exclusive_resource('cpu-experiment'):
        idle = require_idle_gpu()
        torch, backend = prepare_cuda()
        if 'RTX 3060 Laptop' not in backend['device']:
            raise RuntimeError('Protocol fixed to local RTX 3060 Laptop; register a new protocol on another GPU')
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        preflight = memory_preflight(K, 6144, cuda_free=torch.cuda.mem_get_info()[0])
        compiler = NativeCUDA(torch)
        cases = {}
        with Monitor() as monitor:
            try:
                a, w = inputs()
                ref = a.astype(np.float64) @ w.astype(np.float64)
                hosts = {}
                for name in formats:
                    if name == 'fp16':
                        packed, scales, quant_seconds = w, None, None
                    else:
                        start = time.perf_counter()
                        packed, scales = quantize(w, int(name[3:]))
                        quant_seconds = time.perf_counter()-start
                    hosts[name] = (packed, scales)
                    rounded = w if scales is None else dequantize(packed, scales, w.shape, int(name[3:]))
                    cases[name] = {'storage': persist_arrays(name, packed, scales),
                        'cpu_quantize_and_pack_seconds': quant_seconds,
                        'weight_error_vs_original_fp16': errors(rounded, w, .01),
                        'reference_output': a.astype(np.float64) @ rounded.astype(np.float64)}
                source = Path(__file__).with_name('kernels').joinpath('dequantize.cu').read_text()
                spec = importlib.util.find_spec('nvidia.cuda_runtime')
                if spec is None:
                    raise RuntimeError('Matching CUDA development headers required')
                include = Path(next(iter(spec.submodule_search_locations)))/'include'
                major, minor = torch.cuda.get_device_capability()
                functions = {}
                for name in formats[1:]:
                    start = time.perf_counter()
                    functions[name], info = compiler.compile(source, ['--std=c++11',
                        f'--gpu-architecture=compute_{major}{minor}', '--include-path='+str(include),
                        '-DBITS='+name[3:]], entry='dequantize')
                    cases[name]['compiler'] = info
                    cases[name]['compile_seconds'] = time.perf_counter()-start

                def allocate(name):
                    packed, scales = hosts[name]
                    da = torch.empty(a.shape, dtype=torch.float16, device='cuda')
                    dp = torch.empty(packed.shape, dtype=torch.from_numpy(packed).dtype, device='cuda')
                    ds = None if scales is None else torch.empty(scales.shape, dtype=torch.float32, device='cuda')
                    dw = dp if scales is None else torch.empty(w.shape, dtype=torch.float16, device='cuda')
                    out = torch.empty((1,N), dtype=torch.float16, device='cuda')
                    def upload():
                        da.copy_(torch.from_numpy(a)); dp.copy_(torch.from_numpy(packed))
                        if ds is not None: ds.copy_(torch.from_numpy(scales))
                    upload_trial = event_trial(torch, upload)
                    if scales is None:
                        dequant = None
                    else:
                        args = [ct.c_void_p(t.data_ptr()) for t in (dp,ds,dw)]+[ct.c_int(K*N),ct.c_int(N)]
                        dequant = compiler.bind_arguments(functions[name], ((K*N+255)//256,1,1), (256,1,1), args, (dp,ds,dw))
                    def operation():
                        if dequant is not None: dequant()
                        torch.mm(da,dw,out=out)
                    return {'operation': operation, 'dequant': dequant, 'weight': dw, 'output': out,
                            'keepalive': (da,dp,ds,dw,out), 'upload': upload_trial}

                # Isolated per-treatment allocator peaks; other formats are NOT resident here.
                for name in formats:
                    monitor.check(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    buffers = allocate(name)
                    first = event_trial(torch, buffers['operation'])
                    for _ in range(WARMUPS): buffers['operation']()
                    torch.cuda.synchronize()
                    cases[name].update(upload=buffers['upload'], first_call=first,
                        isolated_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        isolated_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        isolated_start_allocated_bytes=before, isolated_live_gpu=gpu_snapshot(),
                        activation_bytes=a.nbytes, output_bytes=N*2,
                        dequant_workspace_bytes=0 if name=='fp16' else w.nbytes)
                    # Validate entire GPU dequantization, not just a sampled output.
                    actual_weight = buffers['weight'].cpu().numpy()
                    expected = w if name=='fp16' else dequantize(*hosts[name], w.shape, int(name[3:]))
                    cases[name]['gpu_dequant_exact_cpu_fp16'] = bool(np.array_equal(actual_weight,expected))
                    del buffers, actual_weight, expected
                    torch.cuda.synchronize()
                torch.cuda.empty_cache()
                # All formats resident for interleaved trials; per-case memory above is isolated.
                buffers = {name: allocate(name) for name in formats}
                for value in buffers.values():
                    for _ in range(WARMUPS): value['operation']()
                torch.cuda.synchronize()
                trials = {name: [] for name in formats}; orders = []
                rng = np.random.default_rng(SEED+1)
                for _ in range(REPEATS):
                    order = list(formats); rng.shuffle(order); orders.append(order)
                    for name in order:
                        monitor.check(); trials[name].append(event_trial(torch,buffers[name]['operation']))
                for name in formats:
                    out = buffers[name]['output'].cpu().numpy()
                    case = cases[name]
                    case['output_sha256'] = digest(out)
                    case['output_artifact'] = array_artifact(out)
                    case['dequantized_weight_reference_output_artifact'] = array_artifact(case['reference_output'])
                    case['output_error_vs_original_fp16_float64'] = errors(out,ref,.02)
                    case['implementation_output_error'] = errors(out,case.pop('reference_output'),.001)
                    case['samples'] = trials[name]
                    samples = [v['cuda_seconds'] for v in trials[name]]
                    case['median_seconds'] = statistics.median(samples)
                    case['p95_seconds'] = sorted(samples)[math.ceil(.95*len(samples))-1]
                    case['median_synchronized_wall_seconds'] = statistics.median(v['synchronized_wall_seconds'] for v in trials[name])
                    case['implementation_passed'] = case['gpu_dequant_exact_cpu_fp16'] and case['implementation_output_error']['passed']
                    case['quality_passed'] = case['weight_error_vs_original_fp16']['passed'] and case['output_error_vs_original_fp16_float64']['passed']
                baseline = buffers['fp16']['output'].cpu().numpy()
                for name in formats:
                    case=cases[name]
                    case['output_error_vs_fp16_cublas'] = errors(buffers[name]['output'].cpu().numpy(),baseline,.02)
                    case['latency_ratio_fp16_over_candidate'] = (cases['fp16']['median_seconds']/case['median_seconds']
                        if case['implementation_passed'] and cases['fp16']['implementation_passed'] else None)
                    case['persistent_compression_ratio'] = cases['fp16']['storage']['persistent_disk_bytes']/case['storage']['persistent_disk_bytes']
                # Diagnostic only, after primary timings: same dequant call timed alone.
                for name in formats[1:]:
                    cases[name]['dequant_only_diagnostic_samples'] = [event_trial(torch,buffers[name]['dequant']) for _ in range(REPEATS)]
                monitor.check()
            finally:
                compiler.close()
        return {'protocol_id': PROTOCOL_ID, 'payload': payload, 'provenance': provenance(),
            'backend': backend, 'gpu_preflight': idle, 'memory_preflight': preflight,
            'controls': {'activation_shape': [1,K], 'weight_shape': [K,N], 'seed': SEED,
                'activation_dtype': 'fp16', 'output_dtype': 'fp16', 'scale_dtype': 'fp32',
                'group_size': GROUP, 'group_axis': 0, 'distribution': 'PCG64 standard_normal float32 then FP16',
                'rounding': 'nearest ties to even; symmetric maxabs / (2**(bits-1)-1); clip signed symmetric range',
                'zero_groups': 'scale=1, all codes zero', 'warmups': WARMUPS, 'repeats': REPEATS,
                'dequant_block': [256,1,1], 'tf32': False, 'fp16_reduced_precision_reduction': False,
                'execution': 'materialize FP16 weights then identical preallocated torch.mm/cuBLAS; no graphs/fusion/tuning',
                'accuracy_thresholds': {'weight_relative_l2': .01, 'output_relative_l2': .02, 'implementation_relative_l2': .001}},
            'inputs_sha256': {'activation': digest(a), 'original_fp16_weight': digest(w)},
            'activation_artifact': array_artifact(a), 'original_reference_artifact': array_artifact(ref),
            'reference': 'full float64 GEMV of identical original FP16 tensors',
            'trial_order': orders, 'cases': cases, 'telemetry': monitor.result(),
            'status': 'measured' if all(c['implementation_passed'] for c in cases.values()) else 'implementation_failed',
            'timing_scope': 'CUDA event interval includes unpack/dequant to FP16 plus cuBLAS dispatch; may include host enqueue gaps. Synchronized wall is prepared-input inference latency. Both exclude setup, upload, D2H, verification; NOT full model latency.',
            'memory_scope': 'Packed data+scales GPU resident; canonical JSON metadata persisted on disk, kernel constants on GPU. Isolated Torch peaks include activation/output/dense dequant workspace and library allocations; reserved is allocator caching, nvidia-smi is device-wide snapshot, not process peak.',
            'energy_per_operation_joules': None}
