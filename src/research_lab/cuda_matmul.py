"""Fixed native-kernel registry and correctness-gated cuBLAS comparisons."""
from __future__ import annotations
import importlib.util
import hashlib
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np
from .native_cuda import NativeCUDA
from .experiments import provenance
from .resources import exclusive_resource
from .telemetry import Monitor
from .workloads import require_idle_gpu,prepare_cuda,memory_preflight,reference_setup,correctness,serialize_output

PROTOCOL_ID='native-matmul-v1'
REGISTRY={
 'naive-strided':(0,16,(16,16,1),1024),
 'naive-coalesced':(1,16,(16,16,1),1024),
 'shared8':(2,8,(8,8,1),2048),
 'shared16':(2,16,(16,16,1),4096),
 'shared32':(2,32,(32,32,1),4096),
 'register32x8':(3,32,(32,8,1),4096),
}
TOLERANCES={'fp32':1e-4,'fp16':1e-3,'bf16':1e-2,'tf32_allowed':1e-3}


def validate(payload):
    if set(payload)!={'size','dtype','repeat','seed','protocol_id'} or payload['protocol_id']!=PROTOCOL_ID:
        raise ValueError('Invalid/version-mismatched kernel payload')
    if type(payload['size']) is not int or payload['size'] not in (17,33,65,128,257,512,1024,2048,4096,8000):
        raise ValueError('Unsupported matrix size')
    if payload['dtype'] not in TOLERANCES:
        raise ValueError('Unsupported precision')
    if type(payload['repeat']) is not int or not 3<=payload['repeat']<=20:
        raise ValueError('repeat must be 3-20')
    if type(payload['seed']) is not int or not 0<=payload['seed']<2**32-102:
        raise ValueError('Invalid seed')


def quality(a,b,out,reference,tolerance):
    result=correctness(a,b,out,reference)
    relative=result['relative_frobenius_error'] if result['mode']=='full_float64' else result['sampled_relative_frobenius_error']
    residual=result['projection_relative_residual']
    result['relative_threshold']=tolerance
    result['passed']=result['finite'] and math.isfinite(relative) and relative<=tolerance and (residual is None or (math.isfinite(residual) and residual<=tolerance))
    for key,value in list(result.items()):
        if type(value) is float and not math.isfinite(value):result[key]=None
    return result


def event_trial(torch,operation):
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize();wall=time.perf_counter();begin.record();operation();end.record();end.synchronize()
    return {'cuda_seconds':begin.elapsed_time(end)/1000,'synchronized_wall_seconds':time.perf_counter()-wall}


def benchmark_kernels(payload):
    validate(payload)
    n,dtype,repeat,seed=(payload[k] for k in ('size','dtype','repeat','seed'))
    with exclusive_resource('gpu'),exclusive_resource('cpu-experiment'):
        idle=require_idle_gpu();torch,backend=prepare_cuda()
        properties=torch.cuda.get_device_properties(0)
        backend.update(multiprocessors=properties.multi_processor_count,total_memory=properties.total_memory,
                       shared_memory_per_block=getattr(properties,'shared_memory_per_block',None))
        if dtype=='bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 is not supported on this device')
        if dtype=='tf32_allowed':
            if os.environ.get('NVIDIA_TF32_OVERRIDE')=='0':
                raise RuntimeError('TF32 experiment is blocked by NVIDIA_TF32_OVERRIDE=0')
            torch.set_float32_matmul_precision('high');torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        target={'fp32':torch.float32,'fp16':torch.float16,'bf16':torch.bfloat16,'tf32_allowed':torch.float32}[dtype]
        preflight=memory_preflight(n,6144,cuda_free=torch.cuda.mem_get_info()[0])
        compiler=None
        with Monitor() as monitor:
            start=time.perf_counter();rng=np.random.default_rng(seed)
            original_a=rng.standard_normal((n,n),dtype=np.float32);original_b=rng.standard_normal((n,n),dtype=np.float32)
            generation=time.perf_counter()-start
            start=time.perf_counter();host_a=torch.from_numpy(original_a).to(dtype=target);host_b=torch.from_numpy(original_b).to(dtype=target)
            quantization=time.perf_counter()-start
            rounded_a=host_a.float().numpy();rounded_b=host_b.float().numpy()
            start=time.perf_counter();original_reference=reference_setup(original_a,original_b,seed)
            rounded_reference=original_reference if dtype in ('fp32','tf32_allowed') else reference_setup(rounded_a,rounded_b,seed)
            reference_seconds=time.perf_counter()-start
            torch.cuda.reset_peak_memory_stats();stamp=time.perf_counter()
            a=torch.empty((n,n),device='cuda',dtype=target);b=torch.empty_like(a)
            outputs={'cublas':torch.empty_like(a)}
            allocation=time.perf_counter()-stamp;stamp=time.perf_counter();a.copy_(host_a);b.copy_(host_b);torch.cuda.synchronize()
            h2d=time.perf_counter()-stamp
            operations={'cublas':lambda:torch.mm(a,b,out=outputs['cublas'])}
            metadata={'cublas':{'implementation':'torch.mm/cuBLAS','tensor_core_use':'not directly profiled'}}
            skipped=[];compile_seconds=0
            if dtype not in ('fp32','fp16'):
                skipped=[{'name':name,'reason':'No native implementation registered for this precision; library policy experiment only'} for name in REGISTRY]
            try:
                if dtype in ('fp32','fp16'):
                    compiler=NativeCUDA(torch);source=Path(__file__).with_name('kernels').joinpath('matmul.cu').read_text()
                    major,minor=torch.cuda.get_device_capability(0)
                    for name,(method,tile,block,max_n) in REGISTRY.items():
                        if n>max_n:
                            skipped.append({'name':name,'reason':f'Conservative Windows/TDR launch guard: max size {max_n}'})
                            continue
                        options=['--std=c++11',f'--gpu-architecture=compute_{major}{minor}',f'-DMETHOD={method}',f'-DTILE={tile}']
                        if dtype=='fp16':
                            spec=importlib.util.find_spec('nvidia.cuda_runtime')
                            if spec is None: raise RuntimeError('FP16 kernels require matching CUDA development headers')
                            include=Path(next(iter(spec.submodule_search_locations)))/'include'
                            options += ['-DHALF_STORAGE=1','--include-path='+str(include)]
                        stamp=time.perf_counter();function,info=compiler.compile(source,options);compile_seconds+=time.perf_counter()-stamp
                        # Calibrate on a small actual matrix before a potentially long launch.
                        small=min(n,512);sa=a[:small,:small].contiguous();sb=b[:small,:small].contiguous();sc=torch.empty_like(sa)
                        grid=((small+tile-1)//tile,)*2+(1,)
                        small_op=compiler.bind(function,grid,block,sa,sb,sc,small)
                        for _ in range(2): small_op()
                        torch.cuda.synchronize()
                        calibration=[event_trial(torch,small_op)['cuda_seconds'] for _ in range(3)]
                        predicted=statistics.median(calibration)*(n/small)**3*4
                        info.update(calibration_seconds=calibration,predicted_upper_seconds=predicted,
                                    tile=tile,block=list(block),source_file='kernels/matmul.cu')
                        if predicted>.75:
                            skipped.append({'name':name,'reason':'Predicted launch exceeds 0.75s TDR safety budget','calibration':info})
                            continue
                        stamp=time.perf_counter();outputs[name]=torch.empty_like(a);allocation+=time.perf_counter()-stamp
                        full_grid=((n+tile-1)//tile,)*2+(1,)
                        operations[name]=compiler.bind(function,full_grid,block,a,b,outputs[name],n)
                        metadata[name]=info
                        del sa,sb,sc
                first={};trials={name:[] for name in operations}
                for name,operation in operations.items():
                    monitor.check();first[name]=event_trial(torch,operation)
                    for _ in range(3): operation()
                    torch.cuda.synchronize()
                order_rng=np.random.default_rng(seed+1);orders=[]
                for index in range(repeat):
                    names=list(operations);order_rng.shuffle(names);orders.append(names)
                    for name in names:
                        monitor.check();trials[name].append(event_trial(torch,operations[name]))
                checks={};post_phases={}
                for name,out in outputs.items():
                    stamp=time.perf_counter();host=out.float().cpu().numpy();torch.cuda.synchronize();d2h=time.perf_counter()-stamp
                    stamp=time.perf_counter()
                    errors=quality(rounded_a,rounded_b,host,rounded_reference,TOLERANCES[dtype])
                    original_errors=quality(original_a,original_b,host,original_reference,TOLERANCES[dtype])
                    checks[name]={'rounded_input_reference':errors,'original_fp32_input_reference':original_errors}
                    verification=time.perf_counter()-stamp;stamp=time.perf_counter();serialized=serialize_output(host)
                    post_phases[name]={'d2h_and_output_to_float32_seconds':d2h,'verification_seconds':verification,
                                      'serialization_seconds':time.perf_counter()-stamp,'output_float32_npy':serialized}
                peak_alloc=torch.cuda.max_memory_allocated();peak_reserved=torch.cuda.max_memory_reserved()
            finally:
                if compiler:compiler.close()
        monitor.check();cases=[]
        baseline_median=statistics.median(t['cuda_seconds'] for t in trials['cublas'])
        for name,values in trials.items():
            samples=[v['cuda_seconds'] for v in values];median=statistics.median(samples)
            valid=all(checks[key][ref]['passed'] for key in (name,'cublas') for ref in ('rounded_input_reference','original_fp32_input_reference'))
            cases.append({'name':name,'samples':values,'median_seconds':median,'p95_seconds':sorted(samples)[math.ceil(.95*len(samples))-1],
                          'input_tensor_bytes':a.numel()*a.element_size()+b.numel()*b.element_size(),
                          'output_tensor_bytes':outputs[name].numel()*outputs[name].element_size(),
                          'gflops_2n3':2*n**3/median/1e9,'first_call':first[name],
                          'speed_ratio_vs_same_dtype_cublas':baseline_median/median if valid else None,
                          'quality_valid':valid,'correctness':checks[name],'metadata':metadata[name],
                          'post_compute_phases':post_phases[name]})
        return {'protocol_id':PROTOCOL_ID,'payload':payload,'provenance':provenance(),'backend':backend,'gpu_preflight':idle,
                'memory_preflight':preflight,'precision':{'storage':str(target),'output':str(target),'custom_accumulator':'float32' if dtype in ('fp32','fp16') else None,
                   'float32_matmul_precision':torch.get_float32_matmul_precision(),'nvidia_tf32_override':os.environ.get('NVIDIA_TF32_OVERRIDE'),
                   'allow_tf32':torch.backends.cuda.matmul.allow_tf32,'tf32_tensor_core_execution_verified':False,
                   'fp16_reduced_precision_reduction':False,'bf16_reduced_precision_reduction':False,'tolerance':TOLERANCES[dtype]},
                'input_sha256':[hashlib.sha256(memoryview(x).cast('B')).hexdigest() for x in (original_a,original_b)],
                'phases_seconds':{'input_generation':generation,'cpu_input_quantization':quantization,'reference_setup':reference_seconds,
                                  'buffer_allocation':allocation,'h2d':h2d,'nvrtc_compile':compile_seconds},
                'warmups_per_method':3,'trial_order':orders,'cases':cases,'skipped':skipped,
                'timing_scope':'CUDA-event stream interval around one preallocated dispatch; possible enqueue/idle gaps for tiny shapes. Host wall recorded separately; no profiler-derived pure kernel duration claim.',
                'torch_peak_allocated_bytes_all_cases':peak_alloc,'torch_peak_reserved_bytes_all_cases':peak_reserved,
                'telemetry':monitor.result(),'status':'measured' if all(c['quality_valid'] for c in cases) else 'correctness_failed',
                'notes':'GPU event kernel/BLAS time excludes setup/transfers/verification. Post-compute D2H includes conversion to float32 for validation, not equal-byte dtype bandwidth. Memory peak includes all case buffers, not per-kernel memory. No historical/LLM/Jetson speedup claim.'}
