"""Read-only, correctness-gated summaries of recorded CUDA experiments."""
import json


def summarize(jobs):
    rows=[];skipped=[];errors=[]
    for job in sorted(jobs,key=lambda j:j['id']):
        if job['kind']!='cuda_kernel_experiment':continue
        result=job.get('result') or {}
        if not result:
            errors.append({'task':job['id'],'state':job['state'],'error':job.get('error')});continue
        for case in result['cases']:
            rows.append({'task':job['id'],'size':job['payload']['size'],'dtype':job['payload']['dtype'],
                         'case':case['name'],'median_seconds':case['median_seconds'],'p95_seconds':case['p95_seconds'],
                         'gflops_2n3':case['gflops_2n3'],'same_dtype_cublas_ratio':case['speed_ratio_vs_same_dtype_cublas'],
                         'quality_valid':case['quality_valid'],'correctness':case['correctness'],
                         'metadata':case['metadata'],'input_tensor_bytes':case['input_tensor_bytes'],
                         'output_tensor_bytes':case['output_tensor_bytes'],'precision':result['precision'],
                         'commit':result['provenance']['commit_sha'],'input_sha256':result['input_sha256']})
            rows[-1]['environment']={key:result['backend'].get(key) for key in ('device','capability','torch','cuda_runtime')}
            rows[-1]['environment']['driver']=result['gpu_preflight']['values'].get('driver_version')
        skipped.extend({'task':job['id'],'size':job['payload']['size'],'dtype':job['payload']['dtype'],**entry} for entry in result['skipped'])
    for row in rows:
        fp32=next((r for r in rows if r['size']==row['size'] and r['case']=='cublas' and r['dtype']=='fp32'
                   and r['commit']==row['commit'] and r['input_sha256']==row['input_sha256'] and r['environment']==row['environment']),None)
        row['ratio_vs_strict_fp32_cublas']=fp32['median_seconds']/row['median_seconds'] if fp32 and fp32['quality_valid'] and row['quality_valid'] else None
        row['fp32_ratio_scope']='precision tradeoff when dtype differs; not a same-precision claim'
    return {'rows':rows,'skipped':skipped,'failed_jobs':errors,'historical_speedup':None,'llm_inference_speedup':None,
            'notes':['CUDA-event stream intervals may include enqueue gaps for tiny shapes; separate host samples are in raw results.',
                     'Ratios >1 are faster than the named measured baseline; invalid quality yields null ratios.',
                     'Native FP16 uses SIMT FP32 accumulation, not Tensor Core instructions. TF32 is an allowed library policy, not verified execution.',
                     'Tensor bytes are per implementation; allocator peak in raw tasks covers all case buffers together, not isolated per-kernel peak.']}


def markdown(summary):
    lines=['# Measured CUDA matrix-kernel comparisons','',
           '| n | Precision | Implementation | Median (ms) | p95 (ms) | GFLOP/s | Ratio vs same-dtype cuBLAS | Correct |',
           '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in summary['rows']:
        ratio=f"{r['same_dtype_cublas_ratio']:.4g}" if r['same_dtype_cublas_ratio'] is not None else 'invalid'
        lines.append(f"| {r['size']} | {r['dtype']} | {r['case']} | {r['median_seconds']*1000:.6g} | {r['p95_seconds']*1000:.6g} | {r['gflops_2n3']:.6g} | {ratio} | {r['quality_valid']} |")
    lines+=['','Ratios are measured operation intervals, not historical or LLM inference gains.','',
            '## Precision-policy comparisons','', '| n | Policy | cuBLAS ratio vs strict FP32 |','| --- | --- | --- |']
    for r in summary['rows']:
        if r['case']=='cublas':lines.append(f"| {r['size']} | {r['dtype']} | {r['ratio_vs_strict_fp32_cublas']} |")
    lines+=['','Different precision policies have different explicit error thresholds; downstream model quality is unmeasured.','',
            '## Skipped cases (no timing fabricated)','```json',json.dumps(summary['skipped'],indent=2),'```','',
            '## Failures','```json',json.dumps(summary['failed_jobs'],indent=2),'```','',*summary['notes']]
    return '\n'.join(lines)
