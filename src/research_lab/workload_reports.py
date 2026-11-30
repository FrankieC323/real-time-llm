"""Reports derived exclusively from recorded queue results."""
import json
import statistics

from .workloads import compare_measurements


def summarize(jobs):
    rows, pairs = [], []
    measured = [j for j in jobs if j['kind'] in ('numerical_baseline','qwen_fixture')]
    for job in sorted(measured,key=lambda j:j['id']):
        result = job.get('result') or {}
        fixture = job['kind'] == 'qwen_fixture'
        medians = result.get('phase_medians_seconds',{})
        row = {'task_id':job['id'],'kind':job['kind'],
               'backend':job['payload'].get('backend') if fixture else job['payload'].get('device'),
               'size':None if fixture else job['payload'].get('size'),
               'state':job['state'],'status':result.get('status','unmeasured'), 'error':job.get('error'),
               'commit':result.get('provenance',{}).get('commit_sha'),
               'first_call_phases':result.get('first_call',{}).get('phases'),
               'phase_medians_seconds':medians,'historical_speedup':None,
               'all_recorded_outputs_correct':None,
               'dominant_measured_phase':result.get('dominant_measured_phase')}
        if result.get('trials'):
            outputs = [result['first_call'],*result['trials']]
            row['all_recorded_outputs_correct'] = all(t['correctness']['passed'] for t in outputs)
            row['correctness'] = [t['correctness'] for t in outputs]
            row['input_identity'] = result['first_call']['fixture_sha256'] if fixture else result['input_sha256']
            if fixture:
                eligible = {k:v for k,v in medians.items() if k not in ('application_latency_seconds','verified_end_to_end_seconds')}
                row['dominant_measured_phase'] = max(eligible,key=eligible.get)
                diagnostics = [t['server_diagnostics_seconds'] for t in result['trials']]
                if diagnostics and diagnostics[0]:
                    row['server_phase_medians_seconds'] = {k:statistics.median(d[k] for d in diagnostics)
                        for k in diagnostics[0] if all(k in d for d in diagnostics)}
        rows.append(row)
    for first in measured:
        if first['state'] != 'completed':
            continue
        a = first.get('result') or {}
        backend = first['payload'].get('backend',first['payload'].get('device'))
        if backend != 'cpu':
            continue
        for second in measured:
            b = second.get('result') or {}
            if first['kind'] != second['kind'] or second['state'] != 'completed':
                continue
            if second['payload'].get('backend',second['payload'].get('device')) not in ('cuda','qwen'):
                continue
            if first['kind'] == 'numerical_baseline' and first['payload']['size'] != second['payload']['size']:
                continue
            comparison = compare_measurements(a,b)
            pairs.append({'first_task':first['id'],'second_task':second['id'],**comparison})
    return {'historical_workload':{'status':'unverified_context_not_a_prerequisite', 'speedup':None,
                                  'dominant_bottleneck':None}, 'measurements':rows,'comparisons':pairs,
            'notes':['New controlled fixture and GEMM baselines only; no historical or Jetson inference.',
                     'Numerical comparisons use prepared-array pipeline latency, including verification; setup/RNG are separate.',
                     'Incorrect Qwen output is a correctness failure, never an equivalent-result speed comparison.']}


def markdown(summary):
    lines = ['# Measured local workload evidence','',
             'The six-hour Qwen figure is unverified context, excluded from comparisons and not a research prerequisite.','',
             '| Task | Workload | Backend | n | Status | Median application/pipeline (s) | Dominant measured phase |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for row in summary['measurements']:
        metric = 'verified_end_to_end_seconds' if row['kind']=='qwen_fixture' else 'prepared_pipeline_seconds'
        value = row['phase_medians_seconds'].get(metric)
        timing = f'{value:.9g}' if value is not None else 'unmeasured'
        lines.append(f"| {row['task_id']} | {row['kind']} | {row['backend']} | {row['size'] if row['size'] else 'fixture'} | {row['status']} | {timing} | {row['dominant_measured_phase'] or 'unknown'} |")
    lines.extend(['','## Mathematically equivalent successful measurements','',
                  'Ratios below compare declared measured pipelines only. They are not historical speedups.'])
    for pair in summary['comparisons']:
        lines.append(f"- Tasks {pair['first_task']} / {pair['second_task']}: {pair['status']}; ratio={pair['latency_ratio']}; {pair.get('reason') or pair.get('metric')}")
    lines.extend(['','## Exact recorded summary','```json',json.dumps(summary,indent=2),'```','',
                  'Raw samples, model replies, correctness metrics and telemetry are in task reports/exports.'])
    return '\n'.join(lines)
