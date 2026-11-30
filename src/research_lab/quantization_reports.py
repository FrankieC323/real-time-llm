"""Tables derived only from persisted quantization observations."""
import statistics


def markdown(job):
    lines=['# Fixed weight-only GEMV observations','',f"Task state: {job['state']}",'']
    if not job.get('result'):
        return '\n'.join(lines+[f"Error: {job.get('error')}"])
    result=job['result']
    lines += [f"Protocol: {result['protocol_id']}; stage: {result['payload']['stage']}",
              f"Source: {result['provenance']['commit_sha']}; dirty: {result['provenance']['working_tree_dirty']}",
              f"Device/runtime: {result['backend']}",'',
              '| Format | Persistent bytes incl header/scales | Isolated Torch peak allocated bytes | Output relative L2 vs original FP16 float64 | CPU quantize+pack ms (one observation) | GPU median / p95 ms incl dequant | FP16 latency / candidate | Scientific quality |',
              '|---|---:|---:|---:|---:|---:|---:|---|']
    for name,c in result['cases'].items():
        quant=c['cpu_quantize_and_pack_seconds']
        lines.append(f"| {name} | {c['storage']['persistent_disk_bytes']} | {c['isolated_peak_allocated_bytes']} | {c['output_error_vs_original_fp16_float64']['relative_l2']:.6g} | {'N/A' if quant is None else f'{quant*1000:.6f}'} | {c['median_seconds']*1000:.6f} / {c['p95_seconds']*1000:.6f} | {c['latency_ratio_fp16_over_candidate']} | {c['quality_passed']} |")
    lines += ['', 'Isolated Torch peak excludes driver/context and is not total physical VRAM. Device-wide live snapshots and reserved counters are in raw evidence.',
              'Quantized modes also materialize 33,554,432 bytes of FP16 workspace; activations/output each use 8,192 bytes. Persistent compression is not inference acceleration.',
              'GPU interval includes dequantization+cuBLAS. Prepared-input synchronized wall excludes setup/upload/D2H/validation; this is not model end-to-end latency.',
              '', '| Format | Prepared-input wall median ms | GPU upload wall ms (one observation) | Dequant-only diagnostic median ms | Weight relative L2 | Implementation valid |',
              '|---|---:|---:|---:|---:|---|']
    for name,c in result['cases'].items():
        diagnostic=c.get('dequant_only_diagnostic_samples')
        d='N/A' if not diagnostic else f"{statistics.median(t['cuda_seconds'] for t in diagnostic)*1000:.6f}"
        lines.append(f"| {name} | {c['median_synchronized_wall_seconds']*1000:.6f} | {c['upload']['synchronized_wall_seconds']*1000:.6f} | {d} | {c['weight_error_vs_original_fp16']['relative_l2']:.6g} | {c['implementation_passed']} |")
    return '\n'.join(lines)+'\n'
