from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research_lab.__main__ import execute_bounded
from research_lab.telemetry import check_limits, host_memory
from research_lab.workloads import (BASELINE_PROTOCOL, correctness, fixture_trial, memory_preflight,
                                    parse_product, read_fixture, reference_setup, serialize_output,
                                    local_model_metadata, require_idle_gpu, compare_measurements)


class WorkloadTests(unittest.TestCase):
    def test_fixture_cpu_end_to_end_same_matrix_operation(self):
        result = fixture_trial('fixtures/matmul-2x2-v1.json', 'cpu')
        self.assertEqual(result['output_json'], '{"product":[[12.0,-2.0],[7.0,30.0]]}')
        self.assertTrue(result['correctness']['passed'])
        self.assertEqual(result['correctness']['max_abs_error'], 0)
        self.assertGreaterEqual(result['phases']['verified_end_to_end_seconds'], result['phases']['application_latency_seconds'])
        self.assertIsNone(result['raw_response'])

    def test_model_wrong_answer_is_recorded_as_failure_not_fixed_with_numpy(self):
        response = {'message': {'content': '{"product":[[1,2],[3,4]]}'}, 'eval_duration': 1000000}
        with patch('research_lab.workloads.local_request', return_value=response):
            result = fixture_trial('fixtures/matmul-2x2-v1.json', 'qwen', model='qwen2.5:3b')
        self.assertFalse(result['correctness']['passed'])
        self.assertEqual(result['raw_response'], response)
        self.assertEqual(result['server_diagnostics_seconds']['eval_duration'], .001)
        self.assertIn('1.0', result['output_json'])

    def test_generated_expressions_boolean_nan_and_wrong_shape_are_rejected(self):
        for value in ({'product': [[True,2],[3,4]]}, {'product': [['2*6',2],[3,4]]},
                      {'product': [[float('nan'),2],[3,4]]}, {'product': [[1,2]]}, {'code':'exec(...)'}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_product(value, (2,2))

    def test_preflight_blocks_before_allocating_large_matrices(self):
        with self.assertRaisesRegex(RuntimeError, 'Host memory'):
            memory_preflight(8000, 256, available=32*2**30)
        with self.assertRaisesRegex(RuntimeError, 'VRAM'):
            memory_preflight(8000, 8192, available=32*2**30, cuda_free=256*2**20)
        budget = memory_preflight(8000, 6144, available=16*2**30, cuda_free=5*2**30)
        self.assertGreater(budget['estimated_host_bytes'], 0)

    def test_retired_timing_protocol_cannot_run_as_new_protocol(self):
        from research_lab.workloads import baseline
        payload = {'size':128,'device':'cpu','seed':17,'repeat':3,'memory_mb':256,
                   'protocol_id':'dense-matmul-breakdown-f32-v1'}
        with self.assertRaisesRegex(ValueError,'Invalid numerical baseline payload'):
            baseline(payload)

    def test_thermal_and_power_guards(self):
        for values in ({'temperature.gpu': 80}, {'power.draw': 76}):
            with self.assertRaises(RuntimeError):
                check_limits({'values': values})
        with self.assertRaises(RuntimeError):
            check_limits({'values': {}}, require_gpu=True)

    def test_sampled_reference_does_not_claim_full_matrix_errors(self):
        rng = np.random.default_rng(17)
        a = rng.normal(size=(8,8)).astype('float32')
        b = rng.normal(size=(8,8)).astype('float32')
        vectors = np.ones((8,2))
        reference = {'mode':'sampled_rows_and_random_projection', 'rows':np.array([0,2]),
                     'reference': a[[0,2]].astype('float64') @ b.astype('float64'),
                     'vectors':vectors, 'projection':a.astype('float64') @ (b.astype('float64') @ vectors), 'probe_seed':17}
        result = correctness(a,b,a@b,reference)
        self.assertTrue(result['passed'])
        self.assertIsNone(result['relative_frobenius_error'])
        self.assertIsNone(result['max_abs_error'])
        self.assertIsNotNone(result['sampled_max_abs_error'])
        wrong = a*b
        self.assertFalse(correctness(a,b,wrong,reference)['passed'])

    def test_npy_serialization_hash_is_reproducible_and_covers_full_output(self):
        array = np.arange(64,dtype='float32').reshape(8,8)
        first = serialize_output(array)
        self.assertEqual(first, serialize_output(array.copy()))
        self.assertGreater(first['bytes'], array.nbytes)
        array[-1,-1] += 1
        self.assertNotEqual(first['sha256'], serialize_output(array)['sha256'])

    def test_new_workload_children_are_isolated_and_disable_tf32(self):
        for kind in ('numerical_baseline','qwen_fixture'):
            with patch.dict('os.environ', {'OPENAI_API_KEY':'test-only','RESEARCH_GPU_EXCLUSIVE':'1'}), patch(
                'research_lab.__main__.subprocess.check_output', side_effect=['fixture-sha','']
            ), patch('research_lab.__main__.subprocess.Popen') as popen:
                popen.return_value.communicate.return_value = ('{"state":"completed","result":null}','')
                popen.return_value.returncode = 0
                execute_bounded({'kind':kind,'payload':{}},5)
                env = popen.call_args.kwargs['env']
                self.assertEqual(env['OPENBLAS_NUM_THREADS'],'1')
                self.assertEqual(env['NVIDIA_TF32_OVERRIDE'],'0')
                self.assertEqual(env['RESEARCH_GPU_EXCLUSIVE'],'1')
                self.assertNotIn('OPENAI_API_KEY',env)

    def test_gpu_exclusion_checks_real_residency_not_just_the_file_lock(self):
        with patch.dict('os.environ', {'RESEARCH_GPU_EXCLUSIVE':'1'}), patch(
            'research_lab.workloads.gpu_snapshot', return_value={'values':{'temperature.gpu':50,'memory.used':0,'utilization.gpu':0}}
        ), patch('research_lab.workloads.local_request', return_value={'models':[{'name':'resident'}]}):
            with self.assertRaisesRegex(RuntimeError,'resident'):
                require_idle_gpu()
        with self.assertRaises(ValueError):
            local_model_metadata('cloud-model:cloud')

    def test_host_telemetry_is_measured_when_available(self):
        memory = host_memory()
        self.assertGreater(memory['available_bytes'], 0)
        self.assertGreater(memory['rss_bytes'], 0)
        # Linux VmRSS and getrusage are separate counters/snapshots; preserve
        # reported values instead of imposing a cross-counter ordering invariant.
        self.assertGreater(memory['process_lifetime_peak_rss_bytes'],0)

    def test_comparison_refuses_wrong_results_and_different_inputs(self):
        measured = {'status':'measured','protocol':BASELINE_PROTOCOL,
                    'provenance':dict.fromkeys(('commit_sha','hardware','os','python','numpy','source_sha256'),'fixture'),
                    'payload':{'size':128,'seed':17,'repeat':3},'input_sha256':['a','b'],
                    'first_call':{'correctness':{'passed':True}},'trials':[{'correctness':{'passed':True}}],
                    'phase_medians_seconds':{'prepared_pipeline_seconds':1.}}
        self.assertEqual(compare_measurements(measured,measured)['latency_ratio'],1.)
        for incompatible in ({**measured,'status':'correctness_failed'},
                             {**measured,'input_sha256':['different','inputs']},
                             {**measured,'provenance':{**measured['provenance'],'hardware':'other host'}},
                             {**measured,'protocol':{**BASELINE_PROTOCOL,'operation':'elementwise A*B'}}):
            self.assertIsNone(compare_measurements(measured,incompatible)['latency_ratio'])

    def test_report_keeps_wrong_model_answer_and_historical_unknowns(self):
        from research_lab.workload_reports import summarize, markdown
        response = {'message':{'content':'{"product":[[1,2],[3,4]]}'}}
        with patch('research_lab.workloads.local_request',return_value=response):
            trial = fixture_trial('fixtures/matmul-2x2-v1.json','qwen',model='qwen2.5:3b')
        result = {'status':'correctness_failed','first_call':trial,'trials':[trial],
                  'phase_medians_seconds':trial['phases']}
        summary = summarize([{'id':1,'kind':'qwen_fixture','payload':{'backend':'qwen'},
                              'state':'completed','result':result,'error':None}])
        self.assertFalse(summary['measurements'][0]['all_recorded_outputs_correct'])
        self.assertIsNone(summary['historical_workload']['speedup'])
        self.assertIn('correctness_failed',markdown(summary))

    def test_real_bounded_cpu_workload_uses_queue_worker_contract(self):
        payload = {'size':128,'device':'cpu','seed':17,'repeat':3,'memory_mb':256,'protocol_id':BASELINE_PROTOCOL['id']}
        result = execute_bounded({'kind':'numerical_baseline','payload':payload},30)
        self.assertEqual(result['status'],'measured')
        self.assertEqual(len(result['trials']),3)
        self.assertIsNone(result['trials'][0]['phases']['cuda_event_seconds'])
        self.assertTrue(all(t['correctness']['passed'] for t in result['trials']))
        self.assertIsNotNone(result['telemetry']['samples'][0]['host']['rss_bytes'])


if __name__ == '__main__':
    unittest.main()
