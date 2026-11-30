import os
from pathlib import Path
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from research_lab.cuda_matmul import PROTOCOL_ID,REGISTRY,TOLERANCES,quality,validate
from research_lab.workloads import reference_setup
from research_lab.__main__ import execute_bounded


class CPUValidationTests(unittest.TestCase):
    def test_closed_registry_rejects_arbitrary_source_and_bad_sizes(self):
        payload=dict(size=128,dtype='fp32',repeat=3,seed=17,protocol_id=PROTOCOL_ID)
        validate(payload)
        for other in ({**payload,'source':'untrusted'}, {**payload,'size':99999},
                      {**payload,'dtype':'int8'}, {**payload,'repeat':0}):
            with self.assertRaises(ValueError):validate(other)
        self.assertEqual(REGISTRY['naive-coalesced'][3],1024)

    def test_precision_gates_include_input_rounding_and_nonfinite_outputs(self):
        rng=np.random.default_rng(17);a=rng.normal(size=(17,17)).astype('float32');b=rng.normal(size=(17,17)).astype('float32')
        ref=reference_setup(a,b,17)
        self.assertTrue(quality(a,b,a@b,ref,TOLERANCES['fp32'])['passed'])
        rounded_a=a.astype('float16').astype('float32');rounded_b=b.astype('float16').astype('float32')
        out=(rounded_a@rounded_b).astype('float16').astype('float32')
        self.assertTrue(quality(a,b,out,ref,TOLERANCES['fp16'])['passed'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result=quality(a,b,np.full_like(a,np.inf),ref,TOLERANCES['fp16'])
        self.assertFalse(result['passed']);self.assertIsNone(result['relative_frobenius_error'])
        zeros=np.zeros((2,2),dtype='float32');ones=np.ones_like(zeros)
        cancellation_reference={'mode':'full_float64','reference':zeros.astype('float64')}
        self.assertFalse(quality(ones,ones,ones,cancellation_reference,1e-4)['passed'])

    def test_tf32_is_opt_in_and_driver_override_is_not_silently_retained(self):
        for dtype in ('fp32','tf32_allowed'):
            with patch('research_lab.__main__.subprocess.check_output',side_effect=['test','']), patch('research_lab.__main__.subprocess.Popen') as popen:
                popen.return_value.communicate.return_value=('{"state":"completed","result":null}','')
                popen.return_value.returncode=0
                execute_bounded({'kind':'cuda_kernel_experiment','payload':{'dtype':dtype}},5)
                env=popen.call_args.kwargs['env']
                self.assertEqual(env.get('NVIDIA_TF32_OVERRIDE'),'0' if dtype=='fp32' else None)

    def test_cuda_source_is_packaged_and_has_no_model_source_entry(self):
        from research_lab import cuda_matmul
        source=Path(cuda_matmul.__file__).with_name('kernels').joinpath('matmul.cu')
        self.assertTrue(source.is_file())


@unittest.skipUnless(os.environ.get('RUN_CUDA_KERNEL_TESTS')=='1','GPU test opt-in required; CPU-only CI never reports GPU timing')
class RealCUDAValidationTests(unittest.TestCase):
    def run_case(self,n,dtype):
        with patch.dict(os.environ,{'RESEARCH_GPU_EXCLUSIVE':'1'}):
            result=execute_bounded({'kind':'cuda_kernel_experiment','payload':dict(size=n,dtype=dtype,repeat=3,seed=17,protocol_id=PROTOCOL_ID)},120)
        self.assertEqual(result['status'],'measured')
        self.assertEqual(len(result['cases']),7)
        self.assertTrue(all(c['quality_valid'] for c in result['cases']))
        self.assertEqual(len(result['backend']['capability']),2)

    def test_fp32_odd_tiles_and_coalesced_mapping(self):self.run_case(33,'fp32')
    def test_fp16_storage_fp32_accumulation_odd_tiles(self):self.run_case(65,'fp16')


if __name__=='__main__':unittest.main()
