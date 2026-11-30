import os
import unittest
from unittest.mock import patch

import numpy as np

from research_lab.weight_quantization import GROUP, PROTOCOL_ID, dequantize, errors, inputs, quantize, validate
from research_lab.__main__ import execute_bounded


class QuantizationTests(unittest.TestCase):
    def test_extremes_zeros_rounding_and_group_axis(self):
        w = np.zeros((GROUP*2, 3), dtype=np.float16)
        w[0] = [127,-127,0]; w[1] = [-127,127,0]
        w[2] = [0.5,1.5,0]; w[3] = [2.5,-2.5,0]
        w[GROUP] = [254,-254,0]
        packed, scales = quantize(w,8)
        self.assertEqual(packed.dtype,np.int8)
        np.testing.assert_array_equal(scales,[[1,1,1],[2,2,1]])
        np.testing.assert_array_equal(packed[2:4],[[0,2,0],[2,-2,0]])
        self.assertEqual(packed.min(),-127); self.assertEqual(packed.max(),127)
        out = dequantize(packed,scales,w.shape,8)
        np.testing.assert_array_equal(out[[0,1,GROUP]],w[[0,1,GROUP]])
        self.assertFalse(out[:,2].any())

    def test_invalid_inputs_and_payload_are_rejected(self):
        good = {'protocol_id': PROTOCOL_ID, 'stage':'int8'}
        validate(good)
        for payload in ({**good,'source':'untrusted'}, {**good,'group':64}, {**good,'stage':'graphs'}):
            with self.assertRaises(ValueError): validate(payload)
        for w in (np.zeros((127,3)),np.full((128,3),np.nan),np.full((128,3),np.inf)):
            with self.assertRaises(ValueError): quantize(w,8)

    def test_deterministic_original_fp16_inputs(self):
        a,w = inputs(); aa,ww=inputs()
        self.assertEqual(a.dtype,np.float16); self.assertEqual(w.shape,(4096,4096))
        np.testing.assert_array_equal(a,aa); np.testing.assert_array_equal(w,ww)

    def test_error_metrics_reject_nonfinite_and_quality_failure(self):
        good = errors(np.ones(5),np.ones(5),.01)
        self.assertTrue(good['passed']); self.assertEqual(good['absolute_percentiles']['p99'],0)
        self.assertFalse(errors(np.zeros(5),np.ones(5),.01)['passed'])
        self.assertFalse(errors(np.ones(5),np.zeros(5),.01)['passed'])
        self.assertFalse(errors(np.array([np.inf]),np.ones(1),.01)['passed'])


@unittest.skipUnless(os.environ.get('RUN_WEIGHT_QUANTIZATION_TESTS')=='1','Local GPU opt-in; CI is CPU-only')
class QuantizationGPUTests(unittest.TestCase):
    def test_fixed_int8_against_fp16(self):
        with patch.dict(os.environ,{'RESEARCH_GPU_EXCLUSIVE':'1'}):
            result=execute_bounded({'kind':'weight_quantization','payload':{'protocol_id':PROTOCOL_ID,'stage':'int8'}},120)
        self.assertEqual(result['status'],'measured')
        for case in result['cases'].values():
            self.assertTrue(case['implementation_passed'])
            self.assertTrue(case['quality_passed'])
        self.assertEqual(result['cases']['int8']['storage']['packed_data_bytes'],4096**2)


if __name__ == '__main__': unittest.main()
