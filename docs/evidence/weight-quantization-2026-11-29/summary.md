# Fixed weight-only GEMV observations

Task state: completed

Protocol: weight-only-gemv-v1; stage: int4
Source: 641be36c679c94d3b89d2ec95b9c3343fe2139b2; dirty: False
Device/runtime: {'initialization_seconds': 1.4718794000218622, 'torch': '2.6.0+cu126', 'cuda_runtime': '12.6', 'device': 'NVIDIA GeForce RTX 3060 Laptop GPU', 'capability': [8, 6]}

| Format | Persistent bytes incl header/scales | Isolated Torch peak allocated bytes | Output relative L2 vs original FP16 float64 | CPU quantize+pack ms (one observation) | GPU median / p95 ms incl dequant | FP16 latency / candidate | Scientific quality |
|---|---:|---:|---:|---:|---:|---:|---|
| fp16 | 33554573 | 67125248 | 0.000202632 | N/A | 0.220672 / 0.273408 | 1.0 | True |
| int8 | 17301664 | 84426752 | 0.00637184 | 115.197600 | 0.547840 / 0.575488 | 0.40280373247106205 | True |
| int4 | 8913078 | 76038144 | 0.115774 | 180.101800 | 0.559104 / 0.576512 | 0.3946886204774328 | False |

Isolated Torch peak excludes driver/context and is not total physical VRAM. Device-wide live snapshots and reserved counters are in raw evidence.
Quantized modes also materialize 33,554,432 bytes of FP16 workspace; activations/output each use 8,192 bytes. Persistent compression is not inference acceleration.
GPU interval includes dequantization+cuBLAS. Prepared-input synchronized wall excludes setup/upload/D2H/validation; this is not model end-to-end latency.

| Format | Prepared-input wall median ms | GPU upload wall ms (one observation) | Dequant-only diagnostic median ms | Weight relative L2 | Implementation valid |
|---|---:|---:|---:|---:|---|
| fp16 | 0.275450 | 54.956500 | N/A | 0 | True |
| int8 | 0.602650 | 4.610900 | 0.384000 | 0.00646403 | True |
| int4 | 0.607600 | 2.890800 | 0.363520 | 0.117229 | True |
