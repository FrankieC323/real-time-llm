# Measured CUDA matrix-kernel comparisons

| n | Precision | Implementation | Median (ms) | p95 (ms) | GFLOP/s | Ratio vs same-dtype cuBLAS | Correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | fp32 | cublas | 0.022528 | 0.049152 | 186.182 | 1 | True |
| 128 | fp32 | naive-strided | 0.049152 | 0.0512 | 85.3333 | 0.4583 | True |
| 128 | fp32 | naive-coalesced | 0.018432 | 0.034816 | 227.556 | 1.222 | True |
| 128 | fp32 | shared8 | 0.016816 | 0.032768 | 249.423 | 1.34 | True |
| 128 | fp32 | shared16 | 0.016384 | 0.031744 | 256 | 1.375 | True |
| 128 | fp32 | shared32 | 0.018432 | 0.033792 | 227.556 | 1.222 | True |
| 128 | fp32 | register32x8 | 0.013312 | 0.014336 | 315.077 | 1.692 | True |
| 128 | fp16 | cublas | 0.034208 | 0.058368 | 122.612 | 1 | True |
| 128 | fp16 | naive-strided | 0.05112 | 0.063456 | 82.0482 | 0.6692 | True |
| 128 | fp16 | naive-coalesced | 0.018432 | 0.032928 | 227.556 | 1.856 | True |
| 128 | fp16 | shared8 | 0.017392 | 0.032768 | 241.163 | 1.967 | True |
| 128 | fp16 | shared16 | 0.0168 | 0.03072 | 249.661 | 2.036 | True |
| 128 | fp16 | shared32 | 0.017408 | 0.02048 | 240.941 | 1.965 | True |
| 128 | fp16 | register32x8 | 0.0128 | 0.015136 | 327.68 | 2.673 | True |
| 128 | bf16 | cublas | 0.022032 | 0.06144 | 190.373 | 1 | True |
| 128 | tf32_allowed | cublas | 0.04608 | 0.203648 | 91.0222 | 1 | True |
| 512 | fp32 | cublas | 0.12688 | 0.22016 | 2115.66 | 1 | True |
| 512 | fp32 | naive-strided | 1.92563 | 1.95072 | 139.401 | 0.06589 | True |
| 512 | fp32 | naive-coalesced | 0.46592 | 0.482304 | 576.141 | 0.2723 | True |
| 512 | fp32 | shared8 | 0.459264 | 0.472992 | 584.491 | 0.2763 | True |
| 512 | fp32 | shared16 | 0.360448 | 0.362496 | 744.727 | 0.352 | True |
| 512 | fp32 | shared32 | 0.388096 | 0.398336 | 691.673 | 0.3269 | True |
| 512 | fp32 | register32x8 | 0.157696 | 0.173984 | 1702.23 | 0.8046 | True |
| 512 | fp16 | cublas | 0.089504 | 0.155648 | 2999.14 | 1 | True |
| 512 | fp16 | naive-strided | 1.9712 | 1.98246 | 136.179 | 0.04541 | True |
| 512 | fp16 | naive-coalesced | 0.473088 | 0.49664 | 567.411 | 0.1892 | True |
| 512 | fp16 | shared8 | 0.45056 | 0.462848 | 595.782 | 0.1987 | True |
| 512 | fp16 | shared16 | 0.362496 | 0.365472 | 740.52 | 0.2469 | True |
| 512 | fp16 | shared32 | 0.362496 | 0.380928 | 740.52 | 0.2469 | True |
| 512 | fp16 | register32x8 | 0.158208 | 0.180224 | 1696.72 | 0.5657 | True |
| 512 | bf16 | cublas | 0.065536 | 0.320288 | 4096 | 1 | True |
| 512 | tf32_allowed | cublas | 0.06904 | 0.09216 | 3888.11 | 1 | True |
| 1024 | fp32 | cublas | 0.495104 | 0.54368 | 4337.44 | 1 | True |
| 1024 | fp32 | naive-strided | 14.2403 | 15.6887 | 150.804 | 0.03477 | True |
| 1024 | fp32 | naive-coalesced | 3.40224 | 3.85229 | 631.197 | 0.1455 | True |
| 1024 | fp32 | shared8 | 3.25888 | 3.73248 | 658.964 | 0.1519 | True |
| 1024 | fp32 | shared16 | 2.6711 | 2.92454 | 803.969 | 0.1854 | True |
| 1024 | fp32 | shared32 | 2.99366 | 3.28499 | 717.343 | 0.1654 | True |
| 1024 | fp32 | register32x8 | 1.09517 | 1.2001 | 1960.87 | 0.4521 | True |
| 1024 | fp16 | cublas | 0.29272 | 0.324512 | 7336.31 | 1 | True |
| 1024 | fp16 | naive-strided | 12.3899 | 15.361 | 173.326 | 0.02363 | True |
| 1024 | fp16 | naive-coalesced | 2.89477 | 3.68435 | 741.85 | 0.1011 | True |
| 1024 | fp16 | shared8 | 2.82061 | 3.49491 | 761.355 | 0.1038 | True |
| 1024 | fp16 | shared16 | 2.1847 | 2.72691 | 982.963 | 0.134 | True |
| 1024 | fp16 | shared32 | 2.31006 | 2.79859 | 929.621 | 0.1267 | True |
| 1024 | fp16 | register32x8 | 0.933376 | 1.17658 | 2300.77 | 0.3136 | True |
| 1024 | bf16 | cublas | 0.233472 | 0.237568 | 9198.03 | 1 | True |
| 1024 | tf32_allowed | cublas | 0.381952 | 0.393216 | 5622.39 | 1 | True |
| 2048 | fp32 | cublas | 3.4944 | 4.04582 | 4916.4 | 1 | True |
| 2048 | fp32 | shared8 | 35.0822 | 39.2428 | 489.704 | 0.09961 | True |
| 2048 | fp32 | shared16 | 26.453 | 28.7334 | 649.449 | 0.1321 | True |
| 2048 | fp32 | shared32 | 29.2065 | 31.2719 | 588.22 | 0.1196 | True |
| 2048 | fp32 | register32x8 | 10.942 | 11.647 | 1570.09 | 0.3194 | True |
| 2048 | fp16 | cublas | 1.1561 | 1.37622 | 14860.2 | 1 | True |
| 2048 | fp16 | shared8 | 27.6557 | 30.2008 | 621.206 | 0.0418 | True |
| 2048 | fp16 | shared16 | 22.9109 | 24.2637 | 749.856 | 0.05046 | True |
| 2048 | fp16 | shared32 | 24.9779 | 27.3613 | 687.804 | 0.04628 | True |
| 2048 | fp16 | register32x8 | 9.07162 | 10.0977 | 1893.8 | 0.1274 | True |
| 2048 | bf16 | cublas | 0.992768 | 1.09466 | 17305 | 1 | True |
| 2048 | tf32_allowed | cublas | 1.94202 | 2.0111 | 8846.41 | 1 | True |
| 4096 | fp32 | cublas | 27.0996 | 29.6428 | 5071.61 | 1 | True |
| 4096 | fp32 | shared16 | 187.91 | 206.294 | 731.41 | 0.1442 | True |
| 4096 | fp32 | register32x8 | 88.8827 | 105.031 | 1546.3 | 0.3049 | True |
| 4096 | fp16 | cublas | 8.02454 | 8.51965 | 17127.3 | 1 | True |
| 4096 | fp16 | shared16 | 171.345 | 177.959 | 802.119 | 0.04683 | True |
| 4096 | fp16 | shared32 | 161.835 | 165.846 | 849.254 | 0.04958 | True |
| 4096 | fp16 | register32x8 | 72.9969 | 76.247 | 1882.81 | 0.1099 | True |
| 4096 | bf16 | cublas | 7.57094 | 7.59194 | 18153.5 | 1 | True |
| 4096 | tf32_allowed | cublas | 14.3729 | 15.0845 | 9562.39 | 1 | True |
| 8000 | fp32 | cublas | 222.135 | 236.592 | 4609.81 | 1 | True |
| 8000 | fp16 | cublas | 57.152 | 63.8177 | 17917.1 | 1 | True |
| 8000 | bf16 | cublas | 49.9204 | 55.9442 | 20512.7 | 1 | True |
| 8000 | tf32_allowed | cublas | 107.029 | 110.915 | 9567.46 | 1 | True |

Ratios are measured operation intervals, not historical or LLM inference gains.

## Precision-policy comparisons

| n | Policy | cuBLAS ratio vs strict FP32 |
| --- | --- | --- |
| 128 | fp32 | 1.0 |
| 128 | fp16 | 0.6585593762491302 |
| 128 | bf16 | 1.0225127109974856 |
| 128 | tf32_allowed | 0.4888888852958234 |
| 512 | fp32 | 1.0 |
| 512 | fp16 | 1.4175902511137184 |
| 512 | bf16 | 1.936035123775976 |
| 512 | tf32_allowed | 1.8377751556377064 |
| 1024 | fp32 | 1.0 |
| 1024 | fp16 | 1.6913911480624264 |
| 1024 | bf16 | 2.1206139937979485 |
| 1024 | tf32_allowed | 1.2962466903169756 |
| 2048 | fp32 | 1.0 |
| 2048 | fp16 | 3.0225864288398188 |
| 2048 | bf16 | 3.519855657007197 |
| 2048 | tf32_allowed | 1.7993672629312318 |
| 4096 | fp32 | 1.0 |
| 4096 | fp16 | 3.377095012484187 |
| 4096 | bf16 | 3.5794277792164038 |
| 4096 | tf32_allowed | 1.885473066225025 |
| 8000 | fp32 | 1.0 |
| 8000 | fp16 | 3.886736758524566 |
| 8000 | bf16 | 4.449779611684205 |
| 8000 | tf32_allowed | 2.0754552828139423 |

Different precision policies have different explicit error thresholds; downstream model quality is unmeasured.

## Skipped cases (no timing fabricated)
```json
[
  {
    "task": 3,
    "size": 128,
    "dtype": "bf16",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 3,
    "size": 128,
    "dtype": "bf16",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 3,
    "size": 128,
    "dtype": "bf16",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 3,
    "size": 128,
    "dtype": "bf16",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 3,
    "size": 128,
    "dtype": "bf16",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 3,
    "size": 128,
    "dtype": "bf16",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 4,
    "size": 128,
    "dtype": "tf32_allowed",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 4,
    "size": 128,
    "dtype": "tf32_allowed",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 4,
    "size": 128,
    "dtype": "tf32_allowed",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 4,
    "size": 128,
    "dtype": "tf32_allowed",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 4,
    "size": 128,
    "dtype": "tf32_allowed",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 4,
    "size": 128,
    "dtype": "tf32_allowed",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 7,
    "size": 512,
    "dtype": "bf16",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 7,
    "size": 512,
    "dtype": "bf16",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 7,
    "size": 512,
    "dtype": "bf16",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 7,
    "size": 512,
    "dtype": "bf16",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 7,
    "size": 512,
    "dtype": "bf16",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 7,
    "size": 512,
    "dtype": "bf16",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 8,
    "size": 512,
    "dtype": "tf32_allowed",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 8,
    "size": 512,
    "dtype": "tf32_allowed",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 8,
    "size": 512,
    "dtype": "tf32_allowed",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 8,
    "size": 512,
    "dtype": "tf32_allowed",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 8,
    "size": 512,
    "dtype": "tf32_allowed",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 8,
    "size": 512,
    "dtype": "tf32_allowed",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 11,
    "size": 1024,
    "dtype": "bf16",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 11,
    "size": 1024,
    "dtype": "bf16",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 11,
    "size": 1024,
    "dtype": "bf16",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 11,
    "size": 1024,
    "dtype": "bf16",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 11,
    "size": 1024,
    "dtype": "bf16",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 11,
    "size": 1024,
    "dtype": "bf16",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 12,
    "size": 1024,
    "dtype": "tf32_allowed",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 12,
    "size": 1024,
    "dtype": "tf32_allowed",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 12,
    "size": 1024,
    "dtype": "tf32_allowed",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 12,
    "size": 1024,
    "dtype": "tf32_allowed",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 12,
    "size": 1024,
    "dtype": "tf32_allowed",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 12,
    "size": 1024,
    "dtype": "tf32_allowed",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 13,
    "size": 2048,
    "dtype": "fp32",
    "name": "naive-strided",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 13,
    "size": 2048,
    "dtype": "fp32",
    "name": "naive-coalesced",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 14,
    "size": 2048,
    "dtype": "fp16",
    "name": "naive-strided",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 14,
    "size": 2048,
    "dtype": "fp16",
    "name": "naive-coalesced",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 15,
    "size": 2048,
    "dtype": "bf16",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 15,
    "size": 2048,
    "dtype": "bf16",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 15,
    "size": 2048,
    "dtype": "bf16",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 15,
    "size": 2048,
    "dtype": "bf16",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 15,
    "size": 2048,
    "dtype": "bf16",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 15,
    "size": 2048,
    "dtype": "bf16",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 16,
    "size": 2048,
    "dtype": "tf32_allowed",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 16,
    "size": 2048,
    "dtype": "tf32_allowed",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 16,
    "size": 2048,
    "dtype": "tf32_allowed",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 16,
    "size": 2048,
    "dtype": "tf32_allowed",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 16,
    "size": 2048,
    "dtype": "tf32_allowed",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 16,
    "size": 2048,
    "dtype": "tf32_allowed",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 17,
    "size": 4096,
    "dtype": "fp32",
    "name": "naive-strided",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 17,
    "size": 4096,
    "dtype": "fp32",
    "name": "naive-coalesced",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 17,
    "size": 4096,
    "dtype": "fp32",
    "name": "shared8",
    "reason": "Conservative Windows/TDR launch guard: max size 2048"
  },
  {
    "task": 17,
    "size": 4096,
    "dtype": "fp32",
    "name": "shared32",
    "reason": "Predicted launch exceeds 0.75s TDR safety budget",
    "calibration": {
      "nvrtc_version": [
        12,
        6
      ],
      "options": [
        "--std=c++11",
        "--gpu-architecture=compute_86",
        "-DMETHOD=2",
        "-DTILE=32"
      ],
      "compile_log": "",
      "source_sha256": "32b061aefe7f63c61c792059aece7dcadd5dfac1d70a1a6cdc42c7587a6f8974",
      "ptx_sha256": "c7e18b91284eb568579e45376fdbdd8959faa4f97a135be2dfb1d106884f2ef4",
      "ptx_artifact": ".research-lab/artifacts/compiled/c7e18b91284eb568579e45376fdbdd8959faa4f97a135be2dfb1d106884f2ef4.ptx",
      "ptx_has_mma_instruction": false,
      "attributes": {
        "max_threads_per_block": 1024,
        "shared_bytes": 8192,
        "constant_bytes": 0,
        "local_bytes": 0,
        "registers_per_thread": 38,
        "ptx_version": 86,
        "binary_version": 86
      },
      "calibration_seconds": [
        0.0003869760036468506,
        0.0003860479891300201,
        0.00038502401113510134
      ],
      "predicted_upper_seconds": 0.7906262817382812,
      "tile": 32,
      "block": [
        32,
        32,
        1
      ],
      "source_file": "kernels/matmul.cu"
    }
  },
  {
    "task": 18,
    "size": 4096,
    "dtype": "fp16",
    "name": "naive-strided",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 18,
    "size": 4096,
    "dtype": "fp16",
    "name": "naive-coalesced",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 18,
    "size": 4096,
    "dtype": "fp16",
    "name": "shared8",
    "reason": "Conservative Windows/TDR launch guard: max size 2048"
  },
  {
    "task": 19,
    "size": 4096,
    "dtype": "bf16",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 19,
    "size": 4096,
    "dtype": "bf16",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 19,
    "size": 4096,
    "dtype": "bf16",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 19,
    "size": 4096,
    "dtype": "bf16",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 19,
    "size": 4096,
    "dtype": "bf16",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 19,
    "size": 4096,
    "dtype": "bf16",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 20,
    "size": 4096,
    "dtype": "tf32_allowed",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 20,
    "size": 4096,
    "dtype": "tf32_allowed",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 20,
    "size": 4096,
    "dtype": "tf32_allowed",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 20,
    "size": 4096,
    "dtype": "tf32_allowed",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 20,
    "size": 4096,
    "dtype": "tf32_allowed",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 20,
    "size": 4096,
    "dtype": "tf32_allowed",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 21,
    "size": 8000,
    "dtype": "fp32",
    "name": "naive-strided",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 21,
    "size": 8000,
    "dtype": "fp32",
    "name": "naive-coalesced",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 21,
    "size": 8000,
    "dtype": "fp32",
    "name": "shared8",
    "reason": "Conservative Windows/TDR launch guard: max size 2048"
  },
  {
    "task": 21,
    "size": 8000,
    "dtype": "fp32",
    "name": "shared16",
    "reason": "Conservative Windows/TDR launch guard: max size 4096"
  },
  {
    "task": 21,
    "size": 8000,
    "dtype": "fp32",
    "name": "shared32",
    "reason": "Conservative Windows/TDR launch guard: max size 4096"
  },
  {
    "task": 21,
    "size": 8000,
    "dtype": "fp32",
    "name": "register32x8",
    "reason": "Conservative Windows/TDR launch guard: max size 4096"
  },
  {
    "task": 22,
    "size": 8000,
    "dtype": "fp16",
    "name": "naive-strided",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 22,
    "size": 8000,
    "dtype": "fp16",
    "name": "naive-coalesced",
    "reason": "Conservative Windows/TDR launch guard: max size 1024"
  },
  {
    "task": 22,
    "size": 8000,
    "dtype": "fp16",
    "name": "shared8",
    "reason": "Conservative Windows/TDR launch guard: max size 2048"
  },
  {
    "task": 22,
    "size": 8000,
    "dtype": "fp16",
    "name": "shared16",
    "reason": "Conservative Windows/TDR launch guard: max size 4096"
  },
  {
    "task": 22,
    "size": 8000,
    "dtype": "fp16",
    "name": "shared32",
    "reason": "Conservative Windows/TDR launch guard: max size 4096"
  },
  {
    "task": 22,
    "size": 8000,
    "dtype": "fp16",
    "name": "register32x8",
    "reason": "Conservative Windows/TDR launch guard: max size 4096"
  },
  {
    "task": 23,
    "size": 8000,
    "dtype": "bf16",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 23,
    "size": 8000,
    "dtype": "bf16",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 23,
    "size": 8000,
    "dtype": "bf16",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 23,
    "size": 8000,
    "dtype": "bf16",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 23,
    "size": 8000,
    "dtype": "bf16",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 23,
    "size": 8000,
    "dtype": "bf16",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 24,
    "size": 8000,
    "dtype": "tf32_allowed",
    "name": "naive-strided",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 24,
    "size": 8000,
    "dtype": "tf32_allowed",
    "name": "naive-coalesced",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 24,
    "size": 8000,
    "dtype": "tf32_allowed",
    "name": "shared8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 24,
    "size": 8000,
    "dtype": "tf32_allowed",
    "name": "shared16",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 24,
    "size": 8000,
    "dtype": "tf32_allowed",
    "name": "shared32",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  },
  {
    "task": 24,
    "size": 8000,
    "dtype": "tf32_allowed",
    "name": "register32x8",
    "reason": "No native implementation registered for this precision; library policy experiment only"
  }
]
```

## Failures
```json
[]
```

CUDA-event stream intervals may include enqueue gaps for tiny shapes; separate host samples are in raw results.
Ratios >1 are faster than the named measured baseline; invalid quality yields null ratios.
Native FP16 uses SIMT FP32 accumulation, not Tensor Core instructions. TF32 is an allowed library policy, not verified execution.
Tensor bytes are per implementation; allocator peak in raw tasks covers all case buffers together, not isolated per-kernel peak.