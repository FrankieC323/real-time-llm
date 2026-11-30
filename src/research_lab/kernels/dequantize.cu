#include <cuda_fp16.h>
// Same mapping, group axis, block, arithmetic and FP16 materialization for both widths.
extern "C" __global__ void dequantize(const signed char* packed, const float* scales,
                                     half* weights, int count, int columns) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int code = packed[i];
    int group = (i / (128 * columns)) * columns + i % columns;
    weights[i] = __float2half_rn((float)code * scales[group]);
}
