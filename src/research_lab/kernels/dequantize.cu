#include <cuda_fp16.h>
// Same mapping, group axis, block, arithmetic and FP16 materialization for both widths.
extern "C" __global__ void dequantize(const signed char* packed, const float* scales,
                                     half* weights, int count, int columns) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
#if BITS == 8
    int code = packed[i];
#else
    unsigned char byte = reinterpret_cast<const unsigned char*>(packed)[i / 2];
    int code = (byte >> (4 * (i % 2))) & 15;
    if (code >= 8) code -= 16;
#endif
    int group = (i / (128 * columns)) * columns + i % columns;
    weights[i] = __float2half_rn((float)code * scales[group]);
}
