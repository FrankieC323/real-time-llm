// Trusted, versioned kernels. Half storage uses FP32 accumulation; no fast-math.
#ifdef HALF_STORAGE
#include <cuda_fp16.h>
typedef __half scalar;
__device__ __forceinline__ float load(scalar x) { return __half2float(x); }
__device__ __forceinline__ scalar store(float x) { return __float2half_rn(x); }
#else
typedef float scalar;
__device__ __forceinline__ float load(scalar x) { return x; }
__device__ __forceinline__ scalar store(float x) { return x; }
#endif

extern "C" __global__ void matmul(const scalar* A, const scalar* B, scalar* C, int n) {
#if METHOD == 0 || METHOD == 1
  // METHOD=0 deliberately maps neighboring lanes to strided output rows.
#if METHOD == 0
  int row=blockIdx.y*blockDim.x+threadIdx.x, col=blockIdx.x*blockDim.y+threadIdx.y;
#else
  int row=blockIdx.y*blockDim.y+threadIdx.y, col=blockIdx.x*blockDim.x+threadIdx.x;
#endif
  if(row<n && col<n) {
    float sum=0;
    for(int k=0;k<n;k++) sum=fmaf(load(A[row*n+k]),load(B[k*n+col]),sum);
    C[row*n+col]=store(sum);
  }
#elif METHOD == 2
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  int x=threadIdx.x,y=threadIdx.y,row=blockIdx.y*TILE+y,col=blockIdx.x*TILE+x;
  float sum=0;
  for(int base=0;base<n;base+=TILE) {
    As[y][x]=(row<n && base+x<n)?load(A[row*n+base+x]):0;
    Bs[y][x]=(base+y<n && col<n)?load(B[(base+y)*n+col]):0;
    __syncthreads();
    #pragma unroll
    for(int k=0;k<TILE;k++) sum=fmaf(As[y][k],Bs[k][x],sum);
    __syncthreads();
  }
  if(row<n && col<n) C[row*n+col]=store(sum);
#elif METHOD == 3
  // 32x8 threads compute a 32x32 output tile; four accumulators per thread.
  __shared__ float As[32][32],Bs[32][32];
  int x=threadIdx.x,y=threadIdx.y,col=blockIdx.x*32+x;
  float sums[4]={0,0,0,0};
  for(int base=0;base<n;base+=32) {
    #pragma unroll
    for(int i=0;i<4;i++) {
      int r=blockIdx.y*32+y+8*i,k=base+y+8*i;
      As[y+8*i][x]=(r<n && base+x<n)?load(A[r*n+base+x]):0;
      Bs[y+8*i][x]=(k<n && col<n)?load(B[k*n+col]):0;
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<32;k++) {
      float value=Bs[k][x];
      #pragma unroll
      for(int i=0;i<4;i++) sums[i]=fmaf(As[y+8*i][k],value,sums[i]);
    }
    __syncthreads();
  }
  #pragma unroll
  for(int i=0;i<4;i++) {
    int row=blockIdx.y*32+y+8*i;
    if(row<n && col<n) C[row*n+col]=store(sums[i]);
  }
#endif
}
