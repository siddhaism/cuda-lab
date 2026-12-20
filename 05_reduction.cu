// Lesson 05 — Parallel reduction: the most important pattern for understanding collectives.
//
// A "reduce" turns N values into 1. On a GPU we do it hierarchically:
//     thread (sequential sum)  ->  warp (shuffles)  ->  block (shared mem)  ->  grid (atomics)
// This is EXACTLY the same hierarchy NCCL uses across GPUs and nodes:
//     intra-GPU            ->  intra-node (NVLink)  ->  inter-node (InfiniBand)
// You reduce as much as possible at the fast, local level before going to the slow, wide one.
//
// Versions (each one fixes the previous one's bottleneck):
//   v0 atomic      : every thread atomicAdd()s into one address -> serialized at L2.
//   v1 shared tree : block reduces in shared memory (log2 steps, __syncthreads each), 1 atomic/block.
//   v2 warp shuffle: registers -> registers via __shfl_down_sync; no smem/barrier inside a warp.
//   v3 + grid-stride + float4 : each thread first sums many elements -> few blocks, few atomics,
//                               wide loads. This one should hit ~HBM bandwidth.
//
// Data: small zero-mean integers stored as floats, so every partial sum stays far below 2^24,
// is exactly representable, and *any* summation order gives the bit-exact answer. (Real data: float addition is not
// associative — parallel reductions give slightly different results than sequential ones.)
#include "common.cuh"
#include <vector>

__global__ void reduce_v0_atomic(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, x[i]);
}

__global__ void reduce_v1_shared(const float* x, float* out, int n) {
  extern __shared__ float s[];  // size given at launch (3rd <<<>>> arg)
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  s[tid] = (i < n) ? x[i] : 0.f;
  __syncthreads();
  // Tree: 256 -> 128 -> 64 -> ... -> 1. "Sequential addressing" keeps active threads
  // contiguous so whole warps retire early (no divergence within a warp until stride<32).
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);
}

// Reduce across the 32 lanes of a warp. After this, lane 0 holds the warp's sum.
// Each step, lane i adds the value from lane i+offset: 16, 8, 4, 2, 1  (5 steps for 32 lanes).
__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

// Block reduce = warp reduce, write 1 value per warp to smem, then warp 0 reduces those.
__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float warp_sums[32];  // max 1024 threads = 32 warps
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  v = warp_reduce_sum(v);
  if (lane == 0) warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int nwarps = blockDim.x / 32;
    v = (lane < nwarps) ? warp_sums[lane] : 0.f;
    v = warp_reduce_sum(v);
  }
  return v;  // valid in thread 0
}

__global__ void reduce_v2_warp(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = (i < n) ? x[i] : 0.f;
  v = block_reduce_sum(v);
  if (threadIdx.x == 0) atomicAdd(out, v);
}

__global__ void reduce_v3_gridstride_vec4(const float* x, float* out, int n) {
  float v = 0.f;
  int n4 = n / 4;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
    float4 q = x4[i];
    v += (q.x + q.y) + (q.z + q.w);
  }
  // tail (n not divisible by 4): handled by the first few threads of block 0
  if (blockIdx.x == 0 && threadIdx.x < n % 4) v += x[n4 * 4 + threadIdx.x];
  v = block_reduce_sum(v);
  if (threadIdx.x == 0) atomicAdd(out, v);
}

int main() {
  const int n = (1 << 26) + 3;  // 64M floats = 256 MB
  std::vector<float> h(n);
  double ref = 0;
  uint32_t seed = 12345;
  for (int i = 0; i < n; ++i) {
    seed = seed * 1664525u + 1013904223u;
    h[i] = (float)(2 * (int)(seed >> 29) - 7);  // odd integers in [-7, 7], mean exactly 0
    ref += h[i];
  }
  float *dx, *dout;
  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dx, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  int sms;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  printf("sum of %d floats, reference = %.0f\n\n", n, ref);
  printf("%-28s %9s %9s  %s\n", "kernel", "ms", "GB/s", "result");

  auto run = [&](const char* name, auto launch) {
    auto once = [&] { CUDA_CHECK(cudaMemsetAsync(dout, 0, sizeof(float))); launch(); };
    float ms = time_ms(once, 10, 2);
    CUDA_CHECK_LAUNCH();
    float got;
    CUDA_CHECK(cudaMemcpy(&got, dout, sizeof(float), cudaMemcpyDeviceToHost));
    printf("%-28s %9.3f %9.1f  %.0f %s\n", name, ms, gbps(n * 4.0, ms), got,
           got == (float)ref ? "OK" : "WRONG");
  };
  const int B = 256;
  int grid = (int)cdiv(n, B);
  run("v0 atomic per element", [&] { reduce_v0_atomic<<<grid, B>>>(dx, dout, n); });
  run("v1 shared-memory tree", [&] { reduce_v1_shared<<<grid, B, B * sizeof(float)>>>(dx, dout, n); });
  run("v2 warp shuffle", [&] { reduce_v2_warp<<<grid, B>>>(dx, dout, n); });
  run("v3 grid-stride + float4", [&] { reduce_v3_gridstride_vec4<<<sms * 8, 512>>>(dx, dout, n); });
  printf("\nv1 and v2 still issue one same-address atomic per block (%d blocks) — that, not the\n"
         "reduction itself, limits them. v3 uses only %d blocks. Compare with ~1850 GB/s from lesson 03.\n",
         grid, sms * 8);

  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dout));
  return 0;
}
