// Lesson 03 — The memory system: PCIe vs HBM, pinned memory, coalescing.
//
// Concepts
//   * Host<->device copies go over PCIe (here: an H100 *PCIe* card) — ~25-55 GB/s.
//     Device memory (HBM) is ~2 TB/s. Moving data across PCIe is the #1 thing to avoid.
//   * Pageable host memory (malloc) must be staged through a pinned buffer by the driver.
//     Pinned (page-locked) memory (cudaMallocHost) is DMA'd directly: faster, and
//     required for truly asynchronous copies (lesson 09).
//   * Coalescing: the 32 threads of a warp should access *consecutive* addresses so the
//     hardware can combine them into few wide memory transactions. Strided access
//     wastes bandwidth because whole 32-byte sectors get fetched for one useful float.
//   * Vectorized loads (float4) move 16 bytes per instruction -> fewer instructions.
#include "common.cuh"
#include <cstring>

__global__ void copy_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i];
}

__global__ void copy_float4(const float4* __restrict__ in, float4* __restrict__ out, size_t n4) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n4) out[i] = in[i];
}

// Thread i touches element (i * stride) % n. stride=1 is coalesced.
__global__ void strided_copy(const float* __restrict__ in, float* __restrict__ out, size_t n,
                             int stride) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    size_t j = (i * stride) % n;
    out[j] = in[j];
  }
}

int main() {
  const size_t n = 1ull << 28;  // 256M floats = 1 GiB
  const size_t bytes = n * sizeof(float);
  printf("buffer size: %.0f MiB\n\n", bytes / double(1 << 20));

  float *d_a, *d_b;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  float* h_pageable = (float*)malloc(bytes);
  float* h_pinned;
  CUDA_CHECK(cudaMallocHost(&h_pinned, bytes));
  memset(h_pageable, 1, bytes);
  memset(h_pinned, 1, bytes);

  printf("--- host <-> device (PCIe) ---\n");
  float ms;
  ms = time_ms([&] { CUDA_CHECK(cudaMemcpy(d_a, h_pageable, bytes, cudaMemcpyHostToDevice)); }, 5, 1);
  printf("H2D pageable : %6.1f GB/s\n", gbps(bytes, ms));
  ms = time_ms([&] { CUDA_CHECK(cudaMemcpy(d_a, h_pinned, bytes, cudaMemcpyHostToDevice)); }, 5, 1);
  printf("H2D pinned   : %6.1f GB/s\n", gbps(bytes, ms));
  ms = time_ms([&] { CUDA_CHECK(cudaMemcpy(h_pageable, d_a, bytes, cudaMemcpyDeviceToHost)); }, 5, 1);
  printf("D2H pageable : %6.1f GB/s\n", gbps(bytes, ms));
  ms = time_ms([&] { CUDA_CHECK(cudaMemcpy(h_pinned, d_a, bytes, cudaMemcpyDeviceToHost)); }, 5, 1);
  printf("D2H pinned   : %6.1f GB/s\n", gbps(bytes, ms));

  // A device copy reads AND writes every byte -> count 2x bytes.
  printf("\n--- on-device (HBM) ---\n");
  ms = time_ms([&] { CUDA_CHECK(cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice)); });
  printf("cudaMemcpy D2D     : %7.1f GB/s\n", gbps(2.0 * bytes, ms));
  ms = time_ms([&] { copy_kernel<<<cdiv(n, 256), 256>>>(d_a, d_b, n); });
  printf("copy_kernel float  : %7.1f GB/s\n", gbps(2.0 * bytes, ms));
  ms = time_ms([&] { copy_float4<<<cdiv(n / 4, 256), 256>>>((float4*)d_a, (float4*)d_b, n / 4); });
  printf("copy_kernel float4 : %7.1f GB/s\n", gbps(2.0 * bytes, ms));

  printf("\n--- coalescing: stride between neighbouring threads ---\n");
  for (int stride : {1, 2, 4, 8, 16, 32, 33}) {
    ms = time_ms([&] { strided_copy<<<cdiv(n, 256), 256>>>(d_a, d_b, n, stride); }, 5, 1);
    printf("stride %2d : %7.1f GB/s useful\n", stride, gbps(2.0 * bytes, ms));
  }
  printf("(each doubling of the stride ~halves useful bandwidth: memory moves in 32-byte sectors,\n"
         " so at stride >= 8 floats every useful 4 bytes costs a whole sector)\n");

  free(h_pageable);
  CUDA_CHECK(cudaFreeHost(h_pinned));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  return 0;
}
