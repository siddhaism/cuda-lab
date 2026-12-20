// Lesson 02 — Memory management, indexing, bounds checks, grid-stride loops, errors.
//
// Concepts
//   * Host (CPU) and device (GPU) memory are separate: cudaMalloc / cudaMemcpy / cudaFree.
//   * Each thread computes one global index i = blockIdx.x * blockDim.x + threadIdx.x.
//   * n is rarely a multiple of the block size -> always guard with `if (i < n)`.
//   * Grid-stride loop: a fixed-size grid loops over any n. Decouples grid size from n.
//   * Error handling: bad launch configs are caught by cudaGetLastError().
//
// Try:  compute-sanitizer ./bin/02_vector_add    (detects out-of-bounds accesses)
#include "common.cuh"
#include <vector>
#include <cmath>

__global__ void vadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];  // the bounds check matters!
}

__global__ void vadd_grid_stride(const float* a, const float* b, float* c, int n) {
  int stride = blockDim.x * gridDim.x;  // total threads in the grid
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) c[i] = a[i] + b[i];
}

static bool check(const std::vector<float>& c, const std::vector<float>& a,
                  const std::vector<float>& b) {
  for (size_t i = 0; i < c.size(); ++i)
    if (std::fabs(c[i] - (a[i] + b[i])) > 1e-6f) {
      printf("  MISMATCH at %zu: %f vs %f\n", i, c[i], a[i] + b[i]);
      return false;
    }
  return true;
}

int main() {
  const int n = (1 << 24) + 123;  // deliberately NOT a multiple of the block size
  const size_t bytes = n * sizeof(float);
  std::vector<float> a(n), b(n), c(n);
  for (int i = 0; i < n; ++i) { a[i] = i * 0.5f; b[i] = 1.0f / (1 + i % 100); }

  float *da, *db, *dc;
  CUDA_CHECK(cudaMalloc(&da, bytes));
  CUDA_CHECK(cudaMalloc(&db, bytes));
  CUDA_CHECK(cudaMalloc(&dc, bytes));
  CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));

  // 1) one thread per element
  int block = 256;
  int grid = (int)cdiv(n, block);
  vadd<<<grid, block>>>(da, db, dc, n);
  CUDA_CHECK_LAUNCH();
  CUDA_CHECK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));  // implicit sync
  printf("vadd            <<<%d, %d>>> : %s\n", grid, block, check(c, a, b) ? "OK" : "FAIL");

  // 2) grid-stride: a small grid (4 blocks per SM) still covers all n elements
  int sms;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CUDA_CHECK(cudaMemset(dc, 0, bytes));
  vadd_grid_stride<<<4 * sms, block>>>(da, db, dc, n);
  CUDA_CHECK_LAUNCH();
  CUDA_CHECK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));
  printf("vadd_grid_stride<<<%d, %d>>> : %s\n", 4 * sms, block, check(c, a, b) ? "OK" : "FAIL");

  // 3) block-size sweep. Vector add reads 2 floats and writes 1 -> 12 bytes / element.
  //    It is *memory bound*: performance is measured in GB/s, not FLOPs.
  printf("\nblock size sweep (effective bandwidth = 12 bytes * n / time):\n");
  for (int bs : {32, 64, 128, 256, 512, 1024}) {
    int g = (int)cdiv(n, bs);
    float ms = time_ms([&] { vadd<<<g, bs>>>(da, db, dc, n); });
    printf("  block %4d : %.3f ms  %7.1f GB/s\n", bs, ms, gbps(12.0 * n, ms));
  }

  // 4) Error handling: 2048 threads per block exceeds the 1024 limit.
  printf("\nlaunching with 2048 threads/block on purpose...\n");
  vadd<<<1, 2048>>>(da, db, dc, n);
  cudaError_t err = cudaGetLastError();  // also *clears* this (non-sticky) error
  printf("  cudaGetLastError -> %s (%s)\n", cudaGetErrorName(err), cudaGetErrorString(err));
  printf("  Without this check the kernel would just silently not run!\n");

  CUDA_CHECK(cudaFree(da));
  CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dc));
  return 0;
}
