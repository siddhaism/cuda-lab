// Lesson 04 — Shared memory & tiling, step by step on SGEMM (C = A * B, row-major, n x n).
//
// Concepts
//   * Naive matmul re-reads A and B from global memory n times -> memory bound.
//   * __shared__ memory: on-chip, per-block scratchpad (~100x lower latency than HBM).
//     Load a tile once, reuse it TILE times. Needs __syncthreads() barriers:
//       - after loading (everyone's loads visible before anyone reads)
//       - after computing (nobody overwrites the tile while others still read it)
//   * Register blocking ("thread coarsening"): each thread computes a 4x4 patch of C,
//     reusing values held in registers -> even fewer shared memory loads per FLOP.
//   * cuBLAS is the reference. Look at the gap — that's why libraries exist.
#include "common.cuh"
#include <cublas_v2.h>
#include <vector>
#include <cmath>

// --- v1: naive. One thread per C element. ---
__global__ void mm_naive(const float* A, const float* B, float* C, int n) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < n && col < n) {
    float acc = 0.f;
    for (int k = 0; k < n; ++k) acc += A[row * n + k] * B[k * n + col];
    C[row * n + col] = acc;
  }
}

// --- v2: shared-memory tiles. Block of TxT threads computes a TxT tile of C. ---
template <int T>
__global__ void mm_tiled(const float* A, const float* B, float* C, int n) {
  __shared__ float As[T][T];
  __shared__ float Bs[T][T];
  int tx = threadIdx.x, ty = threadIdx.y;
  int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
  float acc = 0.f;
  for (int t = 0; t < n; t += T) {
    // cooperative load: every thread loads ONE element of each tile (coalesced along tx)
    As[ty][tx] = (row < n && t + tx < n) ? A[row * n + t + tx] : 0.f;
    Bs[ty][tx] = (t + ty < n && col < n) ? B[(t + ty) * n + col] : 0.f;
    __syncthreads();
    for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < n && col < n) C[row * n + col] = acc;
}

// --- v3: tiles + register blocking. 16x16 threads compute a 64x64 tile; 4x4 per thread. ---
constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
__global__ void mm_regblock(const float* A, const float* B, float* C, int n) {
  __shared__ float As[BK][BM];  // stored transposed: As[k][m]
  __shared__ float Bs[BK][BN];
  int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;  // 256 threads
  int rowBase = blockIdx.y * BM, colBase = blockIdx.x * BN;
  float acc[TM][TN] = {};
  for (int k0 = 0; k0 < n; k0 += BK) {
    for (int i = tid; i < BM * BK; i += 256) {
      int m = i / BK, k = i % BK, r = rowBase + m, c = k0 + k;
      As[k][m] = (r < n && c < n) ? A[r * n + c] : 0.f;
    }
    for (int i = tid; i < BK * BN; i += 256) {
      int k = i / BN, j = i % BN, r = k0 + k, c = colBase + j;
      Bs[k][j] = (r < n && c < n) ? B[r * n + c] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[k][ty * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];  // 16 FMAs per 8 smem loads
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) {
      int r = rowBase + ty * TM + i, c = colBase + tx * TN + j;
      if (r < n && c < n) C[r * n + c] = acc[i][j];
    }
}

static double max_rel_err(const std::vector<float>& x, const std::vector<float>& ref) {
  double e = 0;
  for (size_t i = 0; i < x.size(); ++i)
    e = fmax(e, fabs(x[i] - ref[i]) / (fabs(ref[i]) + 1e-3));
  return e;
}

int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 4096;
  size_t bytes = (size_t)n * n * sizeof(float);
  double flops = 2.0 * n * n * (double)n;
  printf("SGEMM n=%d  (%.1f GFLOP per multiply)\n\n", n, flops / 1e9);

  std::vector<float> hA((size_t)n * n), hB((size_t)n * n), hC((size_t)n * n), hRef((size_t)n * n);
  for (size_t i = 0; i < hA.size(); ++i) {
    hA[i] = (float)((i * 7 % 13) - 6) / 6.f;
    hB[i] = (float)((i * 3 % 11) - 5) / 5.f;
  }
  float *A, *B, *C;
  CUDA_CHECK(cudaMalloc(&A, bytes));
  CUDA_CHECK(cudaMalloc(&B, bytes));
  CUDA_CHECK(cudaMalloc(&C, bytes));
  CUDA_CHECK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));

  // cuBLAS is column-major. Row-major C = A*B is column-major C^T = B^T * A^T,
  // so we just swap the operands. (Classic trick.)
  cublasHandle_t h;
  cublasCreate(&h);
  const float one = 1.f, zero = 0.f;
  auto run_cublas = [&] { cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero, C, n); };
  float ms = time_ms(run_cublas, 10);
  CUDA_CHECK(cudaMemcpy(hRef.data(), C, bytes, cudaMemcpyDeviceToHost));
  printf("%-22s %8.2f ms  %7.1f TFLOP/s  (reference)\n", "cuBLAS SGEMM", ms, flops / ms / 1e9);

  auto report = [&](const char* name, float ms) {
    CUDA_CHECK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
    printf("%-22s %8.2f ms  %7.1f TFLOP/s  max rel err %.1e\n", name, ms, flops / ms / 1e9,
           max_rel_err(hC, hRef));
  };

  dim3 b16(16, 16), g16(cdiv(n, 16), cdiv(n, 16));
  CUDA_CHECK(cudaMemset(C, 0, bytes));
  report("naive (16x16)", time_ms([&] { mm_naive<<<g16, b16>>>(A, B, C, n); }, 3, 1));

  dim3 b32(32, 32), g32(cdiv(n, 32), cdiv(n, 32));
  CUDA_CHECK(cudaMemset(C, 0, bytes));
  report("tiled smem (32x32)", time_ms([&] { mm_tiled<32><<<g32, b32>>>(A, B, C, n); }, 5, 1));

  dim3 gR(cdiv(n, BN), cdiv(n, BM));
  CUDA_CHECK(cudaMemset(C, 0, bytes));
  report("tiled + 4x4 regblock", time_ms([&] { mm_regblock<<<gR, b16>>>(A, B, C, n); }, 5, 1));
  CUDA_CHECK_LAUNCH();

  printf("\nNext steps the pros take: float4 loads, double-buffering with cp.async / TMA,\n"
         "and Tensor Cores (wmma / wgmma) — cuBLAS with TF32/BF16 is ~10x faster still.\n");
  cublasDestroy(h);
  CUDA_CHECK(cudaFree(A));
  CUDA_CHECK(cudaFree(B));
  CUDA_CHECK(cudaFree(C));
  return 0;
}
