// Lesson 08 — Prefix sum (scan): a collective where every rank gets a *different* answer.
//
// inclusive_scan([3,1,4,1,5]) = [3,4,8,9,14].  Used for: stream compaction, radix sort,
// allocating output slots, computing offsets in MoE token routing, etc.
//
// Hierarchy again:
//   1. warp scan with __shfl_up_sync                  (lesson 06)
//   2. block scan: scan each warp, scan the warp totals, add each warp's offset
//   3. device scan (multi-block, "scan-then-propagate"):
//        a) each block scans its chunk and writes its total to block_sums[]
//        b) recursively scan block_sums[]  (a smaller instance of the same problem!)
//        c) add block_sums[b-1] to every element of block b
// Then we compare against CUB (cub::DeviceScan), which uses a smarter single-pass
// "decoupled look-back" algorithm. In real code: use CUB.
#include "common.cuh"
#include <cub/cub.cuh>
#include <vector>

constexpr int BLOCK = 1024;

__device__ __forceinline__ int warp_inclusive_scan(int v) {
  int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int up = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += up;
  }
  return v;
}

__device__ int block_inclusive_scan(int v) {
  __shared__ int warp_totals[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_inclusive_scan(v);
  if (lane == 31) warp_totals[warp] = v;  // last lane holds the warp total
  __syncthreads();
  if (warp == 0) {
    int t = (lane < blockDim.x / 32) ? warp_totals[lane] : 0;
    warp_totals[lane] = warp_inclusive_scan(t);
  }
  __syncthreads();
  if (warp > 0) v += warp_totals[warp - 1];  // offset = sum of all earlier warps
  return v;
}

__global__ void scan_blocks(const int* in, int* out, int* block_sums, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int v = block_inclusive_scan(i < n ? in[i] : 0);
  if (i < n) out[i] = v;
  if (block_sums && threadIdx.x == blockDim.x - 1) block_sums[blockIdx.x] = v;
}

__global__ void add_offsets(int* out, const int* scanned_block_sums, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x > 0 && i < n) out[i] += scanned_block_sums[blockIdx.x - 1];
}

// Recursive multi-block scan. `tmp` must hold enough space for all levels' block sums.
void device_scan(const int* in, int* out, int n, int* tmp) {
  int nblocks = (int)cdiv(n, BLOCK);
  if (nblocks == 1) {
    scan_blocks<<<1, BLOCK>>>(in, out, nullptr, n);
    return;
  }
  int* block_sums = tmp;
  scan_blocks<<<nblocks, BLOCK>>>(in, out, block_sums, n);
  device_scan(block_sums, block_sums, nblocks, tmp + nblocks);  // in-place is safe here
  add_offsets<<<nblocks, BLOCK>>>(out, block_sums, n);
}

int main() {
  const int n = (1 << 26) + 77;
  std::vector<int> h(n), ref(n), got(n);
  for (int i = 0; i < n; ++i) h[i] = (i * 2654435761u >> 28) & 3;  // 0..3, sum fits in int32
  long long acc = 0;
  for (int i = 0; i < n; ++i) { acc += h[i]; ref[i] = (int)acc; }

  int *din, *dout, *dtmp;
  CUDA_CHECK(cudaMalloc(&din, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dout, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dtmp, (n / BLOCK + 1024) * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(din, h.data(), n * sizeof(int), cudaMemcpyHostToDevice));

  auto check = [&](const char* name, float ms) {
    CUDA_CHECK(cudaMemcpy(got.data(), dout, n * sizeof(int), cudaMemcpyDeviceToHost));
    int bad = -1;
    for (int i = 0; i < n && bad < 0; ++i)
      if (got[i] != ref[i]) bad = i;
    // scan reads n ints and writes n ints at minimum
    printf("%-30s %7.3f ms  %7.1f GB/s  %s", name, ms, gbps(8.0 * n, ms), bad < 0 ? "OK\n" : "WRONG");
    if (bad >= 0) printf(" at %d: got %d want %d\n", bad, got[bad], ref[bad]);
  };

  printf("inclusive scan of %d ints\n", n);
  float ms = time_ms([&] { device_scan(din, dout, n, dtmp); }, 10);
  CUDA_CHECK_LAUNCH();
  check("ours: scan-then-propagate", ms);

  size_t temp_bytes = 0;
  cub::DeviceScan::InclusiveSum(nullptr, temp_bytes, din, dout, n);  // query temp size
  void* dcub;
  CUDA_CHECK(cudaMalloc(&dcub, temp_bytes));
  ms = time_ms([&] { cub::DeviceScan::InclusiveSum(dcub, temp_bytes, din, dout, n); }, 10);
  check("cub::DeviceScan::InclusiveSum", ms);

  CUDA_CHECK(cudaFree(din)); CUDA_CHECK(cudaFree(dout));
  CUDA_CHECK(cudaFree(dtmp)); CUDA_CHECK(cudaFree(dcub));
  return 0;
}
