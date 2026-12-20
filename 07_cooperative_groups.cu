// Lesson 07 — Cooperative Groups: collectives at warp, block and *grid* scope.
//
// Cooperative Groups (CG) turn "a set of threads" into a first-class object you can
// sync() and run collectives on (cg::reduce, cg::inclusive_scan, shfl...).
//   cg::this_thread_block()        -> the block               (block.sync() == __syncthreads())
//   cg::tiled_partition<32>(block) -> warps as groups
//   cg::tiled_partition<8>(block)  -> sub-warp groups ("sub-communicators")
//   cg::this_grid()                -> ALL threads of the kernel; grid.sync() is a global barrier.
//
// Grid-wide sync only works if every block is resident at the same time, so the kernel
// must be launched with cudaLaunchCooperativeKernel and a grid no larger than
// (blocks per SM that fit) x (#SMs). Otherwise it would deadlock — the runtime refuses.
//
// The demo: normalize a vector so it sums to 1:  x[i] /= sum(x).
// That needs an AllReduce (every thread needs the global sum). Two ways:
//   A) 3 kernel launches (kernel boundaries are the "barrier")
//   B) 1 cooperative kernel with grid.sync() between phases
#include "common.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <vector>
#include <cmath>
namespace cg = cooperative_groups;

// ---------- Part 1: block / tile collectives ----------
__global__ void tile_demo(int* out_warp, int* out_tile8, int* out_block) {
  cg::thread_block block = cg::this_thread_block();
  auto warp = cg::tiled_partition<32>(block);
  auto tile8 = cg::tiled_partition<8>(block);
  int v = block.thread_rank();

  int warp_sum = cg::reduce(warp, v, cg::plus<int>());   // allreduce within each warp
  int tile_sum = cg::reduce(tile8, v, cg::plus<int>());  // allreduce within each group of 8

  __shared__ int warp_sums[32];
  if (warp.thread_rank() == 0) warp_sums[warp.meta_group_rank()] = warp_sum;
  block.sync();
  if (warp.meta_group_rank() == 0) {
    int s = warp.thread_rank() < warp.meta_group_size() ? warp_sums[warp.thread_rank()] : 0;
    s = cg::reduce(warp, s, cg::plus<int>());
    if (warp.thread_rank() == 0) *out_block = s;
  }
  out_warp[block.thread_rank()] = warp_sum;
  out_tile8[block.thread_rank()] = tile_sum;
}

// ---------- Part 2: grid-wide AllReduce ----------
__device__ float block_sum(cg::thread_block block, float v) {
  __shared__ float s[32];
  auto warp = cg::tiled_partition<32>(block);
  v = cg::reduce(warp, v, cg::plus<float>());
  if (warp.thread_rank() == 0) s[warp.meta_group_rank()] = v;
  block.sync();
  v = (block.thread_rank() < warp.meta_group_size()) ? s[block.thread_rank()] : 0.f;
  if (warp.meta_group_rank() == 0) v = cg::reduce(warp, v, cg::plus<float>());
  block.sync();  // s[] may be reused by the next call
  return v;      // valid in thread 0
}

// Version A: three separate kernels.
__global__ void partial_sums(const float* x, float* partials, int n) {
  float v = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) v += x[i];
  v = block_sum(cg::this_thread_block(), v);
  if (threadIdx.x == 0) partials[blockIdx.x] = v;
}
__global__ void final_sum(const float* partials, float* total, int nparts) {
  float v = 0;
  for (int i = threadIdx.x; i < nparts; i += blockDim.x) v += partials[i];
  v = block_sum(cg::this_thread_block(), v);
  if (threadIdx.x == 0) *total = v;
}
__global__ void scale(float* x, const float* total, int n) {
  float inv = 1.f / *total;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) x[i] *= inv;
}

// Version B: one cooperative kernel. Phases are separated by grid.sync().
__global__ void normalize_coop(float* x, float* partials, float* total, int n) {
  cg::grid_group grid = cg::this_grid();
  cg::thread_block block = cg::this_thread_block();

  // phase 1: each block reduces its slice
  float v = 0;
  for (int i = grid.thread_rank(); i < n; i += grid.size()) v += x[i];
  v = block_sum(block, v);
  if (block.thread_rank() == 0) partials[blockIdx.x] = v;
  grid.sync();  // every partial is now written and visible to all blocks

  // phase 2: block 0 reduces the partials
  if (blockIdx.x == 0) {
    float s = 0;
    for (int i = block.thread_rank(); i < gridDim.x; i += block.size()) s += partials[i];
    s = block_sum(block, s);
    if (block.thread_rank() == 0) *total = s;
  }
  grid.sync();  // the total is visible to all blocks -> this is the "broadcast" half

  // phase 3: everyone uses the all-reduced value
  float inv = 1.f / *total;
  for (int i = grid.thread_rank(); i < n; i += grid.size()) x[i] *= inv;
}

int main() {
  // ---- Part 1
  const int T = 128;
  int *dw, *dt, *db, hw[T], ht[T], hb;
  CUDA_CHECK(cudaMalloc(&dw, T * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dt, T * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&db, sizeof(int)));
  tile_demo<<<1, T>>>(dw, dt, db);
  CUDA_CHECK_LAUNCH();
  CUDA_CHECK(cudaMemcpy(hw, dw, sizeof(hw), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ht, dt, sizeof(ht), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&hb, db, sizeof(int), cudaMemcpyDeviceToHost));
  printf("Block of %d threads, v = thread_rank:\n", T);
  printf("  warp allreduce   (threads 0,32,64,96): %d %d %d %d\n", hw[0], hw[32], hw[64], hw[96]);
  printf("  tile<8> allreduce(threads 0,8,16,24) : %d %d %d %d\n", ht[0], ht[8], ht[16], ht[24]);
  printf("  block reduce                         : %d (expect %d)\n\n", hb, T * (T - 1) / 2);

  // ---- Part 2
  const int n = 1 << 26;
  std::vector<float> h(n);
  double ref = 0;
  for (int i = 0; i < n; ++i) { h[i] = (float)(i % 4); ref += h[i]; }
  float *dx, *dpart, *dtot;
  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dtot, sizeof(float)));

  int dev = 0, sms, coop;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev));
  if (!coop) { printf("device does not support cooperative launch\n"); return 1; }
  const int B = 512;
  int blocks_per_sm;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, normalize_coop, B, 0));
  int grid = blocks_per_sm * sms;  // the max grid that can be co-resident
  printf("Grid AllReduce: %d floats, coop grid = %d blocks/SM x %d SMs = %d blocks of %d\n", n,
         blocks_per_sm, sms, grid, B);
  CUDA_CHECK(cudaMalloc(&dpart, grid * sizeof(float)));

  auto reset = [&] { CUDA_CHECK(cudaMemcpy(dx, h.data(), n * sizeof(float), cudaMemcpyHostToDevice)); };
  auto verify = [&](const char* name, float ms) {
    std::vector<float> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), dx, n * sizeof(float), cudaMemcpyDeviceToHost));
    double s = 0, maxerr = 0;
    for (int i = 0; i < n; ++i) {
      s += out[i];
      maxerr = fmax(maxerr, fabs(out[i] - h[i] / ref));
    }
    printf("  %-34s %.3f ms   sum(x) after = %.6f  max err %.1e\n", name, ms, s, maxerr);
  };

  // Both versions are idempotent after the first run (sum is already 1), so we can time
  // repeated runs with warm-up and still verify the result afterwards.
  reset();
  float msA = time_ms([&] {
    partial_sums<<<grid, B>>>(dx, dpart, n);
    final_sum<<<1, 1024>>>(dpart, dtot, grid);
    scale<<<grid, B>>>(dx, dtot, n);
  }, 10);
  CUDA_CHECK_LAUNCH();
  verify("A) 3 kernels", msA);

  reset();
  void* args[] = {&dx, &dpart, &dtot, (void*)&n};
  float msB = time_ms([&] {
    CUDA_CHECK(cudaLaunchCooperativeKernel((void*)normalize_coop, grid, B, args, 0, 0));
  }, 10);
  verify("B) 1 cooperative kernel + grid.sync", msB);
  printf("  grid.sync() isn't free: it's a global barrier through memory. It pays off when it\n"
         "  replaces MANY small launches (e.g. iterative solvers), or to keep data in smem/registers.\n");

  // What if the grid is too big? The runtime refuses instead of deadlocking.
  cudaError_t e = cudaLaunchCooperativeKernel((void*)normalize_coop, grid * 2, B, args, 0, 0);
  printf("\n  coop launch with 2x too many blocks -> %s\n", cudaGetErrorString(e));
  cudaGetLastError();

  CUDA_CHECK(cudaFree(dw)); CUDA_CHECK(cudaFree(dt)); CUDA_CHECK(cudaFree(db));
  CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dpart)); CUDA_CHECK(cudaFree(dtot));
  return 0;
}
