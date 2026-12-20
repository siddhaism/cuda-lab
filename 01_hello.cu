// Lesson 01 — Your first kernel, the thread hierarchy, and what's inside an H100.
//
// Concepts
//   * __global__ functions ("kernels") run on the GPU, launched from the host with
//     kernel<<<numBlocks, threadsPerBlock>>>(args).
//   * Hierarchy: grid -> blocks -> warps (32 threads, execute in lockstep) -> threads.
//   * Built-ins: threadIdx, blockIdx, blockDim, gridDim, warpSize.
//   * Blocks are scheduled onto SMs (Streaming Multiprocessors) in any order.
//     You cannot rely on block execution order. Ever.
//
// Run:  ./bin/01_hello
#include "common.cuh"

__global__ void hello_kernel() {
  int global_id = blockIdx.x * blockDim.x + threadIdx.x;
  int warp_id = threadIdx.x / warpSize;
  int lane = threadIdx.x % warpSize;  // a thread's index *within* its warp
  // Only lane 0 of each warp prints, to keep output readable.
  if (lane == 0)
    printf("block %d  warp %d  -> threads %3d..%3d  (global ids %3d..%3d)\n", blockIdx.x,
           warp_id, threadIdx.x, threadIdx.x + 31, global_id, global_id + 31);
}

// Read the hardware SM id with inline PTX to see where each block landed.
__global__ void which_sm(int* sm_of_block) {
  if (threadIdx.x == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    sm_of_block[blockIdx.x] = smid;
  }
}

int main() {
  int dev = 0;
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  printf("=== Device %d: %s ===\n", dev, p.name);
  printf("compute capability        : %d.%d  (9.0 = Hopper)\n", p.major, p.minor);
  printf("SMs                       : %d\n", p.multiProcessorCount);
  printf("global memory             : %.1f GiB\n", p.totalGlobalMem / double(1 << 30));
  printf("memory bus width          : %d bits\n", p.memoryBusWidth);
  printf("L2 cache                  : %.1f MiB\n", p.l2CacheSize / double(1 << 20));
  printf("shared mem / block        : %zu KiB (opt-in max %zu KiB)\n", p.sharedMemPerBlock / 1024,
         p.sharedMemPerBlockOptin / 1024);
  printf("shared mem / SM           : %zu KiB\n", p.sharedMemPerMultiprocessor / 1024);
  printf("registers / SM            : %d\n", p.regsPerMultiprocessor);
  printf("max threads / block       : %d\n", p.maxThreadsPerBlock);
  printf("max threads / SM          : %d  (= %d warps)\n", p.maxThreadsPerMultiProcessor,
         p.maxThreadsPerMultiProcessor / p.warpSize);
  printf("max block dims            : %d x %d x %d\n", p.maxThreadsDim[0], p.maxThreadsDim[1],
         p.maxThreadsDim[2]);
  printf("max grid dims             : %d x %d x %d\n", p.maxGridSize[0], p.maxGridSize[1],
         p.maxGridSize[2]);
  printf("async copy engines        : %d\n", p.asyncEngineCount);
  printf("cooperative launch        : %s\n", p.cooperativeLaunch ? "yes" : "no");

  printf("\n=== hello_kernel<<<2, 64>>> : 2 blocks x 64 threads = 2 warps per block ===\n");
  hello_kernel<<<2, 64>>>();
  CUDA_CHECK_LAUNCH();
  CUDA_CHECK(cudaDeviceSynchronize());  // printf output is flushed at sync points
  printf("(run it again: the order of lines can change — blocks/warps are not ordered)\n");

  // Launch 2x as many blocks as SMs and see how they get distributed.
  int nblocks = 2 * p.multiProcessorCount;
  int* d_sm;
  CUDA_CHECK(cudaMalloc(&d_sm, nblocks * sizeof(int)));
  which_sm<<<nblocks, 128>>>(d_sm);
  CUDA_CHECK_LAUNCH();
  int* h_sm = (int*)malloc(nblocks * sizeof(int));
  CUDA_CHECK(cudaMemcpy(h_sm, d_sm, nblocks * sizeof(int), cudaMemcpyDeviceToHost));
  printf("\n=== %d blocks: SM id of the first 16 blocks ===\n", nblocks);
  for (int i = 0; i < 16; ++i) printf("%d ", h_sm[i]);
  int used[1024] = {0}, distinct = 0;
  for (int i = 0; i < nblocks; ++i)
    if (!used[h_sm[i]]++) distinct++;
  printf("\n%d distinct SMs used out of %d\n", distinct, p.multiProcessorCount);

  free(h_sm);
  CUDA_CHECK(cudaFree(d_sm));
  return 0;
}
