// common.cuh — small helpers shared by every lesson.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>

// Every CUDA runtime call returns a cudaError_t. ALWAYS check it.
// Kernel launches don't return anything: check cudaGetLastError() right after
// the launch (catches bad launch configs), and errors raised *while* the kernel
// runs show up at the next synchronizing call (cudaDeviceSynchronize, cudaMemcpy...).
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error '%s' at %s:%d\n  -> %s\n", #call, __FILE__,  \
              __LINE__, cudaGetErrorString(err_));                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// Integer ceil-divide: how many blocks of size b cover n elements.
inline __host__ __device__ size_t cdiv(size_t n, size_t b) { return (n + b - 1) / b; }

// GPU-side timing with CUDA events. Events are timestamps recorded *in a stream*,
// so they measure GPU execution time, not host launch overhead.
struct GpuTimer {
  cudaEvent_t start_, stop_;
  GpuTimer() { CUDA_CHECK(cudaEventCreate(&start_)); CUDA_CHECK(cudaEventCreate(&stop_)); }
  ~GpuTimer() { cudaEventDestroy(start_); cudaEventDestroy(stop_); }
  void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(start_, s)); }
  float stop(cudaStream_t s = 0) {  // returns milliseconds
    CUDA_CHECK(cudaEventRecord(stop_, s));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }
};

// Run f() a few times to warm up, then return the average ms over `iters` runs.
template <class F>
float time_ms(F f, int iters = 20, int warmup = 3) {
  for (int i = 0; i < warmup; ++i) f();
  CUDA_CHECK(cudaDeviceSynchronize());
  GpuTimer t;
  t.start();
  for (int i = 0; i < iters; ++i) f();
  return t.stop() / iters;
}

inline double gbps(double bytes, double ms) { return bytes / (ms * 1e-3) / 1e9; }
