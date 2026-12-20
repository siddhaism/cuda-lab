// Lesson 09 — Streams & events: overlapping copies with compute, and cross-stream dependencies.
//
// Concepts
//   * A stream is an in-order queue of GPU work. Different streams may run concurrently.
//   * The GPU has separate copy engines (DMA) and compute (SMs), so H2D copy, kernel and
//     D2H copy can all run at the same time — if they are in different streams and the
//     host memory is PINNED (pageable memory forces synchronous staging).
//   * Events mark a point in a stream. cudaStreamWaitEvent(s2, ev) makes s2 wait until
//     the work before ev in s1 is done — a *GPU-side* dependency, the host doesn't block.
//     This is how NCCL and frameworks order communication streams vs compute streams.
//
// See it:  nsys profile -o streams ./bin/09_streams   then open streams.nsys-rep in Nsight Systems.
#include "common.cuh"
#include <vector>
#include <chrono>

__global__ void work(float* x, size_t n, int iters) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {
    float v = x[i];
    for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f * sqrtf(fabsf(v) + 1.f);
    x[i] = v;
  }
}

int main() {
  const size_t n = 1ull << 27;  // 128M floats = 512 MiB
  const size_t bytes = n * sizeof(float);
  const int ITERS = 60;  // tune so kernel time ~ copy time for the best overlap
  float *h, *d;
  CUDA_CHECK(cudaMallocHost(&h, bytes));  // pinned!
  CUDA_CHECK(cudaMalloc(&d, bytes));
  for (size_t i = 0; i < n; ++i) h[i] = (float)(i % 1000);

  GpuTimer t;
  // ---- serial: copy everything in, compute, copy everything out
  t.start();
  CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice));
  work<<<1024, 256>>>(d, n, ITERS);
  CUDA_CHECK(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost));
  float serial = t.stop();
  printf("serial (1 stream)             : %7.2f ms\n", serial);

  // ---- pipelined: split into chunks, each chunk's H2D -> kernel -> D2H goes in its own stream
  for (int nstreams : {2, 4, 8, 16}) {
    std::vector<cudaStream_t> s(nstreams);
    for (auto& st : s) CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    size_t chunk = n / nstreams;
    // reset data so each run does identical work
    for (size_t i = 0; i < n; ++i) h[i] = (float)(i % 1000);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < nstreams; ++k) {
      size_t off = k * chunk;
      CUDA_CHECK(cudaMemcpyAsync(d + off, h + off, chunk * 4, cudaMemcpyHostToDevice, s[k]));
      work<<<1024 / nstreams + 1, 256, 0, s[k]>>>(d + off, chunk, ITERS);
      CUDA_CHECK(cudaMemcpyAsync(h + off, d + off, chunk * 4, cudaMemcpyDeviceToHost, s[k]));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("pipelined (%2d streams/chunks) : %7.2f ms  (%.2fx)\n", nstreams, ms, serial / ms);
    for (auto& st : s) CUDA_CHECK(cudaStreamDestroy(st));
  }

  // ---- events as cross-stream dependencies: "comm" stream waits for "compute" stream
  printf("\ncross-stream dependency with events:\n");
  cudaStream_t compute, comm;
  cudaEvent_t produced;
  CUDA_CHECK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&comm, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&produced, cudaEventDisableTiming));
  float *d2;
  CUDA_CHECK(cudaMalloc(&d2, bytes));
  CUDA_CHECK(cudaMemset(d, 0, bytes));
  work<<<1024, 256, 0, compute>>>(d, n, ITERS);              // "compute the gradients"
  CUDA_CHECK(cudaEventRecord(produced, compute));              // mark "gradients ready"
  CUDA_CHECK(cudaStreamWaitEvent(comm, produced, 0));          // comm waits ON THE GPU
  CUDA_CHECK(cudaMemcpyAsync(d2, d, bytes, cudaMemcpyDeviceToDevice, comm));  // "send them"
  printf("  host returned immediately; GPU will run copy only after kernel finishes\n");
  printf("  cudaStreamQuery(comm) right after enqueue: %s\n",
         cudaStreamQuery(comm) == cudaErrorNotReady ? "still running (as expected)" : "done");
  CUDA_CHECK(cudaStreamSynchronize(comm));
  float probe_a, probe_b;
  CUDA_CHECK(cudaMemcpy(&probe_a, d + 12345, 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&probe_b, d2 + 12345, 4, cudaMemcpyDeviceToHost));
  printf("  copied value matches computed value: %s (%f)\n", probe_a == probe_b ? "yes" : "NO", probe_b);

  CUDA_CHECK(cudaFreeHost(h)); CUDA_CHECK(cudaFree(d)); CUDA_CHECK(cudaFree(d2));
  return 0;
}
