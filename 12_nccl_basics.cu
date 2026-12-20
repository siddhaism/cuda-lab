// Lesson 12 — NCCL from C++: single process driving all local GPUs.
//
// NCCL (NVIDIA Collective Communications Library) is what PyTorch's
// torch.distributed (backend="nccl") calls under the hood. Core API:
//   ncclCommInitAll(comms, ndev, devlist)      one process, many GPUs (this lesson)
//   ncclGetUniqueId + ncclCommInitRank         one process per GPU   (lesson 13)
//   ncclAllReduce / ncclBroadcast / ncclReduce / ncclAllGather / ncclReduceScatter
//   ncclSend / ncclRecv                         point-to-point (build your own collectives)
//   ncclGroupStart / ncclGroupEnd               batch calls — REQUIRED when one thread issues
//                                               calls for several GPUs, or else it deadlocks
// All collectives are asynchronous: they are enqueued on a CUDA stream, like kernels.
//
// With one GPU, NCCL runs every collective as a 1-rank communicator (essentially a local
// copy), so the numbers below measure NCCL's launch overhead + HBM copy, not a network.
// The code is written for any number of GPUs — run it on an 8-GPU box unchanged.
//
// Bandwidth, as reported by nccl-tests:
//   algbw = bytes / time
//   busbw = algbw * factor, factor = 2(n-1)/n for AllReduce, (n-1)/n for AllGather /
//           ReduceScatter, 1 for Broadcast/Reduce. busbw is comparable to link speed.
#include "common.cuh"
#include <nccl.h>
#include <vector>
#include <string>

#define NCCL_CHECK(cmd)                                                                    \
  do {                                                                                     \
    ncclResult_t r_ = (cmd);                                                               \
    if (r_ != ncclSuccess) {                                                               \
      fprintf(stderr, "NCCL error %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(r_)); \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)

struct Dev {
  int id;
  ncclComm_t comm;
  cudaStream_t stream;
  float *send, *recv;
};

// Ring AllReduce built only from ncclSend/ncclRecv (compare with lesson 10!).
// Each rank sends to (r+1) and receives from (r-1), 2(n-1) steps.
static void p2p_ring_allreduce(std::vector<Dev>& d, size_t count, float* scratch[]);

int main(int argc, char** argv) {
  int ndev = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  int ver;
  NCCL_CHECK(ncclGetVersion(&ver));
  printf("NCCL version %d.%d.%d, %d GPU(s) visible\n\n", ver / 10000, (ver / 100) % 100, ver % 100, ndev);

  const size_t maxCount = 64ull << 20;  // floats -> 256 MiB
  std::vector<Dev> d(ndev);
  std::vector<int> ids(ndev);
  std::vector<ncclComm_t> comms(ndev);
  for (int i = 0; i < ndev; ++i) ids[i] = i;
  NCCL_CHECK(ncclCommInitAll(comms.data(), ndev, ids.data()));
  for (int i = 0; i < ndev; ++i) {
    d[i].id = i;
    d[i].comm = comms[i];
    CUDA_CHECK(cudaSetDevice(i));
    CUDA_CHECK(cudaStreamCreate(&d[i].stream));
    // recv must hold ndev*count for AllGather
    CUDA_CHECK(cudaMalloc(&d[i].send, maxCount * sizeof(float) * ndev));
    CUDA_CHECK(cudaMalloc(&d[i].recv, maxCount * sizeof(float) * ndev));
  }

  // ---------- correctness: AllReduce, AllGather, ReduceScatter, Broadcast ----------
  const size_t cnt = 1 << 20;
  auto fill = [&](size_t n) {
    std::vector<float> h(n);
    for (int i = 0; i < ndev; ++i) {
      for (size_t k = 0; k < n; ++k) h[k] = float(i + 1);  // rank i contributes (i+1)
      CUDA_CHECK(cudaSetDevice(i));
      CUDA_CHECK(cudaMemcpy(d[i].send, h.data(), n * 4, cudaMemcpyHostToDevice));
    }
  };
  auto sync_all = [&] {
    for (auto& x : d) { CUDA_CHECK(cudaSetDevice(x.id)); CUDA_CHECK(cudaStreamSynchronize(x.stream)); }
  };
  auto check = [&](const char* name, size_t n, auto expected) {
    std::vector<float> h(n);
    bool ok = true;
    for (auto& x : d) {
      CUDA_CHECK(cudaSetDevice(x.id));
      CUDA_CHECK(cudaMemcpy(h.data(), x.recv, n * 4, cudaMemcpyDeviceToHost));
      for (size_t k = 0; k < n && ok; ++k) ok = (h[k] == expected(x.id, k));
    }
    printf("  %-14s %s\n", name, ok ? "OK" : "WRONG");
  };
  float tri = ndev * (ndev + 1) / 2.f;

  printf("correctness (%zu floats):\n", cnt);
  fill(cnt);
  NCCL_CHECK(ncclGroupStart());
  for (auto& x : d) NCCL_CHECK(ncclAllReduce(x.send, x.recv, cnt, ncclFloat, ncclSum, x.comm, x.stream));
  NCCL_CHECK(ncclGroupEnd());
  sync_all();
  check("AllReduce", cnt, [&](int, size_t) { return tri; });

  NCCL_CHECK(ncclGroupStart());
  for (auto& x : d) NCCL_CHECK(ncclAllGather(x.send, x.recv, cnt, ncclFloat, x.comm, x.stream));
  NCCL_CHECK(ncclGroupEnd());
  sync_all();
  check("AllGather", cnt * ndev, [&](int, size_t k) { return float(k / cnt + 1); });

  fill(cnt * ndev);
  NCCL_CHECK(ncclGroupStart());
  for (auto& x : d) NCCL_CHECK(ncclReduceScatter(x.send, x.recv, cnt, ncclFloat, ncclSum, x.comm, x.stream));
  NCCL_CHECK(ncclGroupEnd());
  sync_all();
  check("ReduceScatter", cnt, [&](int, size_t) { return tri; });

  NCCL_CHECK(ncclGroupStart());
  for (auto& x : d) NCCL_CHECK(ncclBroadcast(x.send, x.recv, cnt, ncclFloat, /*root=*/0, x.comm, x.stream));
  NCCL_CHECK(ncclGroupEnd());
  sync_all();
  check("Broadcast", cnt, [&](int, size_t) { return 1.f; });

  std::vector<float*> scratch(ndev);
  for (int i = 0; i < ndev; ++i) { CUDA_CHECK(cudaSetDevice(i)); CUDA_CHECK(cudaMalloc(&scratch[i], cnt * 4)); }
  fill(cnt);
  p2p_ring_allreduce(d, cnt, scratch.data());
  sync_all();
  check("P2P ring AR", cnt, [&](int, size_t) { return tri; });

  // ---------- bandwidth sweep, nccl-tests style ----------
  printf("\nAllReduce sweep (%d rank%s)\n", ndev, ndev > 1 ? "s" : "");
  printf("%12s %10s %10s %10s\n", "bytes", "time(us)", "algbw", "busbw");
  for (size_t bytes = 8; bytes <= maxCount * 4; bytes *= 4) {
    size_t n = bytes / 4;
    auto once = [&] {
      NCCL_CHECK(ncclGroupStart());
      for (auto& x : d) NCCL_CHECK(ncclAllReduce(x.send, x.recv, n, ncclFloat, ncclSum, x.comm, x.stream));
      NCCL_CHECK(ncclGroupEnd());
    };
    int iters = bytes < (1 << 20) ? 200 : 20;
    for (int i = 0; i < 5; ++i) once();
    sync_all();
    // time on device 0's stream (all ranks finish together for a collective)
    CUDA_CHECK(cudaSetDevice(0));
    GpuTimer t;
    t.start(d[0].stream);
    for (int i = 0; i < iters; ++i) once();
    CUDA_CHECK(cudaSetDevice(0));
    float ms = t.stop(d[0].stream) / iters;
    sync_all();
    double alg = gbps(bytes, ms);
    printf("%12zu %10.2f %10.2f %10.2f\n", bytes, ms * 1e3, alg, alg * 2.0 * (ndev - 1) / ndev);
  }
  printf("(busbw = 0 with 1 rank: nothing crosses a link. Small sizes show pure latency ~ a few us.\n"
         " Sizes that fit in the 50 MiB L2 cache look faster than HBM — a classic benchmarking trap.)\n");

  for (int i = 0; i < ndev; ++i) {
    CUDA_CHECK(cudaSetDevice(i));
    CUDA_CHECK(cudaFree(d[i].send)); CUDA_CHECK(cudaFree(d[i].recv)); CUDA_CHECK(cudaFree(scratch[i]));
    NCCL_CHECK(ncclCommDestroy(d[i].comm));
  }
  return 0;
}

__global__ void add_inplace(float* dst, const float* src, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x)
    dst[i] += src[i];
}

static void p2p_ring_allreduce(std::vector<Dev>& d, size_t count, float* scratch[]) {
  int n = d.size();
  for (auto& x : d) {  // work in recv (in-place result), keep send untouched
    CUDA_CHECK(cudaSetDevice(x.id));
    CUDA_CHECK(cudaMemcpyAsync(x.recv, x.send, count * 4, cudaMemcpyDeviceToDevice, x.stream));
  }
  if (n == 1) return;
  size_t C = count / n;  // assume divisible, for clarity
  auto chunk = [&](float* p, int c) { return p + (size_t)((c % n + n) % n) * C; };
  // reduce-scatter phase: n-1 steps
  for (int s = 0; s < n - 1; ++s) {
    NCCL_CHECK(ncclGroupStart());  // a send and its matching recv must be in flight together
    for (int r = 0; r < n; ++r) {
      NCCL_CHECK(ncclSend(chunk(d[r].recv, r - s), C, ncclFloat, (r + 1) % n, d[r].comm, d[r].stream));
      NCCL_CHECK(ncclRecv(scratch[r], C, ncclFloat, (r - 1 + n) % n, d[r].comm, d[r].stream));
    }
    NCCL_CHECK(ncclGroupEnd());
    for (int r = 0; r < n; ++r) {
      CUDA_CHECK(cudaSetDevice(r));
      add_inplace<<<128, 512, 0, d[r].stream>>>(chunk(d[r].recv, r - s - 1), scratch[r], C);
    }
  }
  // all-gather phase: n-1 steps (receive straight into place)
  for (int s = 0; s < n - 1; ++s) {
    NCCL_CHECK(ncclGroupStart());
    for (int r = 0; r < n; ++r) {
      NCCL_CHECK(ncclSend(chunk(d[r].recv, r + 1 - s), C, ncclFloat, (r + 1) % n, d[r].comm, d[r].stream));
      NCCL_CHECK(ncclRecv(chunk(d[r].recv, r - s), C, ncclFloat, (r - 1 + n) % n, d[r].comm, d[r].stream));
    }
    NCCL_CHECK(ncclGroupEnd());
  }
}
