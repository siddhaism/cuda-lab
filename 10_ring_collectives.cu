// Lesson 10 — Collective algorithms from scratch: naive vs RING AllReduce.
//
// We simulate R "ranks" (GPUs) on a single GPU. Each rank has:
//   * its own data buffer  (in a real system: memory on its own GPU)
//   * its own stream        (in a real system: a stream on its own GPU)
//   * an event              (signals "I finished step s" to its neighbour)
// Communication = cudaMemcpyAsync between rank buffers (on real HW: over NVLink/PCIe/IB).
// The code is structured exactly like a real implementation, only the wires are fake.
//
// Collectives implemented (all in-place on each rank's buffer of N floats):
//   ReduceScatter : rank r ends with the fully-reduced chunk  (r+1) % R   (N/R elements)
//   AllGather     : every rank ends with every rank's chunk
//   AllReduce     = ReduceScatter + AllGather     (ring)
//   AllReduce naive = Reduce to rank 0, then Broadcast from rank 0
//
// THE KEY IDEA — bytes each rank must send/receive for an AllReduce of N bytes:
//   naive (via root)  : root receives (R-1)*N and sends (R-1)*N  -> root's link is the bottleneck
//   ring              : every rank sends/receives 2*(R-1)/R * N  -> ~2N regardless of R!
// That 2(R-1)/R factor is why nccl-tests reports "busbw" = algbw * 2(R-1)/R for AllReduce.
//
// On ONE GPU every "link" is the same HBM, so wall-clock time won't show the ring's advantage
// (it may even be slower: 2(R-1) dependent steps of small copies). The traffic table shows
// what would happen on real links. Lesson 11 & 14 show latency-optimised alternatives.
//
// Usage: ./bin/10_ring_collectives [ranks=8] [floats_per_rank=16M]
#include "common.cuh"
#include <vector>
#include <algorithm>

__global__ void add_inplace(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x)
    dst[i] += src[i];
}

struct Rank {
  float* data;     // the user's buffer (in-place collective)
  float* recv;     // scratch buffer for incoming chunks (a real impl. uses a FIFO of slots)
  cudaStream_t stream;
  cudaEvent_t done;  // recorded after each step
  size_t bytes_recv = 0;
  size_t bytes_sent = 0;
};

static inline int mod(int a, int R) { return ((a % R) + R) % R; }

// Copy `count` floats from rank `src` to rank `dst`, enqueued on dst's stream (pull model).
static void transfer(std::vector<Rank>& rk, int src, int dst, float* to, const float* from, size_t count) {
  CUDA_CHECK(cudaMemcpyAsync(to, from, count * sizeof(float), cudaMemcpyDeviceToDevice, rk[dst].stream));
  rk[dst].bytes_recv += count * sizeof(float);
  rk[src].bytes_sent += count * sizeof(float);
}

static void reduce_kernel(Rank& r, float* dst, const float* src, size_t count) {
  add_inplace<<<264, 512, 0, r.stream>>>(dst, src, count);
  CUDA_CHECK_LAUNCH();
}

// Make every rank's stream wait for every other rank's last step (a GPU-side barrier).
static void barrier(std::vector<Rank>& rk) {
  for (auto& r : rk) CUDA_CHECK(cudaEventRecord(r.done, r.stream));
  for (auto& a : rk)
    for (auto& b : rk)
      if (&a != &b) CUDA_CHECK(cudaStreamWaitEvent(a.stream, b.done, 0));
}

// ---------------------------------------------------------------- ring ReduceScatter
// Step s (0..R-2): rank r receives chunk c = (r-s-1) mod R from its LEFT neighbour (r-1)
// and adds it into its own copy of chunk c.  After R-1 steps chunk (r+1) mod R on rank r
// holds contributions from all R ranks.
//
// Rank r at step s needs rank r-1 to have finished step s-1 (that's where chunk c was last
// updated) -> stream r waits on event (r-1). Two phases per step so every wait sees the
// event recorded in the *previous* step, not one already re-recorded in this step.
static void ring_reduce_scatter(std::vector<Rank>& rk, size_t N) {
  int R = rk.size();
  size_t C = N / R;
  for (int s = 0; s < R - 1; ++s) {
    for (int r = 0; r < R; ++r) {  // phase 1: everyone pulls from the left
      int left = mod(r - 1, R), c = mod(r - s - 1, R);
      if (s > 0) CUDA_CHECK(cudaStreamWaitEvent(rk[r].stream, rk[left].done, 0));
      transfer(rk, left, r, rk[r].recv, rk[left].data + c * C, C);
    }
    for (int r = 0; r < R; ++r) {  // phase 2: everyone reduces and signals
      int c = mod(r - s - 1, R);
      reduce_kernel(rk[r], rk[r].data + c * C, rk[r].recv, C);
      CUDA_CHECK(cudaEventRecord(rk[r].done, rk[r].stream));
    }
  }
}

// ---------------------------------------------------------------- ring AllGather
// Precondition (output of ReduceScatter): rank r owns final chunk (r+1) mod R.
// Step s: rank r receives chunk (r - s) mod R from its left neighbour — the chunk the
// left neighbour owned (s=0) or received in step s-1 — and stores it directly (no reduce).
static void ring_allgather(std::vector<Rank>& rk, size_t N) {
  int R = rk.size();
  size_t C = N / R;
  for (int s = 0; s < R - 1; ++s) {
    for (int r = 0; r < R; ++r) {
      int left = mod(r - 1, R), c = mod(r - s, R);
      CUDA_CHECK(cudaStreamWaitEvent(rk[r].stream, rk[left].done, 0));
      transfer(rk, left, r, rk[r].data + c * C, rk[left].data + c * C, C);
    }
    for (int r = 0; r < R; ++r) CUDA_CHECK(cudaEventRecord(rk[r].done, rk[r].stream));
  }
}

static void ring_allreduce(std::vector<Rank>& rk, size_t N) {
  ring_reduce_scatter(rk, N);
  // A real implementation uses flow-control flags instead of a barrier.
  // Exercise: convince yourself the barrier is actually unnecessary here
  // (hint: follow the chain of event waits all the way around the ring).
  barrier(rk);
  ring_allgather(rk, N);
}

// ---------------------------------------------------------------- naive: reduce to root + broadcast
static void naive_allreduce(std::vector<Rank>& rk, size_t N) {
  int R = rk.size();
  // Reduce: root (rank 0) pulls each rank's FULL buffer and adds it.  (recv must hold N floats)
  for (int r = 1; r < R; ++r) {
    transfer(rk, r, 0, rk[0].recv, rk[r].data, N);
    reduce_kernel(rk[0], rk[0].data, rk[0].recv, N);
  }
  CUDA_CHECK(cudaEventRecord(rk[0].done, rk[0].stream));
  // Broadcast: everyone pulls the full result from root.
  for (int r = 1; r < R; ++r) {
    CUDA_CHECK(cudaStreamWaitEvent(rk[r].stream, rk[0].done, 0));
    transfer(rk, 0, r, rk[r].data, rk[0].data, N);
  }
}

// ---------------------------------------------------------------- harness
static float init_value(int r, size_t i) { return float((r + 1) * ((i % 5) + 1)); }

static void init(std::vector<Rank>& rk, size_t N) {
  std::vector<float> h(N);
  for (int r = 0; r < (int)rk.size(); ++r) {
    for (size_t i = 0; i < N; ++i) h[i] = init_value(r, i);
    CUDA_CHECK(cudaMemcpy(rk[r].data, h.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    rk[r].bytes_recv = rk[r].bytes_sent = 0;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

// mode 0: full allreduce result on every rank. mode 1: reduce-scatter (only owned chunk).
static bool verify(std::vector<Rank>& rk, size_t N, int mode) {
  int R = rk.size();
  size_t C = N / R;
  std::vector<float> h(N);
  float rank_sum = R * (R + 1) / 2.0f;
  for (int r = 0; r < R; ++r) {
    CUDA_CHECK(cudaMemcpy(h.data(), rk[r].data, N * sizeof(float), cudaMemcpyDeviceToHost));
    size_t lo = 0, hi = N;
    if (mode == 1) { lo = mod(r + 1, R) * C; hi = lo + C; }
    for (size_t i = lo; i < hi; ++i) {
      float want = rank_sum * ((i % 5) + 1);
      if (h[i] != want) {
        printf("    rank %d element %zu: got %f want %f\n", r, i, h[i], want);
        return false;
      }
    }
  }
  return true;
}

template <class F>
static void run(const char* name, std::vector<Rank>& rk, size_t N, int mode, F algo) {
  init(rk, N);
  // Rank streams are non-blocking, so they don't order themselves after the timer's events on
  // stream 0. Fan out from stream 0 with an event ("go"), then fan back in before stopping.
  cudaEvent_t go;
  CUDA_CHECK(cudaEventCreateWithFlags(&go, cudaEventDisableTiming));
  GpuTimer t;
  t.start();
  CUDA_CHECK(cudaEventRecord(go, 0));
  for (auto& r : rk) CUDA_CHECK(cudaStreamWaitEvent(r.stream, go, 0));
  algo(rk, N);
  for (auto& r : rk) {
    CUDA_CHECK(cudaEventRecord(r.done, r.stream));
    CUDA_CHECK(cudaStreamWaitEvent(0, r.done, 0));
  }
  float ms = t.stop();
  CUDA_CHECK(cudaEventDestroy(go));

  size_t max_recv = 0, max_sent = 0, total = 0;
  for (auto& r : rk) {
    max_recv = std::max(max_recv, r.bytes_recv);
    max_sent = std::max(max_sent, r.bytes_sent);
    total += r.bytes_recv;
  }
  double Nb = N * sizeof(float);
  printf("%-26s %s %8.2f ms   max sent/rank %5.2f N   max recv/rank %5.2f N   total %6.2f N\n", name,
         verify(rk, N, mode) ? "OK   " : "WRONG", ms, max_sent / Nb, max_recv / Nb, total / Nb);
}

int main(int argc, char** argv) {
  int R = argc > 1 ? atoi(argv[1]) : 8;
  size_t N = argc > 2 ? atoll(argv[2]) : (16u << 20);
  N = (N / R) * R;  // keep chunks equal
  printf("Simulating %d ranks, %zu floats (%.0f MiB) per rank on one GPU\n", R, N, N * 4.0 / (1 << 20));
  printf("Traffic in units of N = one full buffer. Ring theory: 2(R-1)/R = %.2f N per rank.\n\n",
         2.0 * (R - 1) / R);

  std::vector<Rank> rk(R);
  for (auto& r : rk) {
    CUDA_CHECK(cudaMalloc(&r.data, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&r.recv, N * sizeof(float)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&r.stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&r.done, cudaEventDisableTiming));
  }
  run("ring ReduceScatter", rk, N, 1, ring_reduce_scatter);
  run("ring AllReduce (RS + AG)", rk, N, 0, ring_allreduce);
  run("naive AllReduce (root)", rk, N, 0, naive_allreduce);

  printf("\nRead the 'max sent/recv per rank' columns: with real links of bandwidth B, the\n"
         "collective takes at least (max bytes per rank) / B. Ring stays ~2N as R grows;\n"
         "naive grows as (R-1)N at the root. Try:  ./bin/10_ring_collectives 32\n");

  for (auto& r : rk) {
    CUDA_CHECK(cudaFree(r.data)); CUDA_CHECK(cudaFree(r.recv));
    CUDA_CHECK(cudaStreamDestroy(r.stream)); CUDA_CHECK(cudaEventDestroy(r.done));
  }
  return 0;
}
