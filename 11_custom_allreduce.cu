// Lesson 11 — "Custom AllReduce" kernels: one-shot and two-shot (how vLLM / TensorRT-LLM do it).
//
// Lesson 10 moved data with copies and reduced with separate kernels, in 2(R-1) dependent
// steps. For SMALL messages (e.g. tensor-parallel activations during LLM decode) those
// steps' latency dominates. When GPUs can directly load/store each other's memory
// (NVLink P2P, or CUDA IPC handles), a single kernel can do the whole collective:
//
//   ONE-SHOT:  each rank's kernel reads ALL R input buffers, sums, writes its own output.
//              1 step. Each rank reads (R-1)*N remote bytes.     -> best for small N
//   TWO-SHOT:  shot 1 (reduce-scatter): rank r sums only chunk r from all R inputs.
//              barrier
//              shot 2 (all-gather): rank r reads chunk k from rank k's output, for all k.
//              2 steps. Each rank reads 2(R-1)/R * N remote.     -> better for large N
//
// Here, "remote" pointers are just other buffers on the same GPU. On a real system you get
// them from cudaDeviceEnablePeerAccess (one process, many GPUs) or cudaIpcOpenMemHandle
// (one process per GPU — see lesson 14). The kernel code does not change at all.
//
// Even on one GPU the trade-off is real: one-shot does R*R*N total reads, two-shot ~3*R*N,
// so as N grows two-shot wins on HBM traffic, while at small N one-shot wins on latency.
//
// Usage: ./bin/11_custom_allreduce [ranks=8]
#include "common.cuh"
#include <vector>
#include <algorithm>

constexpr int MAX_RANKS = 16;
struct Ptrs { const float4* p[MAX_RANKS]; };  // passed by value as a kernel argument

// out[i] = sum_k in_k[i] over the float4 range [lo, hi)
__global__ void reduce_from_all(Ptrs in, int R, float4* out, size_t lo, size_t hi) {
  for (size_t i = lo + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < hi; i += (size_t)blockDim.x * gridDim.x) {
    float4 acc = in.p[0][i];
    for (int k = 1; k < R; ++k) {
      float4 v = in.p[k][i];
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    out[i] = acc;
  }
}

// shot 2: out_self[chunk k] = out_k[chunk k] for every k != self
__global__ void gather_chunks(Ptrs outs, int R, int self, float4* out_self, size_t chunk4) {
  for (int k = 0; k < R; ++k) {
    if (k == self) continue;
    const float4* src = outs.p[k];
    for (size_t i = k * chunk4 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (k + 1) * chunk4;
         i += (size_t)blockDim.x * gridDim.x)
      out_self[i] = src[i];
  }
}

struct Ctx {
  int R;
  std::vector<float*> in, out;
  std::vector<cudaStream_t> s;
  std::vector<cudaEvent_t> ev;
  Ptrs pin, pout;
  int blocks;
};

static void one_shot(Ctx& c, size_t n4) {
  for (int r = 0; r < c.R; ++r)
    reduce_from_all<<<c.blocks, 512, 0, c.s[r]>>>(c.pin, c.R, (float4*)c.out[r], 0, n4);
}

static void two_shot(Ctx& c, size_t n4) {
  size_t chunk4 = n4 / c.R;
  for (int r = 0; r < c.R; ++r) {
    reduce_from_all<<<c.blocks, 512, 0, c.s[r]>>>(c.pin, c.R, (float4*)c.out[r], r * chunk4, (r + 1) * chunk4);
    CUDA_CHECK(cudaEventRecord(c.ev[r], c.s[r]));
  }
  // barrier: rank r may only read rank k's reduced chunk after rank k produced it.
  // (Real implementations do this inside the kernel with flags in peer memory.)
  for (int r = 0; r < c.R; ++r)
    for (int k = 0; k < c.R; ++k)
      if (k != r) CUDA_CHECK(cudaStreamWaitEvent(c.s[r], c.ev[k], 0));
  for (int r = 0; r < c.R; ++r)
    gather_chunks<<<c.blocks, 512, 0, c.s[r]>>>(c.pout, c.R, r, (float4*)c.out[r], chunk4);
}

template <class F>
static float time_collective(Ctx& c, F f, size_t n4, int iters) {
  cudaEvent_t go;
  CUDA_CHECK(cudaEventCreateWithFlags(&go, cudaEventDisableTiming));
  auto once = [&] {
    CUDA_CHECK(cudaEventRecord(go, 0));
    for (int r = 0; r < c.R; ++r) CUDA_CHECK(cudaStreamWaitEvent(c.s[r], go, 0));
    f(c, n4);
    for (int r = 0; r < c.R; ++r) {
      CUDA_CHECK(cudaEventRecord(c.ev[r], c.s[r]));
      CUDA_CHECK(cudaStreamWaitEvent(0, c.ev[r], 0));
    }
  };
  float ms = time_ms(once, iters, 3);
  CUDA_CHECK(cudaEventDestroy(go));
  return ms;
}

static bool verify(Ctx& c, size_t n) {
  std::vector<float> h(n);
  float want = c.R * (c.R + 1) / 2.f;
  for (int r = 0; r < c.R; ++r) {
    CUDA_CHECK(cudaMemcpy(h.data(), c.out[r], n * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i)
      if (h[i] != want * (1 + i % 3)) return false;
  }
  return true;
}

int main(int argc, char** argv) {
  Ctx c;
  c.R = argc > 1 ? atoi(argv[1]) : 8;
  if (c.R < 2 || c.R > MAX_RANKS) { printf("ranks must be 2..%d\n", MAX_RANKS); return 1; }
  int sms;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  c.blocks = std::max(1, 2 * sms / c.R);  // pretend each rank has its share of the SMs

  const size_t maxN = 64ull << 20;  // 64M floats = 256 MiB per rank
  c.in.resize(c.R); c.out.resize(c.R); c.s.resize(c.R); c.ev.resize(c.R);
  std::vector<float> h(maxN);
  for (int r = 0; r < c.R; ++r) {
    CUDA_CHECK(cudaMalloc(&c.in[r], maxN * 4));
    CUDA_CHECK(cudaMalloc(&c.out[r], maxN * 4));
    for (size_t i = 0; i < maxN; ++i) h[i] = float((r + 1) * (1 + i % 3));
    CUDA_CHECK(cudaMemcpy(c.in[r], h.data(), maxN * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamCreateWithFlags(&c.s[r], cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&c.ev[r], cudaEventDisableTiming));
    c.pin.p[r] = (const float4*)c.in[r];
    c.pout.p[r] = (const float4*)c.out[r];
  }

  printf("%d simulated ranks, AllReduce (sum), out-of-place\n\n", c.R);
  printf("%12s  %12s %12s   %s\n", "bytes/rank", "one-shot us", "two-shot us", "winner");
  for (size_t bytes = 4096; bytes <= maxN * 4; bytes *= 4) {
    size_t n = bytes / 4;
    size_t n4 = n / 4;
    n4 = (n4 / c.R) * c.R;  // two-shot needs equal chunks
    n = n4 * 4;
    int iters = bytes < (1 << 20) ? 200 : 20;
    for (int r = 0; r < c.R; ++r) CUDA_CHECK(cudaMemset(c.out[r], 0, n * 4));
    float t1 = time_collective(c, one_shot, n4, iters);
    bool ok1 = verify(c, n);
    for (int r = 0; r < c.R; ++r) CUDA_CHECK(cudaMemset(c.out[r], 0, n * 4));
    float t2 = time_collective(c, two_shot, n4, iters);
    bool ok2 = verify(c, n);
    printf("%12zu  %12.1f %12.1f   %s%s\n", n * 4, t1 * 1e3, t2 * 1e3, t1 < t2 ? "one-shot" : "two-shot",
           ok1 && ok2 ? "" : "   (VERIFY FAILED)");
  }
  printf("\nNCCL picks between algorithms (Ring, Tree, NVLS, ...) the same way: by message size.\n");

  for (int r = 0; r < c.R; ++r) {
    CUDA_CHECK(cudaFree(c.in[r])); CUDA_CHECK(cudaFree(c.out[r]));
    CUDA_CHECK(cudaStreamDestroy(c.s[r])); CUDA_CHECK(cudaEventDestroy(c.ev[r]));
  }
  return 0;
}
