// Lesson 14 — A REAL multi-process AllReduce on one GPU, using CUDA IPC.
//
// Lesson 11's kernels took a list of "peer" pointers. Here the peers are genuinely separate
// OS processes (like torchrun workers), each owning its own buffers. To read another process's
// GPU memory you need CUDA IPC:
//
//   owner:  cudaIpcGetMemHandle(&h, ptr)         -> 64-byte handle, copy it to the peer by any
//                                                   means (here: shared memory created with mmap)
//   peer :  cudaIpcOpenMemHandle(&ptr, h, flags) -> a device pointer usable in the peer's kernels
//
//   Same for events:  cudaEventCreate(..., cudaEventInterprocess | cudaEventDisableTiming)
//                     cudaIpcGetEventHandle / cudaIpcOpenEventHandle
//   -> process B's stream can wait (on the GPU) for work recorded by process A.
//
// This is how vLLM's custom all-reduce and PyTorch's SymmetricMemory share buffers between
// tensor-parallel workers. On a multi-GPU node the handles refer to memory on *other* GPUs and
// loads go over NVLink — the code below is unchanged except each rank uses its own device.
//
// Algorithm: two-shot AllReduce (lesson 11)
//   shot 1: rank r sums chunk r from all ranks' inputs -> its output chunk r
//   [cross-process sync: IPC events + host barrier]
//   shot 2: rank r copies chunk k from rank k's output, for every k != r
//
// Usage: ./bin/14_ipc_allreduce [nranks=4] [floats=16M]
#include "common.cuh"
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <pthread.h>
#include <vector>
#include <chrono>

constexpr int MAX_RANKS = 16;

struct Shared {  // lives in memory shared by all processes
  pthread_barrier_t barrier;
  cudaIpcMemHandle_t in_h[MAX_RANKS], out_h[MAX_RANKS];
  cudaIpcEventHandle_t ev_h[MAX_RANKS];
};

struct Ptrs { const float4* p[MAX_RANKS]; };

__global__ void reduce_chunk(Ptrs in, int R, float4* out, size_t lo, size_t hi) {
  for (size_t i = lo + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < hi; i += (size_t)blockDim.x * gridDim.x) {
    float4 a = in.p[0][i];
    for (int k = 1; k < R; ++k) {
      float4 v = in.p[k][i];
      a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    out[i] = a;
  }
}

__global__ void gather_chunks(Ptrs outs, int R, int self, float4* out, size_t chunk4) {
  for (int k = 0; k < R; ++k) {
    if (k == self) continue;
    for (size_t i = k * chunk4 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (k + 1) * chunk4;
         i += (size_t)blockDim.x * gridDim.x)
      out[i] = outs.p[k][i];
  }
}

static int run_rank(int rank, int R, size_t n, Shared* sh) {
  auto barrier = [&] { pthread_barrier_wait(&sh->barrier); };
  CUDA_CHECK(cudaSetDevice(0));  // everyone on GPU 0. Multi-GPU: cudaSetDevice(rank)
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  float *in, *out;
  CUDA_CHECK(cudaMalloc(&in, n * 4));
  CUDA_CHECK(cudaMalloc(&out, n * 4));
  std::vector<float> h(n);
  for (size_t i = 0; i < n; ++i) h[i] = float((rank + 1) * (1 + i % 7));
  CUDA_CHECK(cudaMemcpy(in, h.data(), n * 4, cudaMemcpyHostToDevice));
  cudaEvent_t ev;
  CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventInterprocess | cudaEventDisableTiming));

  // 1) publish my handles
  CUDA_CHECK(cudaIpcGetMemHandle(&sh->in_h[rank], in));
  CUDA_CHECK(cudaIpcGetMemHandle(&sh->out_h[rank], out));
  CUDA_CHECK(cudaIpcGetEventHandle(&sh->ev_h[rank], ev));
  barrier();

  // 2) open everyone else's
  Ptrs pin, pout;
  std::vector<cudaEvent_t> peer_ev(R);
  for (int k = 0; k < R; ++k) {
    if (k == rank) { pin.p[k] = (float4*)in; pout.p[k] = (float4*)out; peer_ev[k] = ev; continue; }
    void *pi, *po;
    CUDA_CHECK(cudaIpcOpenMemHandle(&pi, sh->in_h[k], cudaIpcMemLazyEnablePeerAccess));
    CUDA_CHECK(cudaIpcOpenMemHandle(&po, sh->out_h[k], cudaIpcMemLazyEnablePeerAccess));
    CUDA_CHECK(cudaIpcOpenEventHandle(&peer_ev[k], sh->ev_h[k]));
    pin.p[k] = (const float4*)pi;
    pout.p[k] = (const float4*)po;
  }
  if (rank == 0) printf("[rank 0] opened %d peer buffers via CUDA IPC\n", 2 * (R - 1));

  size_t n4 = n / 4, chunk4 = n4 / R;
  // "my" event is recorded after my work; peers' streams wait on it ON THE GPU.
  // The host barrier only guarantees the record call was issued before the peers' wait calls.
  auto signal_and_wait_all = [&] {
    CUDA_CHECK(cudaEventRecord(ev, s));
    barrier();
    for (int k = 0; k < R; ++k)
      if (k != rank) CUDA_CHECK(cudaStreamWaitEvent(s, peer_ev[k], 0));
    barrier();  // nobody re-records its event before everyone has issued their waits
  };
  auto allreduce = [&] {
    reduce_chunk<<<264, 512, 0, s>>>(pin, R, (float4*)out, rank * chunk4, (rank + 1) * chunk4);
    signal_and_wait_all();  // all reduced chunks are ready
    gather_chunks<<<264, 512, 0, s>>>(pout, R, rank, (float4*)out, chunk4);
    signal_and_wait_all();  // nobody overwrites its output while others still read it
  };

  allreduce();
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaMemcpy(h.data(), out, n * 4, cudaMemcpyDeviceToHost));
  float tri = R * (R + 1) / 2.f;
  size_t bad = n;
  for (size_t i = 0; i < n && bad == n; ++i)
    if (h[i] != tri * (1 + i % 7)) bad = i;
  printf("[rank %d] pid %d  two-shot IPC AllReduce of %zu floats: %s\n", rank, getpid(), n,
         bad == n ? "OK" : "WRONG");

  const int iters = 20;
  barrier();
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) allreduce();
  CUDA_CHECK(cudaStreamSynchronize(s));
  barrier();
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
  if (rank == 0)
    printf("[rank 0] avg %.3f ms per AllReduce (%d processes time-sharing one GPU; host barriers "
           "included)\n", ms, R);

  for (int k = 0; k < R; ++k)
    if (k != rank) {
      CUDA_CHECK(cudaIpcCloseMemHandle((void*)pin.p[k]));
      CUDA_CHECK(cudaIpcCloseMemHandle((void*)pout.p[k]));
    }
  barrier();  // don't free my buffers until every peer has closed its mapping
  CUDA_CHECK(cudaFree(in));
  CUDA_CHECK(cudaFree(out));
  return bad == n ? 0 : 1;
}

int main(int argc, char** argv) {
  // Line-buffer stdout: otherwise buffered text is duplicated by fork() and lost on _exit().
  setvbuf(stdout, nullptr, _IOLBF, 0);
  int R = argc > 1 ? atoi(argv[1]) : 4;
  size_t n = argc > 2 ? atoll(argv[2]) : (16u << 20);
  if (R < 2 || R > MAX_RANKS) { printf("nranks must be 2..%d\n", MAX_RANKS); return 1; }
  n = n / (4 * R) * (4 * R);

  // Shared memory between the processes we are about to fork (no CUDA in the parent!)
  Shared* sh = (Shared*)mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  pthread_barrierattr_t attr;
  pthread_barrierattr_init(&attr);
  pthread_barrierattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
  pthread_barrier_init(&sh->barrier, &attr, R);

  printf("forking %d rank processes, %zu floats each\n", R, n);
  std::vector<pid_t> pids;
  for (int r = 0; r < R; ++r) {
    pid_t pid = fork();
    if (pid == 0) _exit(run_rank(r, R, n, sh));
    pids.push_back(pid);
  }
  int fails = 0;
  for (pid_t p : pids) {
    int st;
    waitpid(p, &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st)) fails++;
  }
  printf("%s\n", fails ? "SOME RANKS FAILED" : "all ranks OK");
  return fails ? 1 : 0;
}
