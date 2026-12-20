// Lesson 13 — NCCL the way PyTorch/torchrun uses it: ONE PROCESS PER GPU.
//
// Bootstrap sequence (same as torch.distributed.init_process_group):
//   1. rank 0 calls ncclGetUniqueId()  -> an opaque 128-byte blob (contains rank 0's address)
//   2. rank 0 shares it with everyone   (torchrun uses a TCP store; MPI uses MPI_Bcast;
//                                        here: fork() + pipes, so no extra dependencies)
//   3. every rank: cudaSetDevice(local_rank); ncclCommInitRank(&comm, nranks, id, rank)
//   4. collectives: each process calls the SAME sequence of collectives on its own stream
//
// IMPORTANT: don't touch CUDA in the parent before fork() — a CUDA context does not survive
// fork. The children do all the GPU work.
//
// Usage:  ./bin/13_nccl_multiprocess [nranks=#GPUs]
//   With 1 GPU, try nranks=2: NCCL refuses two ranks on one GPU by default. NCCL >= 2.30
//   lets you opt in, which is handy for learning on a single GPU:
//       NCCL_MULTI_RANK_GPU_ENABLE=1 ./bin/13_nccl_multiprocess 4
//   (Lesson 14 shows how processes share one GPU for collectives by hand, via CUDA IPC.)
#include "common.cuh"
#include <nccl.h>
#include <unistd.h>
#include <sys/wait.h>
#include <vector>

#define NCCL_CHECK(cmd)                                                                    \
  do {                                                                                     \
    ncclResult_t r_ = (cmd);                                                               \
    if (r_ != ncclSuccess) {                                                               \
      fprintf(stderr, "[rank %d] NCCL error %s:%d '%s'\n  %s\n", g_rank, __FILE__, __LINE__, \
              ncclGetErrorString(r_), ncclGetLastError(nullptr));                          \
      exit(2);                                                                             \
    }                                                                                      \
  } while (0)

static int g_rank = -1;

static int run_rank(int rank, int nranks, int id_pipe_read, const std::vector<int>& id_pipes_write) {
  g_rank = rank;
  ncclUniqueId id;
  if (rank == 0) {
    NCCL_CHECK(ncclGetUniqueId(&id));
    for (int w : id_pipes_write)
      if (write(w, &id, sizeof(id)) != sizeof(id)) { perror("write"); return 1; }
  } else {
    if (read(id_pipe_read, &id, sizeof(id)) != sizeof(id)) { perror("read"); return 1; }
  }

  int ngpu;
  CUDA_CHECK(cudaGetDeviceCount(&ngpu));
  int dev = rank % ngpu;  // "local rank" -> GPU
  CUDA_CHECK(cudaSetDevice(dev));
  printf("[rank %d] pid %d using GPU %d, initializing communicator...\n", rank, getpid(), dev);
  fflush(stdout);

  ncclComm_t comm;
  NCCL_CHECK(ncclCommInitRank(&comm, nranks, id, rank));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));

  const size_t n = 1 << 24;
  float *buf;
  CUDA_CHECK(cudaMalloc(&buf, n * sizeof(float)));
  std::vector<float> h(n, float(rank + 1));
  CUDA_CHECK(cudaMemcpy(buf, h.data(), n * 4, cudaMemcpyHostToDevice));

  // in-place AllReduce (sendbuf == recvbuf is allowed and common)
  GpuTimer t;
  t.start(s);
  NCCL_CHECK(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, comm, s));
  float ms = t.stop(s);
  CUDA_CHECK(cudaMemcpy(h.data(), buf, n * 4, cudaMemcpyDeviceToHost));
  float want = nranks * (nranks + 1) / 2.f;
  bool ok = true;
  for (size_t i = 0; i < n && ok; ++i) ok = h[i] == want;
  printf("[rank %d] AllReduce of %zu floats: %s (value %.0f, want %.0f) in %.3f ms"
         " (1st collective: includes NCCL's lazy connection setup)\n", rank, n,
         ok ? "OK" : "WRONG", h[0], want, ms);

  // ncclCommSplit: make sub-communicators, e.g. even and odd ranks (like TP/DP groups).
  ncclComm_t sub;
  NCCL_CHECK(ncclCommSplit(comm, /*color=*/rank % 2, /*key=*/rank, &sub, nullptr));
  int subrank, subsize;
  NCCL_CHECK(ncclCommUserRank(sub, &subrank));
  NCCL_CHECK(ncclCommCount(sub, &subsize));
  printf("[rank %d] split by parity -> sub-communicator rank %d of %d\n", rank, subrank, subsize);

  NCCL_CHECK(ncclCommDestroy(sub));
  NCCL_CHECK(ncclCommDestroy(comm));
  CUDA_CHECK(cudaFree(buf));
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  // Line-buffer stdout: otherwise buffered text is duplicated by fork() and lost on _exit().
  setvbuf(stdout, nullptr, _IOLBF, 0);
  int nranks = argc > 1 ? atoi(argv[1]) : -1;
  if (nranks < 0) {
    // Count GPUs without creating a CUDA context in the parent: ask a throwaway child.
    int p[2];
    if (pipe(p) != 0) { perror("pipe"); return 1; }
    if (fork() == 0) {
      int c = 0;
      cudaGetDeviceCount(&c);
      if (write(p[1], &c, sizeof c) != sizeof c) _exit(1);
      _exit(0);
    }
    if (read(p[0], &nranks, sizeof nranks) != sizeof nranks) nranks = 1;
    wait(nullptr);
  }
  printf("launching %d rank process(es)\n", nranks);

  std::vector<int> rd(nranks, -1), wr;
  for (int r = 1; r < nranks; ++r) {
    int p[2];
    if (pipe(p) != 0) { perror("pipe"); return 1; }
    rd[r] = p[0];
    wr.push_back(p[1]);
  }
  std::vector<pid_t> pids;
  for (int r = 0; r < nranks; ++r) {
    pid_t pid = fork();
    if (pid == 0) _exit(run_rank(r, nranks, rd[r], r == 0 ? wr : std::vector<int>{}));
    pids.push_back(pid);
  }
  int failures = 0;
  for (pid_t pid : pids) {
    int status;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) failures++;
  }
  printf("%d of %d ranks failed\n", failures, nranks);
  return failures ? 1 : 0;
}
