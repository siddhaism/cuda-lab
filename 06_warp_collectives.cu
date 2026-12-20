// Lesson 06 — Warp-level collectives: a warp IS a 32-rank communicator.
//
// Map the vocabulary:     MPI / NCCL               CUDA warp
//                         communicator         ->  warp (or the mask of participating lanes)
//                         rank                 ->  lane (threadIdx.x % 32)
//                         Broadcast            ->  __shfl_sync(mask, v, root)
//                         Reduce (to root)     ->  __shfl_down_sync tree, result in lane 0
//                         AllReduce            ->  __shfl_xor_sync butterfly  (recursive doubling)
//                         Scan / prefix sum    ->  __shfl_up_sync  (Hillis-Steele)
//                         AllGather            ->  32 x __shfl_sync (each lane reads every lane)
//                         Barrier / vote       ->  __syncwarp, __ballot_sync, __all_sync, __any_sync
//                         hardware reduce      ->  __reduce_add_sync (sm_80+, integers)
//
// The `mask` argument says which lanes participate; all of them must execute the call.
// Each demo runs one warp and prints what every lane holds afterwards.
#include "common.cuh"

constexpr unsigned FULL = 0xffffffffu;

__global__ void demo_broadcast(int* out) {
  int lane = threadIdx.x;
  int v = lane * 10;
  out[lane] = __shfl_sync(FULL, v, 5);  // every lane reads lane 5's register
}

__global__ void demo_reduce(int* out) {
  int lane = threadIdx.x;
  int v = lane;  // sum should be 0+1+...+31 = 496
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(FULL, v, off);
  out[lane] = v;  // only lane 0 is meaningful (like MPI_Reduce to root 0)
}

// Butterfly: in step k each lane exchanges with lane ^ (1<<k). After log2(32)=5 steps
// EVERY lane has the full sum, with no separate broadcast. This is recursive doubling —
// the same algorithm used for latency-optimal small-message AllReduce across GPUs.
__global__ void demo_allreduce(int* out, int* trace) {
  int lane = threadIdx.x;
  int v = lane;
  for (int k = 0; k < 5; ++k) {
    int mask = 1 << (4 - k);  // xor 16, 8, 4, 2, 1
    v += __shfl_xor_sync(FULL, v, mask);
    trace[k * 32 + lane] = v;
  }
  out[lane] = v;
}

// Inclusive scan: lane i ends with v0 + ... + vi.
__global__ void demo_scan(int* out) {
  int lane = threadIdx.x;
  int v = 1;  // scan of all ones = 1, 2, 3, ..., 32
  for (int off = 1; off < 32; off <<= 1) {
    int up = __shfl_up_sync(FULL, v, off);
    if (lane >= off) v += up;  // lanes < off have nothing "above" them
  }
  out[lane] = v;
}

// AllGather: each lane contributes 1 value, each lane ends with all 32 (here: their sum of squares,
// just to show every lane really saw every value).
__global__ void demo_allgather(int* out) {
  int lane = threadIdx.x;
  int mine = lane;
  int gathered[32];
#pragma unroll
  for (int src = 0; src < 32; ++src) gathered[src] = __shfl_sync(FULL, mine, src);
  int s = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) s += gathered[i] * gathered[i];
  out[lane] = s;  // 0^2 + ... + 31^2 = 10416 in every lane
}

__global__ void demo_vote(int* out) {
  int lane = threadIdx.x;
  bool pred = (lane % 3 == 0);
  unsigned ballot = __ballot_sync(FULL, pred);  // bit i set iff lane i's pred is true
  int count = __popc(ballot);
  int all = __all_sync(FULL, lane < 32), any = __any_sync(FULL, lane == 7);
  int hw_sum = __reduce_add_sync(FULL, lane);  // single instruction on sm_80+
  int hw_max = __reduce_max_sync(FULL, lane * 2);
  if (lane == 0) {
    out[0] = (int)ballot; out[1] = count; out[2] = all; out[3] = any;
    out[4] = hw_sum; out[5] = hw_max;
  }
}

// Sub-communicators: using `width`, a warp splits into 4 independent groups of 8 lanes.
// (Like MPI_Comm_split / ncclCommSplit.)
__global__ void demo_subgroups(int* out) {
  int lane = threadIdx.x;
  int v = lane;
  for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(FULL, v, off, /*width=*/8);
  out[lane] = v;  // lanes 0-7: 28, 8-15: 92, 16-23: 156, 24-31: 220
}

static void print_lanes(const char* title, int* d, int* h) {
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h, d, 32 * sizeof(int), cudaMemcpyDeviceToHost));
  printf("%s\n  ", title);
  for (int i = 0; i < 32; ++i) printf("%d%s", h[i], i == 15 ? "\n  " : " ");
  printf("\n");
}

int main() {
  int *d, *dtrace, h[32], htrace[5 * 32];
  CUDA_CHECK(cudaMalloc(&d, 32 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dtrace, 5 * 32 * sizeof(int)));

  demo_broadcast<<<1, 32>>>(d);
  print_lanes("Broadcast from lane 5 (v = lane*10):", d, h);

  demo_reduce<<<1, 32>>>(d);
  print_lanes("Reduce via shfl_down (only lane 0 = 496 is the answer; others are partials):", d, h);

  demo_allreduce<<<1, 32>>>(d, dtrace);
  print_lanes("AllReduce via shfl_xor butterfly (every lane = 496):", d, h);
  CUDA_CHECK(cudaMemcpy(htrace, dtrace, sizeof(htrace), cudaMemcpyDeviceToHost));
  printf("  butterfly trace (lanes 0..7 after each step):\n");
  for (int k = 0; k < 5; ++k) {
    printf("    step %d (xor %2d):", k, 1 << (4 - k));
    for (int i = 0; i < 8; ++i) printf(" %4d", htrace[k * 32 + i]);
    printf("\n");
  }
  printf("\n");

  demo_scan<<<1, 32>>>(d);
  print_lanes("Inclusive scan of all-ones via shfl_up:", d, h);

  demo_allgather<<<1, 32>>>(d);
  print_lanes("AllGather (each lane computes sum of squares of all 32 values = 10416):", d, h);

  demo_subgroups<<<1, 32>>>(d);
  print_lanes("AllReduce inside 4 sub-groups of 8 lanes (width=8):", d, h);

  demo_vote<<<1, 32>>>(d);
  CUDA_CHECK(cudaMemcpy(h, d, 6 * sizeof(int), cudaMemcpyDeviceToHost));
  printf("Votes & hardware reductions:\n");
  printf("  ballot(lane %% 3 == 0) = 0x%08x, popc = %d\n", (unsigned)h[0], h[1]);
  printf("  all(lane<32) = %d, any(lane==7) = %d\n", h[2], h[3]);
  printf("  __reduce_add_sync(lane) = %d, __reduce_max_sync(lane*2) = %d\n", h[4], h[5]);

  CUDA_CHECK(cudaFree(d));
  CUDA_CHECK(cudaFree(dtrace));
  return 0;
}
