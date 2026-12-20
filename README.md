# CUDA, from basics to collectives (on 1× H100 PCIe)

Each lesson is one self-contained `.cu` file. The header comment explains the concepts, the code
checks its own results, and it prints numbers you can reason about. Read the source first, run it,
then try the exercises.

```bash
# on the GPU box (ssh ubuntu@209.20.157.9)
cd ~/cuda-learn
make -j            # builds all 14 lessons into bin/ and the Codex lab into bin/lab/
make run-05        # build + run one lesson
./bin/10_ring_collectives 32
```

Toolchain: CUDA 13.0 at `/usr/local/cuda` (note: plain `nvcc` on PATH is an old 12.0, so the
Makefile uses the full path). NCCL 2.30 comes from the pip wheel in `~/.venv`.

## Part 1 — Basics
| # | File | You learn |
|---|------|-----------|
| 01 | `01_hello.cu` | kernels, grid/block/warp/lane, device properties, blocks run in no fixed order across 114 SMs |
| 02 | `02_vector_add.cu` | cudaMalloc/Memcpy, bounds checks, grid-stride loops, error checking, block-size sweep |
| 03 | `03_memory.cu` | PCIe vs HBM (55 GB/s vs 1.85 TB/s), pinned memory, coalescing, float4 |
| 04 | `04_matmul.cu` | shared-memory tiling, `__syncthreads`, register blocking, comparison with cuBLAS |

## Part 2 — Intermediate (parallel patterns and on-GPU collectives)
| # | File | You learn |
|---|------|-----------|
| 05 | `05_reduction.cu` | atomics → smem tree → warp shuffle → grid-stride+float4 (reaches HBM bandwidth) |
| 06 | `06_warp_collectives.cu` | **a warp is a 32-rank communicator**: broadcast, reduce, butterfly allreduce, scan, allgather, vote, sub-groups |
| 07 | `07_cooperative_groups.cu` | CG tiles, `cg::reduce`, grid-wide AllReduce with `grid.sync()` and cooperative launch |
| 08 | `08_scan.cu` | warp → block → multi-block prefix sum, compared with CUB |
| 09 | `09_streams.cu` | streams, overlapping copies with compute, events as cross-stream dependencies |

## Part 3 — Collectives across "GPUs"
| # | File | You learn |
|---|------|-----------|
| 10 | `10_ring_collectives.cu` | ring ReduceScatter / AllGather / AllReduce vs naive, built from streams + events over R simulated ranks; the 2(R-1)/R traffic law |
| 11 | `11_custom_allreduce.cu` | one-shot vs two-shot AllReduce kernels using peer pointers (the vLLM / TRT-LLM approach); which one wins depends on message size |
| 12 | `12_nccl_basics.cu` | NCCL API: AllReduce, AllGather, ReduceScatter, Broadcast, group calls, a ring built from `ncclSend`/`ncclRecv`, algbw/busbw |
| 13 | `13_nccl_multiprocess.cu` | one process per GPU like torchrun: unique-id bootstrap, `ncclCommInitRank`, `ncclCommSplit` |
| 14 | `14_ipc_allreduce.cu` | real multi-process AllReduce on one GPU via CUDA IPC memory and event handles |

**Single-GPU tricks.** NCCL normally refuses two ranks on one GPU. NCCL 2.30 lets you opt in:
`NCCL_MULTI_RANK_GPU_ENABLE=1 ./bin/13_nccl_multiprocess 4`. Lessons 10, 11 and 14 need no
special setup. All the collective code is written so that it runs unchanged on a multi-GPU node.

## Codex lab (`../cuda-collectives-lab`)
A separate set of short programs (launch, warp, block, grid, scan, compact, thread-block
**clusters** (07, Hopper-only), and a benchmark). The Makefile here builds them into `bin/lab/`
without moving them. `make lab-test` runs that lab's own boundary-size tests in its folder.
They overlap with lessons 01–08 and are a good second angle on the same ideas. 07_cluster is the
only place clusters and distributed shared memory appear.

## Exercises
- **02** Remove the `if (i < n)` and run under `compute-sanitizer`.
- **04** Add float4 loads to `mm_regblock`. Try TM=TN=8. Profile with `ncu --set full ./bin/04_matmul 2048`.
- **05** Make `block_reduce_sum` generic (max, min), and compute mean and variance in a single pass.
- **06** Write a warp-level *exclusive* scan, and a "reduce-scatter" where lane i ends with element i of 32 vectors.
- **07** Replace the 3-kernel version with one that uses atomics plus a "last block done" counter (no grid.sync).
- **09** `nsys profile -o s ./bin/09_streams` and find the overlap in the timeline.
- **10** Implement **ring broadcast with pipelining** (split into chunks, forward as they arrive), and a
  **tree** reduce. Count the steps against the bytes. Remove the RS→AG barrier and argue why it is still correct.
- **11** Replace the event barrier in two-shot with a flag barrier *inside* the kernel
  (`cuda::atomic_ref` with system scope). Why is that dangerous when ranks share one GPU?
- **12** Sweep `ncclAllGather` / `ncclReduceScatter` too. Try `NCCL_ALGO=Ring|Tree` and `NCCL_DEBUG=INFO`.
- **13** Run 4 ranks with the opt-in env var, time a *second* AllReduce, and compare it with the first.
- **14** Add one-shot to the IPC version and sweep message sizes, as in lesson 11.
# cuda-lab
