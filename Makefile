# Build every lesson into ./bin.   make            -> build all (lessons + Codex lab)
#                                  make bin/05_reduction
#                                  make run-05     -> build + run lesson 05
#                                  make lab        -> build only the Codex lab programs
#                                  make lab-test   -> run the Codex lab's own test target
NVCC      ?= /usr/local/cuda/bin/nvcc
ARCH      ?= sm_90
NVFLAGS   ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo
# NCCL comes from the pip wheel (nvidia-nccl) already in ~/.venv.
NCCL_HOME ?= $(HOME)/.venv/lib/python3.12/site-packages/nvidia/nccl
NCCL_FLAGS = -I$(NCCL_HOME)/include -L$(NCCL_HOME)/lib -l:libnccl.so.2 -Xlinker -rpath=$(NCCL_HOME)/lib

SRCS  := $(wildcard [0-9][0-9]_*.cu)
BINS  := $(patsubst %.cu,bin/%,$(SRCS))

# Separate project written by Codex, in a sibling folder (same layout on the Mac and the H100).
# Its files are left where they are; binaries go to bin/lab/. Override: make LAB_DIR=/path
LAB_DIR  ?= ../cuda-collectives-lab
LAB_SRCS := $(wildcard $(LAB_DIR)/[0-9]*.cu)
LAB_HDRS := $(wildcard $(LAB_DIR)/*.cuh)
LAB_BINS := $(patsubst $(LAB_DIR)/%.cu,bin/lab/%,$(LAB_SRCS))

all: $(BINS) lab

bin/%: %.cu common.cuh | bin
	$(NVCC) $(NVFLAGS) $< -o $@ $(EXTRA_$*)

# per-lesson extra link flags
EXTRA_04_matmul            = -lcublas
EXTRA_12_nccl_basics       = $(NCCL_FLAGS)
EXTRA_13_nccl_multiprocess = $(NCCL_FLAGS)

lab: $(LAB_BINS)

bin/lab/%: $(LAB_DIR)/%.cu $(LAB_HDRS) | bin/lab
	$(NVCC) $(NVFLAGS) -I$(LAB_DIR) $< -o $@

lab-test: lab
	$(MAKE) -C $(LAB_DIR) test

bin bin/lab:
	mkdir -p $@

run-%: all
	./bin/$(notdir $(basename $(wildcard $*_*.cu)))

clean:
	rm -rf bin

.PHONY: all lab lab-test clean
