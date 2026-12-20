NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /data/training/vincent-zhou/tlr/envs/cuda130/bin/nvcc)
SANITIZER ?= $(shell command -v compute-sanitizer 2>/dev/null || echo /data/training/vincent-zhou/tlr/envs/cuda130/bin/compute-sanitizer)
CUDA_LIB  := $(abspath $(dir $(NVCC))../targets/x86_64-linux/lib)
ARCH      ?= sm_90
NVCCFLAGS  = -O3 -arch=$(ARCH) --ptxas-options=-v -Xcompiler "-Wall -Wextra"
LDFLAGS    = -lcublas -Xlinker -rpath,$(CUDA_LIB)

all: matmul

matmul: matmul.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

memcheck: matmul
	$(SANITIZER) --tool memcheck --error-exitcode=1 ./matmul 130 1 all

clean:
	rm -f matmul

.PHONY: all memcheck clean
