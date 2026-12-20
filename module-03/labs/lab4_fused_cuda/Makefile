NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /data/training/vincent-zhou/tlr/envs/cuda130/bin/nvcc)
SANITIZER ?= $(shell command -v compute-sanitizer 2>/dev/null || echo /data/training/vincent-zhou/tlr/envs/cuda130/bin/compute-sanitizer)
ARCH      ?= sm_90
NVCCFLAGS  = -O3 -arch=$(ARCH) --ptxas-options=-v -Xcompiler "-Wall -Wextra"

all: fused_ops

fused_ops: fused_ops.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

memcheck: fused_ops
	$(SANITIZER) --tool memcheck --error-exitcode=1 ./fused_ops 16 768 1 all

clean:
	rm -f fused_ops

.PHONY: all memcheck clean
