NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /data/training/vincent-zhou/tlr/envs/cuda130/bin/nvcc)
SANITIZER ?= $(shell command -v compute-sanitizer 2>/dev/null || echo /data/training/vincent-zhou/tlr/envs/cuda130/bin/compute-sanitizer)
ARCH      ?= sm_90
NVCCFLAGS  = -O3 -arch=$(ARCH) --ptxas-options=-v -Xcompiler "-Wall -Wextra"

all: softmax_ln

softmax_ln: softmax_ln.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

memcheck: softmax_ln
	$(SANITIZER) --tool memcheck --error-exitcode=1 ./softmax_ln 16 1000 1 all

clean:
	rm -f softmax_ln

.PHONY: all memcheck clean
