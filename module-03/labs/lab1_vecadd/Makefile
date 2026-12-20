NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /data/training/vincent-zhou/tlr/envs/cuda130/bin/nvcc)
SANITIZER ?= $(shell command -v compute-sanitizer 2>/dev/null || echo /data/training/vincent-zhou/tlr/envs/cuda130/bin/compute-sanitizer)
ARCH      ?= sm_90
NVCCFLAGS  = -O3 -arch=$(ARCH) --ptxas-options=-v -Xcompiler "-Wall -Wextra"

all: vecadd

vecadd: vecadd.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

memcheck: vecadd
	$(SANITIZER) --tool memcheck --error-exitcode=1 ./vecadd 1025 1

clean:
	rm -f vecadd

.PHONY: all memcheck clean
