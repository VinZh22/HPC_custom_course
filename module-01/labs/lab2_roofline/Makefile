# Lab 2 build: the two peak-FLOPs roofs + STREAM (reused from module-00).
CC          = gcc
STREAM_SRC  = ../../../module-00/labs/lab3_cluster_report/stream.c
STREAM_SIZE = 134000000   # same >=4x-L3 sizing as the module-00 cluster report

all: peakflops peakflops_scalar stream

peakflops: peakflops.c                     # vectorized roof (AVX-512 FMA)
	$(CC) -O3 -march=native -mprefer-vector-width=512 -g -Wall -Wextra $< -o $@
# -mprefer-vector-width=512: on this uarch gcc otherwise plays safe and emits
# 256-bit ymm — measured cost: ~half the peak. Flags are part of the result.

peakflops_scalar: peakflops.c              # scalar roof (what unvectorized code gets)
	$(CC) -O2 -fno-tree-vectorize -g -Wall -Wextra $< -o $@

stream: $(STREAM_SRC)
	$(CC) -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=$(STREAM_SIZE) $< -o $@

clean:
	rm -f peakflops peakflops_scalar stream

.PHONY: all clean
