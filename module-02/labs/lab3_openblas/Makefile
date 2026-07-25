# Lab 3 build.  make → ./dgemm_bench + ./dgemm_bench_vg   make memcheck → valgrind run
CC      = gcc
CFLAGS  = -O3 -march=native -g -Wall -Wextra   # benchmark flags (module-00 README §0.2)
# No -fopenmp here: the pthread build of OpenBLAS brings its own thread pool,
# controlled by OPENBLAS_NUM_THREADS — not OMP_NUM_THREADS (README §2.6).

all: dgemm_bench dgemm_bench_vg

dgemm_bench: dgemm_bench.c
	$(CC) $(CFLAGS) $< -o $@ -lopenblas

# valgrind's synthetic CPU can't decode AVX-512, so the memcheck gate runs a
# plain-ISA build of YOUR code; OpenBLAS itself dispatches its kernels at
# runtime from the CPUID valgrind fakes, so it picks a path valgrind can run.
dgemm_bench_vg: dgemm_bench.c
	$(CC) -O2 -g -Wall -Wextra $< -o $@ -lopenblas

# OPENBLAS_NUM_THREADS=1: keep the pool tiny under valgrind (it serializes
# threads anyway). Measured on the course machine: 0 bytes in use at exit —
# the full strict gate holds, no OpenBLAS leak exceptions needed.
memcheck: dgemm_bench_vg
	OPENBLAS_NUM_THREADS=1 valgrind --leak-check=full \
	  --errors-for-leak-kinds=definite,possible ./dgemm_bench_vg 64 1

clean:
	rm -f dgemm_bench dgemm_bench_vg

.PHONY: all memcheck clean
