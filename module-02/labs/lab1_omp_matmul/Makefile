# Lab 1 build.  make → ./omp_matmul (+ _novec, _vg)   make memcheck → valgrind
CC      = gcc
CFLAGS  = -O3 -march=native -fopenmp -g -Wall -Wextra   # course flags + OpenMP (README §2.2)

all: omp_matmul omp_matmul_novec omp_matmul_vg

omp_matmul: omp_matmul.c
	$(CC) $(CFLAGS) $< -o $@

# The SIMD forfeit (README §2.4): identical code, loop auto-vectorization off.
# bench.py prices the vector units at one thread with this binary.
omp_matmul_novec: omp_matmul.c
	$(CC) $(CFLAGS) -fno-tree-vectorize $< -o $@

# valgrind's synthetic CPU can't decode AVX-512, so the memcheck gate runs a
# plain-ISA build. -fopenmp stays on (valgrind handles libgomp fine — just
# keep OMP_NUM_THREADS small under it).
omp_matmul_vg: omp_matmul.c
	$(CC) -O2 -g -Wall -Wextra -fopenmp $< -o $@

# Leak gate is 'definite' ONLY: libgomp parks thread stacks that valgrind
# reports as "possibly lost" — that's libgomp's business, not a lab bug.
memcheck: omp_matmul_vg
	OMP_NUM_THREADS=2 valgrind --leak-check=full --errors-for-leak-kinds=definite ./omp_matmul_vg 100 1 all 64

clean:
	rm -f omp_matmul omp_matmul_novec omp_matmul_vg

.PHONY: all memcheck clean
