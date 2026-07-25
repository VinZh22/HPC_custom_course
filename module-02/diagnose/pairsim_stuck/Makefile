# pairsim build.  make → ./pairsim + ./pairsim_vg   make memcheck → valgrind run
CC      = gcc
CFLAGS  = -O3 -march=native -g -Wall -Wextra -fopenmp   # benchmark flags + OpenMP (module-02)

all: pairsim pairsim_vg

pairsim: pairsim.c
	$(CC) $(CFLAGS) $< -o $@ -lm

# valgrind's synthetic CPU can't decode AVX-512, so the memcheck gate runs a
# plain-ISA build. -fopenmp stays: valgrind handles libgomp fine (it just
# serializes the threads) — keep OMP_NUM_THREADS small under valgrind.
pairsim_vg: pairsim.c
	$(CC) -O2 -g -Wall -Wextra -fopenmp $< -o $@ -lm

memcheck: pairsim_vg
	OMP_NUM_THREADS=2 valgrind --leak-check=full --errors-for-leak-kinds=definite ./pairsim_vg 256 1

clean:
	rm -f pairsim pairsim_vg

.PHONY: all memcheck clean
