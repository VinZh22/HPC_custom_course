# Lab 2 build.  make → ./hist + ./hist_vg   make memcheck → valgrind run
CC      = gcc
CFLAGS  = -O3 -march=native -g -Wall -Wextra -fopenmp   # benchmark flags (module-00 §0.2) + OpenMP

all: hist hist_vg

hist: hist.c
	$(CC) $(CFLAGS) $< -o $@

# valgrind's synthetic CPU can't decode AVX-512, so the memcheck gate runs a
# plain-ISA build — slot-ownership and merge bugs don't care about the vector
# width. -fopenmp stays (valgrind handles libgomp fine); the memcheck run just
# keeps OMP_NUM_THREADS small because valgrind serializes threads anyway.
hist_vg: hist.c
	$(CC) -O2 -g -Wall -Wextra -fopenmp $< -o $@

memcheck: hist_vg
	OMP_NUM_THREADS=2 valgrind --leak-check=full ./hist_vg 1048576 1 all

clean:
	rm -f hist hist_vg

.PHONY: all memcheck clean
