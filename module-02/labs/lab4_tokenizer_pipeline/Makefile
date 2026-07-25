# Lab 4 build.  make → ./tokenize + ./tokenize_vg   make memcheck → valgrind run
CC      = gcc
CFLAGS  = -O3 -march=native -g -Wall -Wextra -fopenmp   # benchmark flags + OpenMP (README §2.2)

all: tokenize tokenize_vg

tokenize: tokenize.c
	$(CC) $(CFLAGS) $< -o $@

# valgrind's synthetic CPU can't decode AVX-512, so the memcheck gate runs a
# plain-ISA build. -fopenmp stays (valgrind handles libgomp fine) — just keep
# OMP_NUM_THREADS small: memcheck serializes threads anyway. libgomp parks its
# thread pool at exit ("possibly lost: ~288 bytes") — only DEFINITE leaks count.
tokenize_vg: tokenize.c
	$(CC) -O2 -g -Wall -Wextra -fopenmp $< -o $@

memcheck: tokenize_vg
	OMP_NUM_THREADS=2 OMP_SCHEDULE=static valgrind --leak-check=full ./tokenize_vg 256 1 all

clean:
	rm -f tokenize tokenize_vg

.PHONY: all memcheck clean
