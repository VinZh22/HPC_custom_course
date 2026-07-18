# Lab 1 build.  make → ./matmul + ./matmul_vg   make memcheck → valgrind run
CC      = gcc
CFLAGS  = -O3 -march=native -g -Wall -Wextra   # benchmark flags (module-00 README §0.2)

all: matmul matmul_vg

matmul: matmul.c
	$(CC) $(CFLAGS) $< -o $@

# valgrind's synthetic CPU can't decode AVX-512, so the memcheck gate runs a
# plain-ISA build — index-math bugs don't care about the vector width.
matmul_vg: matmul.c
	$(CC) -O2 -g -Wall -Wextra $< -o $@

memcheck: matmul_vg
	valgrind --leak-check=full ./matmul_vg 100 1 all 64

clean:
	rm -f matmul matmul_vg

.PHONY: all memcheck clean
