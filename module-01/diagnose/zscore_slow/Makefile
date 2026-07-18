# zscore build.  make → ./zscore   make cachegrind → reduced-size evidence run
CC      = gcc
CFLAGS  = -O2 -g -Wall -Wextra   # -g so cg_annotate can point at source lines
LDLIBS  = -lm

zscore: zscore.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

cachegrind: zscore
	valgrind --tool=cachegrind --cache-sim=yes --cachegrind-out-file=cachegrind.out ./zscore 8192 512
	@echo "now: cg_annotate cachegrind.out"

clean:
	rm -f zscore cachegrind.out*

.PHONY: cachegrind clean
