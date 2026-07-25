# Findings — pairsim_stuck

<!-- Fill "Hypothesis" and "Evidence" for a defect BEFORE fixing it
     (TUTOR.md rule 4). Two root causes: document both. The deliverable is
     pasted evidence + a file:line each, not an essay. -->

## Defect 1

### Hypothesis (before touching the code)

(one or two sentences)

### Evidence

Commands used:

```
(exact commands — the gdb sampling one-liner and/or the run matrix)
```

The convicting output (gdb backtrace excerpt and/or OMP_NUM_THREADS sweep):

```
(paste here)
```

### Root cause

- `file:line` —
- One sentence:

### Fix

(one sentence: what changed)

## Defect 2

### Hypothesis (before touching the code)

(one or two sentences)

### Evidence

Commands used:

```
(paste here)
```

The convicting output:

```
(paste here)
```

### Root cause

- `file:line` —
- One sentence:

### Fix

(one sentence: what changed)

## Measured

| Configuration | `mpairs=` (E=8192) |
|---|---|
| Serial baseline (`OMP_NUM_THREADS=1`, shipped code) | |
| Shipped code @16T | |
| After fix 1 only @16T | |
| After fix 1+2 @16T | |
| After fix 1+2 @64T | |

Exact commands:

```
(paste here)
```
