# Findings — zscore_slow

<!-- Fill "Hypothesis" and "Evidence" BEFORE changing code (TUTOR.md rule 4).
     The deliverable is pasted evidence + a file:line, not an essay. -->

## Hypothesis (before touching the code)

the loop should be reversed, outer should be over S, and inner should be over F since S is the row, and having 3 loops over S makes it revisit the same cells over

## Evidence (cachegrind)

Command used:

```
(exact valgrind/cg_annotate commands)
```

The convicting lines (paste the cg_annotate excerpt — miss counts/rates on
the guilty source lines):

```
(paste here)
```

## Root cause

- `file:line` —
- One sentence:

## Fix

(one sentence: what changed)

## Measured

| | `mbps=` (default size) |
|---|---|
| Before fix | |
| After fix | |

Exact commands:

```
(paste here)
```
