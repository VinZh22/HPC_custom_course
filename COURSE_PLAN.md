# HPC for AI — Custom Course Plan

A self-paced course taking you from "I train models on one GPU" to "I understand and can build
optimized, multi-GPU / multi-node training, inference, and post-training systems."

**Assumed background:** ML / Deep Learning / LLMs (single-device level), CS fundamentals, applied
mathematics. C/C++ seen academically but rusty — Module 0 includes a refresher.
**Not assumed:** parallel programming, computer architecture beyond basics, distributed systems.
**Hardware:** calibrated to your NVIDIA H200 SXM (`sm_90`, 132 SMs, 4.8 TB/s HBM3e, 989 TFLOP/s
BF16 dense) as established in Module 0 (Lab 3). Labs use real hardware from Module 3 onward — no
simulators. Because `ncu` is blocked by container `ERR_NVGPUCTRPERM`, GPU kernel profiling uses
`nsys` + PyTorch Profiler + `ptxas -v` + `cudaEvent` rooflines + `compute-sanitizer`. Multi-node /
scheduler-specific labs (Modules 4 and 8) carry stated single-node fallbacks.

**Format:** 10 core modules + 1 optional track (5B) ≈ 24–28 weeks at 8–10 h/week, covering
distributed training, optimized inference, and distributed RL runtime systems. From Module 2
onward, each module ships a graduate-coursebook-level **Typst** chapter (`module-XX.typ` →
`module-XX.pdf`) with bespoke vector SVG figures (`MODULE_FORMAT.md`), hands-on labs with
automated correctness + perf gates, and a diagnosis exercise. Compress or stretch as needed — the
module *order* is the important part: each layer builds on the one below.

```
Hardware → CPU parallelism → GPU programming → Communication → Distributed training (+ 5B: JAX/XLA)
                                                                      ↓
           Clusters & production ← Distributed RL runtimes ← Optimized inference
```

---

## Relationship to Companion Repo (`LLM_course`) — Zero-Overlap Boundary

This repo is paired with **`LLM_course`** (*Modern LLM Architecture, Training & Alignment*),
which is the textbook-grade theory and algorithms companion. Both repos maintain full
graduate-coursebook depth while dividing responsibilities cleanly with zero duplication:

- **`HPC_custom_course` (this repo) owns execution & hardware reality:** C/OpenMP/CUDA/Triton/Pallas
  kernels, MPI/NCCL collectives, PyTorch FSDP2/TP/CP/EP (`torch.compile` + CUDA Graphs) and JAX
  `shard_map` implementations, `perf`/`nsys`/`ptxas`/roofline profiling & diagnosis labs, serving
  engine benchmarks (vLLM/SGLang), distributed RL runtime profiling, and cluster/SLURM/MTBF ops.
- **`LLM_course` owns textbook math, architecture, training recipes & algorithms:** Transformer/MLA/MoE/RoPE
  derivations, analytical GPU roofline & KV-cache equations (M1), MTP/speculative math (M5),
  FP8/MXFP8 stability & Muon optimizer (M6), scaling laws & data (M7–M8), frontier 5D topology &
  DualPipe scheduling theory (M9), SFT/DPO/GRPO/DAPO/GSPO & RL off-policy staleness/agentic
  semantics (M10–M12), distillation, alignment, and evaluation (M13–M16).

| Topic | Theory & Math (`LLM_course`) | Implementation, Profiling & Benchmarks (`HPC_custom_course`) |
|---|---|---|
| Roofline, KV-cache, FlashAttention, Paged/Radix/Mooncake | **M1** (equations, online softmax, FA 1–3, serving concepts) | **M1** (CPU roofline + `common/bench`), **M3** (H200 CUDA/Triton fusion), & **M6** (Triton FlashAttention kernel, `cudaEvent` HBM proof, vLLM vs SGLang frontiers) |
| Collectives, NCCL, FSDP2, TP/CP/EP, Cluster Ops | **M9** (activation memory math, DualPipe/ZB simulator, Llama 3 / DeepSeek-V3 5D topology recipes) | **M4** (MPI/Ring AllReduce/NCCL), **M5** (DDP/FSDP2/TP/CP/EP/FP8/`torch.compile` + `nsys`), **M5B** (JAX/XLA/Pallas), **M8** (SLURM/checkpoints/MTBF/DCGM) |
| Precision Regimes (FP8/MXFP8) & Speculation | **M5** (MTP, EAGLE/Medusa acceptance math) & **M6** (FP8/MXFP8 scaling, QK-Norm, Muon) | **M3** (Hopper Tensor Cores), **M5** (`torchao`/TE FP8 training MFU), **M6** (FP8 KV-cache, AWQ, CUDA Graphs, speculative serving) |
| RL Post-Training Infrastructure | **M11–M12** (GRPO/DAPO/GSPO, $\pi_{\text{old}} \neq \pi_\theta$ mismatch, staleness simulator, agentic RL) | **M7** (real multi-GPU rollout+learner runtime, NCCL weight-sync latency, `nsys` straggler bubbles) |

When authoring a Typst chapter (`module-XX.typ`) here, cite the corresponding `LLM_course` module
for full architectural/algorithmic derivations instead of duplicating them — devote this repo's
coursebook prose to hardware mechanisms, implementation trade-offs, and empirical profiling.

---

## Modules at a Glance

| # | Module | Weeks | Companion Theory (`LLM_course`) |
|---|---|---|---|
| 0 | Setup, C Refresher & Know Your Cluster | 0–1 | — |
| 1 | Hardware Architecture & the Performance Mental Model | 1–2 | M1 (GPU roofline) |
| 2 | CPU Parallelism: Threads, SIMD, OpenMP | 3–4 | — |
| 3 | GPU Architecture & CUDA Programming | 5–8 | M1 (FA 1–3 HW), M6 (FP8) |
| 4 | Communication: MPI, Collectives & NCCL | 9–10 | M9 (cost-model reference) |
| 5 | Distributed Training: FSDP2, `torch.compile`, 5D Parallelism & FP8 | 11–14 | M4 (MoE), M6 (FP8), M9 (5D & DualPipe) |
| 5B | *(Optional Track)* Compiler-Driven Distributed ML: JAX, XLA & Pallas | +2–3 | — |
| 6 | Optimized Inference & Serving | 15–18 | M1 (KV/FA/Paged/Radix), M5 (Speculation) |
| 7 | Distributed RL & Post-Training Runtime Systems | 19–20 | M11 (GRPO/DAPO), M12 (Asynchrony & Mismatch) |
| 8 | Clusters, Systems & Production Concerns | 21–22 | M9 (reliability context) |
| 9 | Capstone | 23+ | Full stack |

---

## Module 0 — Setup, C Refresher & Know Your Cluster (Weeks 0–1)

Get an environment where you can actually measure things. HPC is an empirical discipline:
every claim in this course should be verified with a benchmark you ran yourself.

### Setup
- Linux toolchain: `gcc`/`clang`, `perf`, `htop`, `numactl`, CMake.
- Python stack: PyTorch (recent), Triton, Nsight Systems (`nsys`), `compute-sanitizer`, `py-spy`.

### C refresher (≈3–4 evenings — enough for Modules 1–3, not a full C course)
Your C is rusty, so warm it up on exactly the subset this course uses:
- Pointers, arrays, and pointer arithmetic; `malloc`/`free`; stack vs heap.
- Structs; passing by pointer; 2-D arrays as flat 1-D buffers with index math
  (`A[i*N + j]` — you'll write this a hundred times in matmul labs).
- Compiling and flags that matter here: `-O0` vs `-O2`/`-O3`, `-march=native`,
  a 20-line Makefile; timing code correctly (`clock_gettime`).
- Debug tooling you'll actually use: `gdb` basics, `valgrind` for memory errors.
- **Warm-up exercises:** (1) dynamic 2-D matrix alloc + transpose; (2) dot product with
  timing harness at `-O0` vs `-O3`; (3) intentional out-of-bounds bug found via valgrind.
- Reference while coding: *Modern C* (Gustedt, free PDF) or Beej's Guide to C — as lookup
  material, not cover-to-cover reading.

### Know your cluster
Map what you have now, because every later lab is designed against these numbers:
- Establish topology: single node vs multi-node, scheduler (`sinfo` / `qstat` / direct SSH).
- Node inventory: GPU model & count per node, `nvidia-smi topo -m` (NVLink vs PCIe pairs),
  CPU cores & NUMA layout (`lscpu`, `numactl --hardware`).
- Interconnect between nodes (InfiniBand? RoCE? plain Ethernet?) and nominal bandwidth.
- Storage layout (home vs scratch vs shared FS).

### Deliverable
`module-00/` — C warm-up exercises + `cluster-report.md`: node specs, GPU topology matrix,
interconnect, memory bandwidth (STREAM), peak FLOPs per GPU (spec sheet). This report is the
reference card for every roofline and cost model in the course.

---

## Module 1 — Hardware Architecture & the Performance Mental Model (Weeks 1–2)

Why code is slow. Everything later in the course is an application of the ideas here.

### Topics
- CPU microarchitecture for performance: pipelining, superscalar execution, instruction-level
  parallelism, branch prediction — just enough to reason about throughput.
- **The memory hierarchy** (the single most important topic): registers → L1/L2/L3 → DRAM;
  latency vs bandwidth; cache lines; spatial & temporal locality; NUMA.
- **Arithmetic intensity and the roofline model**: compute-bound vs memory-bound. You will use
  this model in *every* subsequent module.
- FLOPs accounting for deep learning: why matmul dominates, counting FLOPs of a transformer
  layer, what "Model FLOPs Utilization (MFU)" means.

### Labs
1. Naive triple-loop matmul in C; measure GFLOP/s. Add loop reordering, then cache blocking
   (tiling). Explain each speedup with the memory hierarchy.
2. Run STREAM; compute your machine's roofline; place your matmul variants on it.
3. Count the FLOPs of one forward+backward pass of a small transformer by hand; verify against
   PyTorch's profiler.
4. Turn your timing/plotting code from labs 1–2 into `common/bench` v1 (timer, GFLOP/s
   computation, roofline plot). Every later module reuses this harness — build it to last.

### Deliverable
`module-01/` — matmul variants + roofline plot of your machine with your kernels placed on it +
`common/bench` v1 + `zscore_slow` diagnosis.

### Resources
- Hennessy & Patterson, *Computer Architecture* (memory hierarchy chapters — skim, don't read cover to cover).
- "What Every Programmer Should Know About Memory" (Drepper) — sections 1–6.
- Roofline model paper (Williams et al.) or any lecture treatment of it.

---

## Module 2 — CPU Parallelism: Threads, SIMD, OpenMP (Weeks 3–4)

Your first parallel programs. CPU-land is where the concepts (races, synchronization, scaling
laws) are easiest to learn and debug — they transfer directly to GPUs and clusters.

### Topics
- Processes vs threads; shared memory; data races, mutexes, atomics, false sharing.
- OpenMP: `parallel for`, scheduling (static/dynamic/guided), reductions, thread affinity.
- SIMD vectorization: what AVX does, auto-vectorization and reading compiler reports, a taste
  of intrinsics.
- **Amdahl's law & Gustafson's law; strong vs weak scaling** — the vocabulary of every scaling
  discussion you'll ever have.
- Why you still shouldn't write your own BLAS: OpenBLAS/MKL as the standard of comparison.

### Labs
1. Parallelize your Module 1 tiled matmul with OpenMP; add vectorization; plot GFLOP/s vs
   thread count (strong scaling curve). Identify where and why scaling breaks.
2. Deliberately create a false-sharing bug; measure its cost; fix it.
3. Benchmark against OpenBLAS. Aim for ≥50% of its single-node performance — then read about
   what the last 2× costs.
4. Parallelize a real DL-adjacent workload: image preprocessing / tokenization pipeline
   (this is what `DataLoader` workers do for a living).

### Deliverable
`module-02/` — Typst coursebook (`module-02.pdf`) + parallel matmul & scaling plots +
`pairsim_stuck` diagnosis.

### Resources
- *Parallel Programming for Science and Engineering* (Victor Eijkhout, free online).
- OpenMP tutorial (Lawrence Livermore / HPC-tutorials).

---

## Module 3 — GPU Architecture & CUDA Programming (Weeks 5–8) *(Scaffolded)*

The core skill module. Four weeks because this is where the "no parallel programming background"
gap closes for real, calibrated to H200 SXM (`sm_90`).

### Topics
- GPU design philosophy vs CPU: throughput over latency; SMs, warps, SIMT execution,
  Little's law & latency hiding through massive oversubscription.
- CUDA programming model: grids/blocks/threads, grid-stride loops, kernel launches; memory
  spaces — global, shared, registers, constant; **memory coalescing** & 32-way bank conflicts.
- Occupancy (hardware resource budgets via `ptxas -v`), warp divergence, warp-shuffle reductions
  (`__shfl_down_sync`).
- Asynchrony: streams, events, pinned memory, overlapping copy & compute across PCIe.
- Hopper Tensor Cores and mixed precision (fp16/bf16/fp8) at the hardware level.
- **Triton**: writing fused block-level kernels from Python — your bridge from CUDA back to PyTorch.
- Profiling GPUs on this machine: Nsight Systems (`nsys`), PyTorch Profiler, `ptxas -v`,
  `cudaEvent` rooflines, and `compute-sanitizer`.

### Labs (a deliberate ladder — already scaffolded in `module-03/`)
1. Vector add & HBM3e floor (`lab1_vecadd`).
2. Naive SGEMM → shared-memory tiled SGEMM vs cuBLAS + H200 roofline (`lab2_matmul`).
3. Warp-shuffled Softmax & Welford LayerNorm (`lab3_softmax_layernorm`).
4. Fused `Bias + GELU + LayerNorm` CUDA kernel, Tier 2 (`lab4_fused_cuda`) — measuring HBM3e
   bytes saved vs separate kernels.
5. Rewrite Lab 4 in Triton (`lab5_fused_triton`); compare effort and performance.
6. Profile a real PyTorch training step with `nsys` + PyTorch Profiler (`lab6_nsys_profile`).
7. **Diagnose:** `transpose_slow` (finding two root causes with profiler/sanitizer evidence).

### Deliverable
`module-03/` — Typst coursebook (`module-03.pdf`) + CUDA/Triton kernel ladder + `roofline_m3.png`
+ `profile_summary.json` + `transpose_slow` diagnosis.

### Resources
- **Programming Massively Parallel Processors** (Kirk & Hwu, 4th ed.) — chapters 1–6, 10 minimum.
- GPU MODE lecture series (YouTube) — practitioner-level, LLM-focused.
- Triton official tutorials (fused softmax, matmul).
- Simon Boehm's blog post "How to Optimize a CUDA Matmul Kernel" — read *after* Lab 2.

---

## Module 4 — Communication: MPI, Collectives & NCCL (Weeks 9–10)

Distributed training is 20% math and 80% moving bytes. This module owns all low-level collective
algorithms, interconnect physics, and NCCL benchmarking (referenced by `LLM_course` M9).

### Topics
- Anatomy of a cluster: nodes, NVLink/NVSwitch (intra-node), InfiniBand / RoCE (inter-node),
  network topologies; where the bandwidth cliffs are.
- MPI fundamentals: ranks, point-to-point send/recv, and the **collectives** — broadcast,
  scatter/gather, all-gather, reduce-scatter, **all-reduce**, **all-to-all** (crucial for MoE EP
  and Ulysses CP).
- The **ring all-reduce algorithm** and its cost model: `2·(N−1)/N · size / bandwidth` — derive
  it, implement it, verify it. Tree / double-binary-tree latency and in-network reduction (SHARP).
- NCCL: how it maps collectives onto NVLink/IB topology; `nccl-tests`; `NCCL_DEBUG=INFO`.
- Launching things: `mpirun`, `torchrun`, and SLURM (`sbatch`, `srun`) basics.
- Communication cost modeling: latency (α) – bandwidth (β) model; when messages are too small.

### Labs
1. MPI hello-world → ping-pong latency/bandwidth measurement between two ranks.
2. **Implement ring all-reduce yourself** with MPI point-to-point ops; validate against
   `MPI_Allreduce`; measure and compare to the cost model.
3. Run `nccl-tests` (`all_reduce_perf`, `all_gather_perf`, `alltoall_perf`) on your cluster:
   bus bandwidth intra-node (NVLink/PCIe) vs inter-node (IB/RoCE); compare against Module 0.
4. Multi-process launch verification (`torchrun` / SLURM): verify NCCL selects the fast
   interconnect (`NCCL_DEBUG=INFO`). *(Single-node fallback: multi-GPU single-node verification.)*
5. **Diagnose:** tiny-message unbucketed collective bottleneck under `nsys`.

### Deliverable
`module-04/` — Typst coursebook (`module-04.pdf`) + ring all-reduce implementation + measured vs
predicted cost plot + `nccl-tests` busbw curves + diagnose exercise.

### Resources
- Eijkhout's MPI chapters; MPI tutorial (mpitutorial.com).
- NVIDIA NCCL documentation + the classic "ring all-reduce" Baidu blog post.

---

## Module 5 — Distributed Training: FSDP2, `torch.compile`, 5D Parallelism & FP8 (Weeks 11–14)

The hands-on distributed training centerpiece. *Companion theory:* read `LLM_course` **M4** (MoE
routing), **M6** (FP8 numerics), and **M9** (activation memory derivations, 5D frontier topology
recipes, and DualPipe scheduling theory) alongside these labs — do not re-derive them here.

### Part A — PyTorch Compilation, Data Parallelism, FSDP2 & FP8 Training (Weeks 11–12)
- Empirical memory accounting (`torch.cuda.memory._record_memory_history()` + `memory_summary`):
  verifying the `16·P` training-state budget and activation memory with/without checkpointing.
- **Modern PyTorch training compilation:** `torch.compile` / TorchInductor graph-break diagnostics
  (`TORCH_LOGS="graph_breaks"`), registering custom Triton ops via `torch.library` so your
  Module 3 kernels compose cleanly with distributed training.
- Data parallelism mechanics: gradient bucketing and backward-pass all-reduce overlap on CUDA
  streams (why naive parameter-server designs fail).
- **PyTorch FSDP2 (`fully_shard`, `DTensor`, `DeviceMesh`)** & Hybrid Sharding (HSDP): per-parameter
  sharding vs legacy FSDP1, prefetching `all-gather` overlap, `reduce-scatter` communication.
- **FP8 Training in Practice:** `torchao` Float8 / NVIDIA Transformer Engine on Hopper H200;
  delayed vs current / block-wise scaling (`E4M3` fwd / `E5M2` bwd — math in `LLM_course` M6);
  measuring achieved MFU gain vs loss parity against BF16.

### Part B — Model, Context & Expert Parallelism Hands-On (Weeks 13–14)
- **Tensor & Sequence Parallelism (TP + SP):** Megatron column/row splits on `DeviceMesh`, why
  TP stays inside NVLink.
- **Pipeline Parallelism (PP):** implementing/measuring 1F1B micro-batching (see `LLM_course` M9
  for zero-bubble and DualPipe scheduling theory).
- **Context Parallelism (CP):** Ring Attention (`isend`/`irecv` KV circulation overlapped with
  attention) vs DeepSpeed-Ulysses (`all-to-all` over heads).
- **Expert Parallelism (EP):** implementing token dispatch/combine via `all-to-all` and measuring
  load imbalance / communication overhead on an MoE layer.

### Labs
1. Write data-parallel training **from scratch** (`torch.distributed` primitives only: broadcast
   params, all-reduce grads). Switch to `DistributedDataParallel` and measure the overlap speedup.
2. Fine-tune a ~1–8B LLM with **PyTorch FSDP2 (`fully_shard`) + `torch.compile`** (fixing graph
   breaks and registering your Module 3 Triton kernel via `torch.library`) on 2–8 GPUs. Produce a
   predicted-vs-measured memory table and verify `all-gather` / `reduce-scatter` overlap in `nsys`.
3. Enable **FP8 training** (`torchao` Float8 or Transformer Engine) on the Lab 2 model; measure
   step-time speedup, MFU jump, and loss-curve divergence vs BF16 on H200.
4. Implement **2-way Tensor Parallelism** *by hand* on an MLP/attention block (explicit collectives)
   AND a standalone **Ring Attention (CP)** prototype (`isend`/`irecv`) across 2–4 GPUs; verify
   exact numerical parity against single-GPU execution.
5. Implement a minimal **MoE `all-to-all` Expert Parallelism** dispatch/combine benchmark across
   2–8 GPUs and measure imbalance cost under uniform vs skewed routing.
6. **Diagnose:** distributed training run with broken compute/comm overlap or rank straggler in `nsys`.

*(Note: the analytical 70B/405B 5D memory + DualPipe schedule design exercise lives in `LLM_course` M9.)*

### Deliverable
`module-05/` — Typst coursebook (`module-05.pdf`) + from-scratch DDP, FSDP2 + `torch.compile` +
FP8 benchmark & `nsys` overlap evidence, hand-rolled TP + Ring CP + MoE EP code, and diagnose exercise.

### Resources
- **HuggingFace *The Ultra-Scale Playbook*** — spine for 5D GPU execution.
- PyTorch `DTensor` / FSDP2, `torch.compile` / `torch.library`, and `torchao` Float8 docs.
- Companion theory: `LLM_course` M4, M6, M9; Stanford CS336 systems assignments.

---

## Module 5B *(Optional Track)* — Compiler-Driven Distributed ML: JAX, XLA & Pallas (+2–3 Weeks)

A compact, self-contained systems track teaching compiler-driven SPMD parallelism and custom
XLA/Pallas kernels — transferable across GPU and TPU fleets. Can be taken right after Module 5 or
in parallel with Module 6.

### Topics
- Functional ML & XLA compilation: `jax.jit`, PyTrees, `jax.lax.scan` (avoiding compile-time
  layer unrolling), inspecting XLA HLO IR (`lower().compile().as_text()`) to verify automatic fusion.
- **GSPMD vs Explicit `shard_map`:** `jax.sharding.Mesh`, `PartitionSpec`, `NamedSharding`
  (compiler-inserted collectives) vs `jax.experimental.shard_map` (explicit TP / Ring Attention
  control).
- **Profiling XLA:** JAX Profiler / XProf traces vs PyTorch `nsys`.
- **Pallas:** writing custom tiled GPU (Triton backend) / TPU (Mosaic backend) kernels inside JAX
  with `BlockSpec` and `jax.custom_vjp`.

### Labs
1. Port a small Transformer (RoPE, GQA, SwiGLU) to JAX (`lax.scan` over layers); inspect HLO fusion.
2. Shard it across 4–8 GPUs on a 2D mesh `(data, model)` using `NamedSharding`, then rewrite the
   parallel block with explicit `shard_map`; compare MFU against your Module 5 PyTorch FSDP2 run.
3. Port your Module 3 fused Triton kernel (or Module 6 FlashAttention forward) to **Pallas** and
   verify gradient parity via `jax.custom_vjp`.

### Deliverable
`module-05b/` — Typst coursebook (`module-05b.pdf`) + 2D-sharded JAX Transformer + PyTorch-vs-JAX
MFU table + Pallas custom kernel.

### Resources
- **Google DeepMind — *How to Scale Your Model*** (`jax-ml.github.io/scaling-book/`).
- Official JAX distributed sharding (`shard_map`) & Pallas documentation.

---

## Module 6 — Optimized Inference & Serving (Weeks 15–18)

Hands-on kernel implementation and serving-engine benchmarking. *Companion theory:* read
`LLM_course` **M1** (GPU decode roofline, KV-cache equations, online softmax derivation,
FlashAttention 1–3, PagedAttention, RadixAttention, Mooncake) and **M5** (MTP & speculative
decoding math) first — this module implements and measures them on real H200 hardware.

### Topics
- Measuring prefill vs decode rooflines via `cudaEvent` + `nsys` (confirming `LLM_course` M1
  equations on H200 HBM3e) and eliminating small-batch CPU launch overhead with **CUDA Graphs**.
- Implementing FlashAttention (training/prefill) and FlashDecoding (split-K over KV length) in
  Triton/CUDA — closing the loop from Module 3's fusion lab (plus Hopper TMA/WGMMA/FA-3 survey).
- Production serving mechanics: **continuous batching**, **chunked prefill**, **prefix caching
  (RadixAttention)**, **FP8 KV-cache**, weight quantization (AWQ / FP8), speculative decoding
  (draft model / EAGLE) in real engines, and **prefill–decode disaggregation**.
- Serving SLOs & benchmarking discipline: TTFT, TPOT/ITL, goodput, latency–throughput Pareto
  frontiers across **vLLM** and **SGLang** (plus survey of TensorRT-LLM).

### Labs
1. Measure single-request decode tokens/sec of a 7–8B model on your GPU (eager vs **CUDA Graphs**);
   compare against the bandwidth-bound prediction from `LLM_course` M1 and explain the gap.
2. Implement a **KV cache from scratch** inside a minimal GPT generation loop; measure speedup vs
   recomputation and verify memory growth.
3. **Implement FlashAttention** in Triton (or CUDA): tiled, online-softmax, never materializing
   the $S \times S$ attention matrix in HBM. Validate numerics against
   `torch.nn.functional.scaled_dot_product_attention`; measure peak VRAM and effective bandwidth
   (`cudaEvent` + `ptxas -v` + `nsys`) vs naive attention across sequence lengths. *(Stretch:
   FlashDecoding split-KV variant for decode.)*
4. **Serving engine frontier benchmark:** benchmark naive HF `generate` vs **vLLM** vs **SGLang**
   on the same 7–8B model under shared-prefix and mixed-length workloads; measure the isolated
   impact of continuous batching, chunked prefill, and prefix caching (RadixAttention).
5. **Quantization & speculation lab:** enable **FP8 (weights + KV-cache)** or AWQ (and optional
   draft/EAGLE speculative decoding); measure tokens/sec gain, TTFT/TPOT shift, and quality delta
   on a small eval set.
6. **Diagnose:** slow serving deployment (disabled prefix cache / prefill-induced decode stalls /
   KV-cache thrashing).

### Deliverable
`module-06/` — Typst coursebook (`module-06.pdf`) + KV-cache code + Triton FlashAttention kernel
with benchmark table + vLLM vs SGLang Pareto frontier plots + FP8/quantization measurements +
diagnose exercise.

### Resources
- Companion theory: `LLM_course` M1 & M5.
- vLLM, SGLang, and TensorRT-LLM docs; FlashAttention-2/3 papers.

---

## Module 7 — Distributed RL & Post-Training Runtime Systems (Weeks 19–20)

Modern post-training couples **Module 5 (distributed training)** and **Module 6 (optimized
inference)** on the same GPU fleet. *Companion theory:* read `LLM_course` **M11** (GRPO, DAPO,
Dr. GRPO, GSPO, CISPO) and **M12** (off-policy staleness, train–inference numerical mismatch
$\pi_{\text{old}} \neq \pi_\theta$, partial rollouts, agentic reward services) before these labs.

### Topics
- Anatomy of an RL post-training step on real hardware: **Rollout phase** (memory-bound decode,
  vLLM/SGLang, dynamic lengths) → **Verifier phase** (parallel CPU/sandboxed workers) → **Weight
  sync** → **Learner phase** (compute-bound FSDP2/Megatron update).
- **Colocated time-sharing vs disaggregated GPU pools:** GPU allocation ratios, sleep/wake memory
  overhead (releasing KV-cache & CUDA graphs cleanly between phases).
- **Fast weight synchronization:** direct GPU-to-GPU NCCL broadcast / CUDA IPC (`update_weights`)
  vs disk/CPU checkpoint reload; parameter re-sharding between FSDP2 trainer and TP rollout engine.
- **Eliminating GPU idle bubbles:** long-tail generation stragglers, continuous batching + length
  bucketing, sequence packing (`cu_seqlens` varlen FlashAttention) in the learner, async CPU
  verifier prefetching.
- Empirically measuring the **train–inference log-prob mismatch** ($\log\pi_{\text{rollout}} -
  \log\pi_{\text{trainer}}$) on real BF16 vs FP8 engines (`LLM_course` M12).

### Labs
1. **Weight-sync microbenchmark:** measure wall-time to synchronize a 7B model's weights from an
   FSDP2 trainer to a vLLM/SGLang inference engine via disk vs CPU vs direct NCCL broadcast.
2. **Real multi-GPU GRPO runtime & profiling (`verl` or minimal Ray+vLLM+FSDP2 harness):** run a
   verifiable-reward GRPO loop on 2–8 GPUs; capture an `nsys` + phase-timer breakdown (rollout,
   verifier, weight-sync, learner); identify the #1 GPU idle bubble and cut end-to-end step time
   by ≥25% (e.g., via sequence packing, FP8 rollouts, or async verification).
3. **Train–inference numerical audit:** log per-token $|\log\pi_{\text{vLLM}} - \log\pi_{\text{FSDP}}|$
   at identical weights in BF16 and FP8; verify how mismatch scales with sequence length.
4. **Diagnose:** RL training job stuck at <20% GPU utilization (straggler prompt + blocking CPU
   verifier + un-packed padding).

### Deliverable
`module-07/` — Typst coursebook (`module-07.pdf`) + weight-sync benchmark + `nsys`-profiled
multi-GPU GRPO runtime before/after table + train–inference mismatch audit + diagnose exercise.

### Resources
- Companion theory: `LLM_course` M11 & M12.
- `verl` (HybridFlow) & OpenRLHF codebases and docs.

---

## Module 8 — Clusters, Systems & Production Concerns (Weeks 21–22)

The unglamorous layer that determines whether fast code actually runs reliably at scale.

### Topics
- SLURM for real: job arrays, GRES/GPU scheduling, topology-aware placement.
- Containers on clusters: Docker vs Apptainer/enroot; reproducible CUDA environments.
- Storage & data pipelines at scale: parallel filesystems (Lustre), object storage,
  WebDataset/streaming loaders, the "GPUs starving on data" failure mode.
- **Fault tolerance & cluster reliability:** async sharded checkpointing (DCP), elastic training,
  Young–Daly optimal checkpoint interval ($\tau_{\text{opt}} = \sqrt{2\,\delta\,\text{MTBF}}$),
  silent data corruption & straggler detection.
- Observability: DCGM GPU metrics, NCCL debugging (`NCCL_DEBUG`), health checks.
- Cost & energy: $/token, GPU-hour economics, power as a first-class constraint.

### Labs
1. Containerize your Module 5 training job; run it under SLURM with an **async checkpoint +
   kill/resume test** (kill mid-run, resume, verify exact loss continuity). *(No scheduler?
   Substitute a shell-script/tmux launcher — checkpoint/kill/resume is the point.)*
2. Build a streaming data pipeline and prove (with `nsys` profiler evidence) the GPU is never
   input-starved.

### Deliverable
`module-08/` — Typst coursebook (`module-08.pdf`) + reproducible containerized job +
checkpoint/resume proof + zero-starvation dataloader profile.

---

## Module 9 — Capstone (Weeks 23+)

Pick one; each exercises the full stack. Write it up like a systems engineering report: design,
predicted performance (rooflines, comm models), measured results, and gap analysis.

1. **Train:** Pretrain a ~125M–1B model across multiple GPUs/nodes with a justified parallelism +
   FP8 config. Report MFU and scaling efficiency; beat your first attempt by ≥30%.
2. **Serve:** Build an inference service for a 7–8B model hitting explicit SLOs (e.g., p99 TTFT
   < 500 ms at X req/s) on fixed hardware; document every optimization and its measured delta.
3. **Kernel:** Write a fused Triton/CUDA (or JAX/Pallas) kernel not already built in Module 6 —
   e.g., fused W4A16 dequant→matmul, block-scaled FP8 GEMM, or fused SwiGLU / pairwise attention —
   that beats stock PyTorch in end-to-end step time, with `nsys` / `cudaEvent` roofline evidence.
4. **Post-Train Runtime:** Build and optimize a multi-GPU verifiable-reward RL (GRPO) pipeline
   with decoupled rollouts, fast NCCL weight sync, and FP8 inference, demonstrating ≥2×
   throughput over a naive synchronous baseline.

### Deliverable
`module-09/` — code + engineering report. This is the portfolio piece.

---

## Cross-Cutting Habits (every module)

- **Predict before you measure.** Compute the roofline / cost-model estimate first; the gap
  between prediction and measurement is where learning happens.
- **Profile before you optimize.** `nsys`/`perf`/PyTorch profiler/`ptxas -v` evidence, not vibes.
- **Reproducible benchmarks:** pin versions, record hardware (`module-00/cluster-report.md`),
  commit the run script and `results.md` per `MODULE_FORMAT.md`.

## Milestone Self-Checks

| After module | You should be able to… |
|---|---|
| 1 | Explain any slowdown in terms of the memory hierarchy; place a workload on a roofline |
| 2 | Write correct multithreaded code; predict scaling limits with Amdahl's law |
| 3 | Write tiled CUDA & fused Triton kernels; audit occupancy/registers with `ptxas -v`; read `nsys` |
| 4 | Derive & implement ring all-reduce; interpret `nccl-tests` against your cluster topology |
| 5 | Build & profile FSDP2 + `torch.compile` + FP8 + TP/CP/EP runs; quantify overlap in `nsys` |
| 5B | Shard a JAX model via `shard_map`, inspect XLA HLO fusion, and write a Pallas kernel |
| 6 | Implement Triton FlashAttention + CUDA Graphs; benchmark vLLM vs SGLang Pareto frontiers |
| 7 | Profile & optimize a multi-GPU RL post-training loop (rollout + NCCL weight sync + FSDP2) |
| 8 | Ship a fault-tolerant, containerized, async-checkpointed training job |
| 9 | Do all of the above on a problem nobody scoped for you |

## Primary References (course-wide)

1. Kirk & Hwu, *Programming Massively Parallel Processors* (4th ed.) — GPU bible.
2. HuggingFace, *The Ultra-Scale Playbook* — distributed GPU training.
3. Google DeepMind, *How to Scale Your Model* (`jax-ml.github.io/scaling-book/`) — rooflines & XLA/sharding.
4. Eijkhout, *Parallel Programming for Science and Engineering* (free) — MPI/OpenMP.
5. Stanford CS336 + GPU MODE lectures — video companions.
6. Companion theory repo: `LLM_course` (Modules 1, 4–6, 9, 11–12).
