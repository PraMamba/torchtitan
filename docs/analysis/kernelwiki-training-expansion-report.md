# KernelWiki Training Expansion Report: pytorch/torchtitan

> Generated: 2026-05-28
> Source path: `/root/torchtitan/.worktrees/source_code_analysis`
> Library type: **Training Orchestration Framework**
> Analyzed by: kernelwiki-training-library-analysis SKILL (6 dimensions)

---

## Dimension 1: Compute Kernels

### Kernel File Census

Total kernel files: **0**
- CUDA/C++: 0 files
- Triton: 0 files
- PTX: 0 files
- C++ extension entry points: 0 files

### Key Observation

Torchtitan is **exclusively an orchestration framework**. It writes zero CUDA,
Triton, or C++ kernels. All GPU compute is delegated to upstream libraries:

| Upstream Library | Import Path | Kernel Types Provided |
|-----------------|-------------|----------------------|
| PyTorch ATen/Inductor | `torch.nn`, `torch.compile` | GEMM, fused_rms_norm, SDPA/FlexAttention, fused_adam |
| torchao | `torchao.float8`, `torchao.prototype.moe_training` | Float8Linear (rowwise), MXFP8Linear, Float8GroupedExperts |
| deep_ep | `deep_ep.Buffer`, `deep_ep.HybridEPBuffer` | MoE expert-parallel token dispatch/combine (NVLink/RDMA) |
| vllm (optional, RL only) | `vllm.v1.attention.backends.flash_attn` | FlashAttention for inference in RL pipeline |

### Custom Ops (Pure Python Wrappers)

| Op Name | File | Implementation |
|---------|------|----------------|
| `torchtitan::deterministic_scatter_add` | `torchtitan/ops/scatter_add.py` | Pure Python wrapping `out.scatter_add()` with determinism flags |
| `deepep::dispatch` / `deepep::combine` | `torchtitan/distributed/deepep/deepep.py` | Thin shim delegating to `deep_ep.Buffer` |
| `hybridep::dispatch` / `hybridep::combine` | `torchtitan/distributed/deepep/hybridep.py` | Thin shim delegating to `deep_ep.HybridEPBuffer` |

### torch.compile as Kernel Fusion Engine

Torchtitan uses `torch.compile(backend="inductor")` extensively:
- Per-TransformerBlock compilation (`distributed/compile.py`)
- FlexAttention compilation (`models/common/attention.py:201`)
- Cross-entropy loss compilation (`components/loss.py:144`)
- Inductor config tuning: `_micro_pipeline_tp`, `reorder_for_peak_memory`, `reorder_for_compute_comm_overlap`

### Training-Specific Kernels Found: None

No `backward`, `dgrad`, `wgrad`, `dgelu`, `dsilu`, `fused_adam` kernel implementations exist.
These terms appear only as:
- Autograd graph metadata references (`graph_trainer/selective_activation_remat.py`)
- ATen op name strings (`aten._fused_rms_norm_backward` in `performance_passes.py`)
- PyTorch's built-in `fused=True` flag on `torch.optim.AdamW` (`components/optimizer.py`)

### Proposed kernel_types for tags.yaml

None from torchtitan directly. The library's value to KernelWiki is in
**how it composes kernels from upstream libraries**, not in kernel implementations.

---

## Dimension 2: Communication Kernels and Strategies

### Collective Operations

| Operation | API Used | Context | File |
|-----------|---------|---------|------|
| AllReduce | `funcol.all_reduce` | Loss reduction, gradient norm | `distributed/utils.py:67-71` |
| AllReduce | `dist.all_reduce` | PP gradient norm, MoE load balancing | `distributed/utils.py:547`, `components/optimizer.py:507` |
| ReduceScatter | FSDP2 implicit | Gradient sharding in backward | Via `fully_shard` in all `parallelize.py` |
| AllGather | FSDP2 implicit | Parameter gathering in forward | Via `fully_shard` in all `parallelize.py` |
| AllGather | `flex_cp_allgather` | Context Parallel K/V gather | `distributed/context_parallel.py:67` |
| AllToAll | `all_to_all_single_autograd` | EP token dispatch/combine | `models/common/token_dispatcher.py:311,435` |
| Broadcast | `dist.broadcast` | RNG seed sync | `distributed/utils.py:177` |
| Send/Recv | PipelineStage implicit | PP microbatch transfer | Via `torch.distributed.pipelining` |

### Communication-Compute Overlap

| Pattern | Mechanism | File | Evidence |
|---------|-----------|------|----------|
| Async TP (micro-pipeline) | `torch._inductor.config._micro_pipeline_tp = True` | `distributed/tensor_parallel.py:113` | Fuses AG+matmul and matmul+RS via symm_mem |
| FSDP AG/RS overlap | Extra high-priority NCCL PG with separate CUDA stream | `experiments/graph_trainer/fsdp_passes.py:82-88` | Each NCCL PG gets its own stream |
| DeepEP async combine | `_pending_combine_event` deferred sync | `distributed/deepep/deepep.py:194` | Overlaps combine with shared_experts compute |
| FSDP backward prefetch | `set_modules_to_backward_prefetch()` | `models/llama4/parallelize.py:343-350` | Explicit when EP active (implicit prefetch disabled) |
| FSDP forward prefetch | `set_modules_to_forward_prefetch()` | `models/llama4/parallelize.py:321-328` | Same EP guard |
| Graph-level AG/RS bucketing | `JointManualOverlapScheduler` | `experiments/graph_trainer/fsdp_passes.py:184-432` | Joint fwd+bwd AG/RS scheduling |

### Advanced Communication Features

- [x] Symmetric memory support: `enable_fsdp_symm_mem()` → `module.set_symm_mem_for_comm()`, requires SM90+ (`fsdp.py:28-35`)
- [x] symm_mem fused ops: `symm_mem.fused_all_gather_matmul`, `fused_matmul_reduce_scatter` (`graph_trainer/passes.py:119`)
- [ ] NCCL Device API (LSA/Multimem/GIN): Not used directly
- [ ] Copy Engine offload: Not used directly (NCCL may use internally)
- [x] NCCL Flight Recorder: `TORCH_FR_BUFFER_SIZE`, `TORCH_NCCL_DUMP_ON_TIMEOUT` (`distributed/utils.py:400-420`)
- [x] DeepEP NVLink buffers: `deep_ep.Buffer(group, num_nvl_bytes, num_rdma_bytes)` (`distributed/deepep/deepep.py:294-317`)
- [x] HybridEP GB200/NVLink72: `deep_ep.HybridEPBuffer`, `enable_custom_allgather=True` (`distributed/deepep/hybridep.py:362-413`)

### NCCL Determinism Controls

When `debug.batch_invariant=True` (`distributed/utils.py:263-291`):
- `NCCL_NVLS_ENABLE=0` (disable NVLink SHARP)
- `NCCL_ALGO=allreduce:tree` (deterministic reduction order)
- `NCCL_PROTO=Simple` (disable LL/LL128)
- `NCCL_MIN_NCHANNELS=1`, `NCCL_MAX_NCHANNELS=1`
- `NCCL_P2P_NET_DISABLE=1`

### Proposed communication tags for tags.yaml

| Tag | Category | Evidence | Description |
|-----|----------|----------|-------------|
| `fused-ag-matmul` | technique | `graph_trainer/passes.py:119` | symm_mem fused all-gather+matmul |
| `fused-matmul-rs` | technique | `graph_trainer/passes.py:119` | symm_mem fused matmul+reduce-scatter |
| `ep-token-dispatch` | technique | `token_dispatcher.py:311` | AllToAll-based MoE token routing |
| `nccl-pg-isolation` | technique | `graph_trainer/ep_process_group_pass.py` | Dedicated NCCL PG per communication type |

---

## Dimension 3: Parallelism Strategies

### Supported Parallelism Dimensions

| Dimension | Supported | Implementation | Communication Pattern |
|-----------|-----------|----------------|-----------------------|
| Data Parallel (FSDP2) | Yes | `fully_shard` with `dp_shard` mesh | AllGather (fwd) + ReduceScatter (bwd) |
| HSDP | Yes | 2D mesh `["dp_replicate", "fsdp"]` | AllReduce across replicas + FSDP within shards |
| Tensor Parallel | Yes | Config-based `ShardingConfig` or `parallelize_module` | AllReduce (no SP) or ReduceScatter/AllGather (SP) |
| Sequence Parallel | Yes (default ON) | Activations `Shard(1)` on TP axis | Folds into TP communication |
| Pipeline Parallel | Yes | `torch.distributed.pipelining` | Send/Recv per microbatch |
| Context Parallel | Yes | FlexAttention all-gather or SDPA dispatcher | AllGather or AllToAll for K/V |
| Expert Parallel | Yes | AllToAll or DeepEP/HybridEP | AllToAll token dispatch/combine |
| Loss Parallel | Yes | `torch.distributed.tensor.parallel.loss_parallel()` | Distributed cross-entropy on TP mesh |

### DeviceMesh Topology

```
World = PP x batch x CP x TP
  batch = dp_replicate x dp_shard
  fsdp = dp_shard x cp  (folded for FSDP2)
  
Dense mesh:  ["pp", "dp_replicate", "fsdp", "tp"]
Sparse mesh: ["pp", "dp_replicate", "efsdp", "ep"]
  where efsdp = dp_shard x cp x tp / ep

Constraint: dp_replicate x dp_shard x cp x tp x pp == world_size
```

Under `full_dtensor=True`: separate `dp_shard` and `cp` axes exposed.

### Pipeline Scheduling

| Schedule | Type | Stages/Rank | Bubble | Evidence |
|----------|------|------------|--------|----------|
| 1F1B | Single | 1 | ~P/M | `pipeline_parallel.py` |
| GPipe | Single | 1 | High | `pipeline_parallel.py` |
| Interleaved1F1B | Looped | 2+ | ~P/(M*V) | `pipeline_parallel.py` |
| InterleavedZeroBubble | Looped | 2+ | ~0 | `pipeline_parallel.py` |
| ZBVZeroBubble | V-shaped | 2 | ~0 | `pipeline_parallel.py` |
| DualPipeV | V-shaped | 2 | Low | `pipeline_parallel.py` |

### Token Dispatchers (EP)

| Dispatcher | EP Degree | Communication | File |
|------------|-----------|---------------|------|
| `LocalTokenDispatcher` | 1 | None (local reorder) | `token_dispatcher.py` |
| `AllToAllTokenDispatcher` | >1 | NCCL AllToAll | `token_dispatcher.py` |
| `DeepEPTokenDispatcher` | >1 | DeepEP NVLink/RDMA | `token_dispatcher.py` |
| `HybridEPTokenDispatcher` | >1 | HybridEP GB200 | `token_dispatcher.py` |

### Proposed parallelism tags for tags.yaml

| Tag | Category | Evidence |
|-----|----------|----------|
| `5d-parallelism` | technique | `parallel_dims.py` — PP+DP_REP+DP_SHARD+CP+TP composition |
| `device-mesh-topology` | technique | `parallel_dims.py` — multi-axis mesh unflatten |
| `loss-parallel` | technique | `distributed/utils.py:318-323` — distributed CE on TP mesh |
| `pipeline-v-schedule` | technique | `pipeline_parallel.py` — ZBVZeroBubble, DualPipeV |
| `hybrid-ep` | technique | `distributed/deepep/hybridep.py` — GB200 NVLink72 dispatch |

---

## Dimension 4: Memory Management

### Activation Checkpointing Modes

| Mode | Description | Config | Evidence |
|------|-------------|--------|----------|
| `selective` (default) | Per-op SAC with alternating mm save/recompute | `mode="selective"` | `distributed/activation_checkpoint.py:93-167` |
| `full` | Recompute all activations in backward | `mode="full"` | `distributed/activation_checkpoint.py:170-186` |
| `memory_budget` | Compiler-integrated AC partitioner | `mode="memory_budget"`, `memory_budget=0.5` | `distributed/activation_checkpoint.py:237-247` |
| `none` | No checkpointing | `mode="none"` | — |

SAC saves communication ops (`reduce_scatter`, `all_to_all`, DeepEP/HybridEP dispatch/combine) as `MUST_SAVE` to avoid recomputing collectives.

### Gradient Accumulation

Implicit from batch size arithmetic:
```python
gradient_accumulation_steps = global_batch_size // (local_batch_size * batch_degree)
```
FSDP2 gradients accumulate naturally in `.grad` without `no_sync()`. FSDP's automatic gradient division disabled — torchtitan scales by `global_valid_tokens` manually.

### CPU Offload

| Type | Mechanism | Evidence |
|------|-----------|----------|
| FSDP2 parameter/gradient offload | `CPUOffloadPolicy()` in `fully_shard` | `llama3/parallelize.py:177-179` |
| Graph-level activation offload | `ao::offload/reload/wait_tensor` ops | `graph_trainer/cpu_offload.py:339-484` |
| Prefetch/defer optimization | `cpu_offload_prefetch_n_layers=1`, `cpu_offload_defer_n_layers=1` | `graph_trainer/cpu_offload.py:571-654` |

### Optimizer Memory Optimization

| Technique | Description | Evidence |
|-----------|-------------|----------|
| Optimizer-in-backward | `register_post_accumulate_grad_hook` fires optimizer immediately | `components/optimizer.py:349-404` |
| BF16 optimizer states | `exp_avg` and `exp_avg_sq` in bf16 (50% savings) | `components/optimizer.py:304-342` |
| Chunked CE loss | O(B*L/N*V) instead of O(B*L*V) memory | `components/loss.py:300-336` |

### Proposed memory tags for tags.yaml

| Tag | Category | Evidence |
|-----|----------|----------|
| `per-op-sac` | technique | `activation_checkpoint.py` — op-level SAC with custom policy |
| `memory-budget-ac` | technique | `activation_checkpoint.py:237` — compiler-integrated partitioner |
| `optimizer-in-backward` | technique | `optimizer.py:349` — fuse step with backward |
| `bf16-optimizer-states` | technique | `optimizer.py:304` — 50% optimizer state savings |
| `chunked-cross-entropy` | technique | `loss.py:300` — chunked lm_head+CE |
| `activation-cpu-offload` | technique | `graph_trainer/cpu_offload.py` — graph-level with prefetch/defer |

---

## Dimension 5: Precision Management

### Precision Hierarchy

| Layer | Dtype | Purpose | Evidence |
|-------|-------|---------|----------|
| Model init | fp32 or bf16 | Base parameter dtype | `trainer.py:257` |
| FSDP mixed precision | bf16 params / fp32 reduce | Training compute / gradient reduction | `MixedPrecisionPolicy` in all `parallelize.py` |
| Float8 rowwise | E4M3 dynamic | Forward/backward GEMM acceleration | `components/quantization/float8.py` |
| MXFP8 block | E4M3 + E8M0 (1x32 blocks) | SM100+ hardware microscaling | `components/quantization/mx.py` |
| fp32 islands | fp32 | MoE gate, RoPE, VarlenAttention casts | `models/common/moe.py:236-241` |

### Float8 Recipes (via torchao)

| Recipe | Scaling | Format | Hardware | Evidence |
|--------|---------|--------|----------|----------|
| `rowwise` | Per-row dynamic amax | E4M3 | SM89+ (H100) | `float8.py:108` |
| `rowwise_with_gw_hp` | Per-row + fp32 grad_weight | E4M3 | SM89+ | `float8.py:108` |
| Emulate | Software emulation | E4M3 | Any (eager only) | `float8.py:112` |
| MoE experts | Dynamic rowwise | E4M3 grouped GEMM | SM89+ | `float8.py:168-248` |

### MXFP8 Recipes (via torchao, SM100+)

| Recipe | Rounding | Backend | Evidence |
|--------|----------|---------|----------|
| `mxfp8_rceil` (default) | RCEIL | PyTorch | `mx.py` |
| `mxfp8_cublas` | Default | cuBLAS | Documented in `mxfp8.md` |
| `mxfp8_cublas_rceil` | RCEIL | cuBLAS | Documented in `mxfp8.md` |

Key: MXFP8 uses 1x32 block size with E8M0 (pure power-of-2) scale factors. Hardware requirement: SM100+ (Blackwell).

### No Delayed Scaling / Amax History

Torchtitan uses **only dynamic scaling** (current-step per-row amax). There is no amax history buffer, no delayed scaling, no TransformerEngine-style recipe. This is a deliberate design choice for simplicity and torch.compile compatibility.

### FP8 AllGather

Configured inside torchao, not directly exposed by torchtitan. The documentation references `enable_fsdp_float8_all_gather` and `precompute_float8_dynamic_scale_for_fsdp` as torchao-level options. For the `rowwise` recipe, all distributed communication is done in high precision.

### Proposed precision tags for tags.yaml

| Tag | Category | Evidence |
|-----|----------|----------|
| `rowwise-dynamic-scaling` | technique | `float8.py` — per-row dynamic amax, no history |
| `mxfp8-block-scaling` | technique | `mx.py` — 1x32 E8M0 microscaling |
| `fp32-precision-island` | technique | `moe.py:236` — fp32 autocast for numerical stability |
| `e8m0-scale-format` | hardware_feature | `mx.py` — MXFP8 E8M0 scale dtype |

---

## Dimension 6: Profiling and Observability

### Built-in Profiling Capabilities

| Feature | Supported | Tool | Evidence |
|---------|-----------|------|----------|
| Kineto/Chrome Trace | Yes | `torch.profiler` | `tools/profiler.py:97-357` |
| Memory Snapshots | Yes | `torch.cuda.memory._snapshot()` | `tools/profiler.py:42-94` |
| OOM Auto-dump | Yes | Triggered on `torch.OutOfMemoryError` | `tools/profiler.py:231-237` |
| NCCL Flight Recorder | Yes | `TORCH_FR_BUFFER_SIZE` env var | `distributed/utils.py:400-420` |
| Structured JSONL Logging | Yes | Custom per-rank event tracing | `observability/structured_logger/` |
| Gantt/Perfetto Export | Yes | Chrome Trace JSON from JSONL | `observability/structured_logger/gantt_generator.py` |
| TensorBoard | Yes | `torch.utils.tensorboard.SummaryWriter` | `components/metrics.py:115-129` |
| WandB | Yes | `wandb.init/log` | `components/metrics.py:132-175` |
| NVTX Annotations | No | — | Not found |
| nsys/ncu Integration | No | — | No scripts or wrappers |
| CUDA Graph Trace Annotation | Yes (graph_trainer) | `torch.cuda._annotate_cuda_graph_trace` | `graph_trainer/cudagraph.py:119-154` |

### MFU / Throughput Metrics

Computed per-step in `components/metrics.py:454-540`:
- `throughput(tps)` = tokens/sec/device
- `tflops` = num_flops_per_token * tps / 1e12
- `mfu(%)` = 100 * num_flops_per_token * tps / gpu_peak_flops (suppressed when quantization active)

Hardcoded BF16 peak FLOPS for: A100 (312 TFLOPS), H100 (756-989), H200 (989), GB200/GB300 (2500), B200/B300 (2250), MI355X (2500), MI300X (1300).

### Structured Logging Spans

Key spans instrumented in the training loop:
`torch_distributed_init`, `model_parallelism_init`, `step`, `fwd_bwd`, `fetching_batch`, `optim`, `collect_dist_metrics`, `checkpoint_save`, `checkpoint_load`, `eval`, `gc_collect`

### Proposed profiling tags for tags.yaml

| Tag | Category | Evidence |
|-----|----------|----------|
| `structured-jsonl-tracing` | technique | `observability/structured_logger/` |
| `perfetto-gantt-export` | technique | `gantt_generator.py` |

---

## Synthesis: Expansion Decision Summary

### S.1 Library Classification

| Property | Value |
|----------|-------|
| Library | pytorch/torchtitan |
| GitHub URL | `pytorch/torchtitan` |
| Type | **training-orchestration** |
| Contains CUDA Kernels | **No** |
| Primary Knowledge Dimensions | Dim 3 (Parallelism), Dim 2 (Communication), Dim 5 (Precision) |
| Recommended KernelWiki Priority | **P1** (high value as orchestration reference; actual kernel content comes from TransformerEngine, NCCL, torchao) |

### S.2 tags.yaml Additions

Most training kernel_types were already added in the earlier KernelWiki expansion (Task 1). Torchtitan's analysis reveals additional **technique** tags not yet in the vocabulary:

```yaml
techniques:
  # New from torchtitan analysis
  - per-op-sac                # Per-operation selective activation checkpointing
  - memory-budget-ac          # Compiler-integrated AC memory budget partitioner
  - optimizer-in-backward     # Fuse optimizer step with backward via post-accumulate hook
  - bf16-optimizer-states     # BF16 exp_avg/exp_avg_sq for 50% optimizer state savings
  - chunked-cross-entropy     # Chunk lm_head+CE to reduce peak activation memory
  - activation-cpu-offload    # Graph-level activation offload with prefetch/defer
  - rowwise-dynamic-scaling   # Per-row dynamic amax FP8 scaling (no history)
  - mxfp8-block-scaling       # 1x32 block E8M0 microscaling (SM100+)
  - loss-parallel             # Distributed cross-entropy on TP mesh
  - device-mesh-topology      # Multi-axis DeviceMesh unflatten composition
  - pipeline-v-schedule       # V-shaped PP schedule (ZBV, DualPipeV)
  - fused-ag-matmul           # symm_mem fused all-gather + matmul
  - fused-matmul-rs           # symm_mem fused matmul + reduce-scatter
  - ep-token-dispatch         # AllToAll-based MoE token routing
  - nccl-pg-isolation         # Dedicated NCCL PG per communication type

hardware_features:
  # New from torchtitan analysis
  - e8m0-scale-format         # MXFP8 E8M0 scale dtype (pure power-of-2)
```

### S.3 Wiki Page Topics

| # | Directory | Proposed ID | Title | Source Evidence | Related Existing Pages |
|---|-----------|-------------|-------|----------------|----------------------|
| 1 | training/ | training-torchtitan-5d-parallelism | torchtitan 5D Parallelism Topology | `parallel_dims.py`, `trainer.py` | technique-comm-compute-overlap |
| 2 | training/ | training-fsdp2-ag-rs-overlap | FSDP2 AllGather/ReduceScatter Overlap | `graph_trainer/fsdp_passes.py` | technique-comm-compute-overlap |
| 3 | training/ | training-deepep-dispatch | DeepEP/HybridEP Token Dispatch | `distributed/deepep/` | technique-nccl-kernels |
| 4 | training/ | training-selective-ac | Per-Op Selective Activation Checkpointing | `distributed/activation_checkpoint.py` | — |
| 5 | training/ | training-fp8-mxfp8-recipes | Float8 and MXFP8 Training Recipes | `components/quantization/float8.py`, `mx.py` | technique-fp8-training-pipeline |
| 6 | training/ | training-optimizer-in-backward | Optimizer-in-Backward Memory Optimization | `components/optimizer.py:349` | technique-fused-optimizer |
| 7 | training/ | training-async-tp-micro-pipeline | Async Tensor Parallel via Micro-Pipeline | `distributed/tensor_parallel.py`, `graph_trainer/passes.py` | technique-comm-compute-overlap |

### S.4 Repository Mappings

Already registered in the earlier expansion:
```python
# refresh_candidate_ledger.py — REPO_SLUG_TO_FULL
"torchtitan": "pytorch/torchtitan",

# generate-pr-pages.py — repo_map
"torchtitan": "pytorch/torchtitan",
```

### S.5 Keyword Mappings for auto_tag()

```python
# KW_TO_TECH additions (keyword -> technique)
"per_op_sac": "per-op-sac",
"selective_sac": "per-op-sac",
"memory_budget": "memory-budget-ac",
"optimizer_in_backward": "optimizer-in-backward",
"post_accumulate_grad": "optimizer-in-backward",
"bf16_opt_states": "bf16-optimizer-states",
"fused_opt_states_bf16": "bf16-optimizer-states",
"chunked_ce": "chunked-cross-entropy",
"chunked_cross_entropy": "chunked-cross-entropy",
"activation_offload": "activation-cpu-offload",
"cpu_offload_activation": "activation-cpu-offload",
"rowwise_scaling": "rowwise-dynamic-scaling",
"dynamic_scaling": "rowwise-dynamic-scaling",
"mxfp8": "mxfp8-block-scaling",
"block_scaling": "mxfp8-block-scaling",
"loss_parallel": "loss-parallel",
"device_mesh": "device-mesh-topology",
"zbv": "pipeline-v-schedule",
"dualpipe": "pipeline-v-schedule",
"fused_all_gather_matmul": "fused-ag-matmul",
"fused_matmul_reduce_scatter": "fused-matmul-rs",
"token_dispatch": "ep-token-dispatch",
"pg_isolation": "nccl-pg-isolation",
```

### S.6 Candidate Ledger Keywords

Already created at `candidates/torchtitan.yaml` with keywords:
blackwell, sm100, fp8, float8, fsdp2, tensor-parallel, pipeline-parallel,
context-parallel, activation-checkpoint, zero-bubble, kernel, nccl, compile

Additional keywords discovered from this analysis:
```yaml
keywords_used:
  # Add to existing list
  - mxfp8
  - deepep
  - hybrid-ep
  - device-mesh
  - async-tp
  - optimizer-in-backward
  - cpu-offload
  - loss-parallel
  - sequence-parallel
  - expert-parallel
```

### S.7 Inclusion Policy Lane

Already created as `training-framework` in `data/inclusion-policy.yaml`. The lane is adequate for torchtitan PRs — it captures kernel-relevant changes (`.cu`, `.cuh`, `csrc/**`, `fused_*.py`) and skips pure docs/tests/CI.

For torchtitan specifically, additional title keywords would help:
```yaml
  - title_contains_any:
      # Add to existing training-framework list
      - "compile"
      - "fsdp"
      - "parallel"
      - "pipeline"
      - "context-parallel"
      - "mxfp8"
      - "float8"
      - "deepep"
      - "checkpoint"
      - "optimizer"
```

### S.8 Schema Extensions

The `scope` field already added to all wiki-* schemas is sufficient. No additional schema changes needed from torchtitan analysis.

### S.9 Hardware Features Relevant to Training

| Feature | Inference | Training | Impact on torchtitan |
|---------|-----------|----------|---------------------|
| NVLink 5 (1.8 TB/s) | Partial | **Core** | FSDP2 AG/RS bandwidth, async TP P2P |
| NVSwitch 4 | Partial | **Core** | 72-GPU NVLink domain for large-scale training |
| NVLink-SHARP | No | **Core** | In-switch reduction (disabled by default for determinism) |
| Symmetric Memory | Partial | **Core** | `enable_fsdp_symm_mem` for low-latency collectives |
| Copy Engine | Partial | **Core** | Zero-SM data transfer (via NCCL internally) |
| SM100 MXFP8 | Yes | **Core** | Hardware microscaling, `MXFP8Linear` requires SM100+ |
| tcgen05 MMA | Yes | Yes | FP8/MXFP8 GEMM via ATen/torchao |
| E8M0 scale format | No | SM100+ | MXFP8 block scale dtype |

### S.10 Dependencies to Also Track

| Slug | GitHub URL | Justification |
|------|-----------|---------------|
| `torchao` | `pytorch/ao` | Float8/MXFP8 quantized linear — torchtitan's primary kernel provider for precision management |
| `transformer-engine` | `NVIDIA/TransformerEngine` | Already registered; alternative FP8 path not used by torchtitan but used by competing frameworks |
| `nccl` | `NVIDIA/nccl` | Already registered; all collective communication backends |
| `deep-ep` | `deepseek-ai/DeepEP` | MoE expert parallel dispatch — provides the actual NVLink/RDMA kernels |
| `megatron-lm` | `NVIDIA/Megatron-LM` | Already registered; fused kernels (FusedLayerNorm, FusedAdam) that torchtitan achieves via torch.compile |
| `apex` | `NVIDIA/apex` | Already registered; FusedAdam that torchtitan replaces with `torch.optim.AdamW(fused=True)` |

**New repositories to add:**

```python
# refresh_candidate_ledger.py — REPO_SLUG_TO_FULL
"torchao": "pytorch/ao",
"deep-ep": "deepseek-ai/DeepEP",

# generate-pr-pages.py — repo_map
"torchao": "pytorch/ao",
"deep-ep": "deepseek-ai/DeepEP",
```

---

## Key Findings Summary

1. **Zero kernels**: torchtitan is pure Python orchestration. Its KernelWiki value is in **how it composes** upstream kernels, not in kernel implementations.

2. **5D parallelism**: The most sophisticated parallelism composition in the training ecosystem (PP + DP_REP + DP_SHARD + CP + TP + EP), all managed through DeviceMesh.

3. **Communication-compute overlap**: Three mechanisms — async TP (micro-pipeline + symm_mem), FSDP AG/RS (extra NCCL PG), DeepEP async combine. All are orchestration-level, not kernel-level.

4. **Precision management**: Dynamic rowwise FP8 (no amax history) via torchao, plus MXFP8 for SM100+. Deliberately avoids TransformerEngine in favor of torch.compile-friendly torchao.

5. **Memory optimization**: Per-op SAC with communication op awareness, optimizer-in-backward, BF16 optimizer states, chunked CE loss, graph-level activation CPU offload.

6. **Observability**: Rich structured JSONL logging with Perfetto export, but no NVTX or nsys integration.

7. **Two new repos to track**: `pytorch/ao` (torchao) and `deepseek-ai/DeepEP` — these are the actual kernel providers that torchtitan depends on.
