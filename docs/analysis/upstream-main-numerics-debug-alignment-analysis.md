# Upstream Main Numerics Debug and Precision Alignment Analysis

Generated: 2026-06-02

Repository: `/root/torchtitan/.worktrees/source_code_analysis`

Analyzed upstream ref: `upstream/main`

Upstream commit:

```text
8e64b62e02aa8abd35d536ed494be729cc58a8af 2026-06-01T14:19:37-07:00 [graph_trainer] Skip tests broken by upstream PyTorch nightly regressions (#3432)
```

## Scope

This report analyzes how `upstream/main` implements features and debug workflows that help align training precision and numerical behavior, and how the current source tree exposes modules, scripts, tests, and documentation for that work.

Because no single feature name was specified, the analysis treats the target feature area as:

- deterministic precision alignment;
- loss and gradient norm comparison;
- seed checkpoint based cross-parallelism alignment;
- validation loss and metric correctness;
- fake/local communication debug modes;
- graph-trainer numerics guardrails;
- per-op activation/numerics tracing.

The requested four subagents were used and all completed before this synthesis:

| Subagent | Focus | Status |
| --- | --- | --- |
| Explore | `gh` CLI and `upstream/main` PR/commit history | Completed |
| architect | Source architecture and data flow | Completed |
| code-reviewer | Risks, blind spots, missing verification | Completed |
| analyst | Inventory of modules/scripts/workflows | Completed |

## Executive Summary

`upstream/main` has built a practical numerics alignment stack around deterministic training runs, seed checkpoints, TensorBoard scalar extraction, and `scripts/loss_compare.py`. The strongest upstream-supported flow is:

```text
seed checkpoint
  -> deterministic training run
  -> TensorBoard scalar extraction
  -> exact loss comparison
  -> inspect grad_norm, structured logs, validation, or per-op traces if mismatch
```

The core implementation is spread across:

- `scripts/loss_compare.py` for automated run orchestration and loss comparison.
- `torchtitan/config/configs.py` for `DebugConfig` and `CommConfig`.
- `torchtitan/distributed/utils.py` for deterministic flags, seeds, and grad norm helpers.
- `torchtitan/trainer.py` for the train loop, loss normalization, optimizer step, checkpoint, validation, and metrics logging.
- `torchtitan/components/metrics.py` for TensorBoard/W&B metric emission, including `loss_metrics/global_avg_loss` and `grad_norm`.
- `torchtitan/components/checkpoint.py` plus seed checkpoint creation in `torchtitan/train.py`.
- `torchtitan/components/validate.py` for in-loop validation loss.
- `agent_tooling/numerics_debugging/` for per-op activation/numerics diff tooling.
- graph-trainer numerics tests under `torchtitan/experiments/graph_trainer/tests/`.

The biggest caveats are:

- `loss_compare.py` currently compares only `loss_metrics/global_avg_loss`; it does not extract or assert `grad_norm`, even though `grad_norm` is logged by `MetricsProcessor`.
- `loss_compare.py` clears stale TensorBoard folders but not stale checkpoint folders, so a default `outputs/checkpoints/step-N` can cause seed-checkpoint based comparisons to load an older checkpoint.
- `local_tensor` is documented as numerically equivalent simulation, but `torchtitan/train.py` currently returns before trainer construction and training in `comm.mode == "local_tensor"`.
- Per-op numerics tooling exists, but it is agent/tooling oriented and not wired as a native trainer/profiler CLI flag.
- Current graph-trainer numerics coverage is partially degraded because PR #3432 skips tests broken by upstream PyTorch nightly regressions.

## Methodology

The upstream analysis used `gh` CLI and local Git history. The source analysis used `rg`, `git grep`, `nl`, and direct file inspection. No source files were modified during subagent analysis.

Representative commands:

```bash
git status --short --branch
git remote -v
git fetch upstream main --prune
git rev-parse upstream/main
git log -1 --date=iso-strict --format='%H %ad %s' upstream/main

gh repo view --json nameWithOwner,defaultBranchRef,url
gh search prs --repo pytorch/torchtitan --state closed --merged "loss_compare" --json number,title,url,closedAt,author --limit 30
gh search prs --repo pytorch/torchtitan --state closed --merged "deterministic debug seed" --json number,title,url,closedAt,author --limit 30
gh search prs --repo pytorch/torchtitan --state closed --merged "numerics validation" --json number,title,url,closedAt,author --limit 30
gh search prs --repo pytorch/torchtitan --state closed --merged "fake_backend local_tensor COMM_MODE" --json number,title,url,closedAt,author --limit 30
gh pr view <PR> --repo pytorch/torchtitan --json number,title,url,mergedAt,mergeCommit,files,body

git grep -n -E "deterministic|deterministic_warn_only|loss_compare|grad_norm|fake_backend|local_tensor|COMM_MODE|seed|numerics|validate|validation|precision" upstream/main -- torchtitan scripts tests docs .github
git log upstream/main --date=short --format='%h %ad %s' -- scripts/loss_compare.py docs/debugging.md torchtitan/train.py tests/unit_tests/test_set_determinism.py
git log upstream/main --date=short --format='%h %ad %s' -- torchtitan/components/metrics.py docs/metrics.md torchtitan/components/checkpoint.py docs/checkpoint.md tests/unit_tests/test_checkpoint.py
git log upstream/main --date=short --format='%h %ad %s' -- agent_tooling/numerics_debugging .claude/skills/numerics_debugging
```

The local `gh` version did not accept `gh search prs --state merged` or `--json mergedAt` for search output, so the command was corrected to `--state closed --merged` and PR details were fetched with `gh pr view`.

## Upstream Feature Evolution

### Loss Comparison as the Central Alignment Tool

Upstream introduced and evolved `scripts/loss_compare.py` into the primary automation for precision alignment.

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #2029 / `c8ebd7a4` | Added `scripts/loss_compare.py` | Provides a standard way to compare commits/configs with deterministic options and seed checkpoints. |
| PR #2063 / `c70310c5` | Added import/export golden loss files and CI wiring | Enables expected-loss baselines and CI regression checks. |
| PR #2519 / `e51e914d` | Extracts TensorBoard scalar `loss_metrics/global_avg_loss` | Avoids stdout/log precision truncation and improves exact comparisons. |

Current `scripts/loss_compare.py` declares:

- fixed deterministic options at `scripts/loss_compare.py:80`;
- TensorBoard tag `loss_metrics/global_avg_loss` at `scripts/loss_compare.py:77`;
- seed checkpoint support by default in the script documentation at `scripts/loss_compare.py:9`;
- exact comparison through `--assert-equal` described at `scripts/loss_compare.py:18`.

Current CI also uses loss comparison to check feature parity, including FSDP/HSDP and golden parity paths in `.github/workflows/integration_test_8gpu_features.yaml`.

### Determinism and Debug Config Hardening

Upstream hardened deterministic controls through debug config and distributed utilities.

Important upstream PRs:

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #1807 / `e61f2cce` | Expanded debug/deterministic config and docs | Establishes user-facing knobs for reproducibility. |
| PR #1983 / `bb308da6` | Fixed single-GPU `set_determinism` | Makes small deterministic repros usable. |
| PR #2380 / `e347b1e5` | Default activation checkpoint `preserve_rng_state=True` | Keeps checkpointed and non-checkpointed paths comparable when RNG is involved. |
| PR #2578 / `24660921` | Added `--debug.detect_anomaly` | Adds stack-trace oriented autograd anomaly debugging, with DTensor-safe `check_nan=False`. |

The key local implementation is `set_determinism()` in `torchtitan/distributed/utils.py:105`. It:

- enables deterministic algorithms;
- respects `debug.deterministic_warn_only`;
- sets CuDNN deterministic flags;
- disables CuDNN benchmark;
- sets `CUBLAS_WORKSPACE_CONFIG`;
- recompiles FlexAttention without max-autotune;
- seeds single-process jobs;
- uses DTensor RNG tracking for distributed cases;
- supports mesh-aware distinct seeds, especially for pipeline stages.

The main config knobs are in `DebugConfig` at `torchtitan/config/configs.py:364`:

- `seed`;
- `deterministic`;
- `deterministic_warn_only`;
- `moe_force_load_balance`;
- `detect_anomaly`;
- `batch_invariant`;
- `print_config`;
- `save_config_file`;
- structured logging controls.

### Fake Backend and Local Tensor Debug Modes

Upstream added fake/local communication modes for setup and debugging.

| PR / Commit | Capability | Intended use |
| --- | --- | --- |
| PR #2057 / `d0393b37` | Replaced `dry_run.py` with `comm.mode=fake_backend` and `local_tensor` | Config and simulated distributed debugging. |
| PR #2162 / `7e4ab859` | Documented `COMM_MODE` in docs and `run_train.sh` | Makes shell entrypoint friendly for dry runs. |

`CommConfig` defines:

- `default`;
- `fake_backend`;
- `local_tensor`;
- `torchcomms`.

The config doc says `local_tensor` should simulate computation rank-by-rank and that "the numerics should be the same" (`torchtitan/config/configs.py:353`).

However, current `torchtitan/train.py:43` returns early for `config.comm.mode == "local_tensor"`:

```text
Local tensor mode enabled - skipping training execution
```

So `local_tensor` should not currently be treated as a numerics proof path. It is a debug/setup mode until LocalTensor supports the missing initialization and `foreach_allgather` paths noted in the TODO.

### Seed Checkpoints for Cross-Parallelism Alignment

Seed checkpoints are a core mechanism for comparing different sharding and parallelism layouts.

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #1800 / `eb13ba22` | Added `checkpoint.load_only` | Allows loading initial model state without resuming full training state. |

`torchtitan/train.py:53` supports `--checkpoint.create_seed_checkpoint`, requiring world size 1 and checkpointing enabled. This creates a rank-unsharded initial checkpoint at step 0, which can later be loaded into different parallelism configurations.

This matters because deterministic flags alone do not guarantee identical initialization across different mesh layouts, shard layouts, or model construction paths. The robust cross-parallelism alignment sequence is:

1. Create a seed checkpoint on `NGPU=1`.
2. Run baseline and comparison jobs with `--checkpoint.enable --checkpoint.load_only`.
3. Keep `--debug.seed=42 --debug.deterministic`.
4. Compare TensorBoard metrics.

### Metrics, Loss Normalization, and Validation Fixes

Metrics and validation work reduced false drift and made alignment output more useful.

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #1339 / `a85e2a53` | Logs `grad_norm` | Adds a gradient-side signal beyond loss. |
| PR #1395 / `53f66422` | Validator reuses metrics processor | Aligns validation logging with training metrics infrastructure. |
| PR #2166 / `b786a3d9` | Validation can log extra metrics | Makes validation more inspectable. |
| PR #1758 / `24e91056` | Fixed validation loss scaling under gradient accumulation | Prevents validation drift caused by scaling semantics. |
| PR #2206 / `0cb74355` | Uses global valid-token normalization for training loss | Prevents rank/microbatch token imbalance from changing loss meaning. |
| PR #3176 / `b2cd149f` | Added structured logging spans/scalars | Helps localize when divergence begins. |

`MetricsProcessor.log()` emits:

- `loss_metrics/global_avg_loss`;
- `loss_metrics/global_max_loss`;
- `grad_norm`;
- throughput;
- FLOPs;
- timing;
- memory.

See `torchtitan/components/metrics.py:454` and metric construction at `torchtitan/components/metrics.py:500`.

The current alignment weakness is not metric availability. The weakness is that `scripts/loss_compare.py` only extracts one scalar tag:

```text
TB_LOSS_TAG = "loss_metrics/global_avg_loss"
```

at `scripts/loss_compare.py:77`.

### Graph Trainer Numerics Guardrails

Upstream graph trainer work separates tolerance-based numerics checks from bitwise deterministic checks.

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #2457 / `c8d2d718` | Unified graph trainer and added `test_numerics.py` | Uses `loss_compare.py` for eager vs graph-trainer comparisons. |
| PR #2799 / `6c675c81` | Added `test_bitwise_deterministic.py` | Hashes loss, model weights, and gradients. |
| PR #2903 / `4b45999f` | Added FlexAttention bitwise tests and disabled max-autotune | Improves reproducibility for attention paths. |
| PR #3174 / `2b935fa3` | Expanded bitwise tests to Qwen3 MoE | Extends guardrails to MoE. |
| PR #3432 / `8e64b62e` | Skipped tests broken by upstream PyTorch nightly regressions | Current graph-trainer coverage is partially degraded. |

The important design lesson is that upstream does not use a single kind of numeric proof:

- exact loss comparison for semantics-preserving runs;
- bitwise hashing for model/gradient/loss state when it should be identical;
- tolerant comparisons when compiler/parallelization order can legitimately change floating point reduction order.

### Per-Op Numerics Debugging

PR #3323 / `19c567f7` added per-op numerics debugging under:

- `agent_tooling/numerics_debugging/activation_tracer.py`;
- `agent_tooling/numerics_debugging/compare_numerics.py`;
- `.claude/skills/numerics_debugging`.

This tooling can capture op-level activation stats and compare two traces into an HTML report. It uses information such as:

- op keys;
- shape;
- module FQN;
- source location;
- DebugMode norm hashes;
- input hashes;
- exact/fuzzy/manual matching.

The caveat is that current `upstream/main` does not expose a native `Profiler.Config.dump_numerics` or stable CLI flag. The tooling appears intended for agent-driven temporary wiring: patch trainer/profiler, capture logs, compare, then revert. It is valuable for root-cause analysis but not yet a polished user-facing feature.

## Current Source Architecture

### Launch and Config Flow

Primary files:

- `run_train.sh`;
- `torchtitan/train.py`;
- `torchtitan/config/manager.py`;
- `torchtitan/config/configurable.py`;
- `torchtitan/config/configs.py`.

Flow:

1. `run_train.sh` reads `NGPU`, `MODULE`, `CONFIG`, and optional `COMM_MODE`.
2. It launches `torchrun` or a debug communication mode.
3. `torchtitan/train.py` initializes logging and parses config.
4. `ConfigManager` imports the selected model/experiment registry.
5. CLI overrides apply on top of registry/default TOML values.
6. `config.build()` constructs `Trainer` through the configurable system.

For precision alignment, the important point is that all user-facing knobs can be overridden through CLI:

```bash
--debug.seed=42
--debug.deterministic
--metrics.enable_tensorboard
--metrics.log_freq=1
--checkpoint.enable
--checkpoint.load_only
--parallelism.tensor_parallel_degree=...
--parallelism.pipeline_parallel_degree=...
--training.dtype=...
```

### Trainer Flow

Primary file:

- `torchtitan/trainer.py`.

The trainer initializes:

- device and distributed state;
- `ParallelDims`;
- determinism;
- tokenizer and dataloader;
- model and loss;
- metrics processor;
- model parallelization;
- optimizer and scheduler;
- checkpointer;
- validator.

At each training step, it:

1. loads microbatches;
2. counts valid tokens;
3. runs forward/backward;
4. aggregates and normalizes loss;
5. computes or clips global grad norm;
6. steps optimizer and LR scheduler;
7. logs metrics;
8. saves checkpoints;
9. optionally validates.

For alignment, the critical scalar is `global_avg_loss`, normalized by global valid token count, not just local rank loss.

### Distributed and Determinism Flow

Primary files:

- `torchtitan/distributed/parallel_dims.py`;
- `torchtitan/distributed/utils.py`;
- `torchtitan/distributed/tensor_parallel.py`;
- `torchtitan/distributed/context_parallel.py`;
- `torchtitan/distributed/pipeline_parallel.py`;
- `torchtitan/distributed/expert_parallel.py`.

`ParallelDims` validates that the configured parallelism product matches world size and builds named meshes for:

- data parallel replicate;
- data parallel shard;
- tensor parallel;
- pipeline parallel;
- context parallel;
- expert parallel.

Precision alignment constraints:

- never assume a 1D mesh;
- seed behavior must be mesh-aware;
- different pipeline stages often need distinct seeds;
- FSDP, TP, CP, PP, EP can change reduction order and visible scalar precision;
- seed checkpoints are needed when comparing across different sharding layouts.

### Model Parallelization and Mixed Precision

Reference path:

- `torchtitan/models/llama3/parallelize.py`.

The general order is:

1. context/tensor parallelism;
2. activation checkpointing;
3. `torch.compile`;
4. FSDP;
5. pipeline scheduling.

Mixed precision is propagated from training config into FSDP `MixedPrecisionPolicy` for parameter and reduction dtype. A feature affecting precision should audit all model-specific `parallelize.py` implementations, not only Llama:

- llama3;
- llama4;
- qwen3;
- deepseek_v3;
- gpt_oss;
- flux;
- any additional model variants present in the worktree.

### Metrics and TensorBoard

Primary files:

- `torchtitan/components/metrics.py`;
- `docs/metrics.md`.

`MetricsProcessor` logs both loss and gradient norm. TensorBoard is better than stdout for exact comparison because stdout displays limited significant digits.

Available useful tags include:

- `loss_metrics/global_avg_loss`;
- `loss_metrics/global_max_loss`;
- `grad_norm`;
- validation loss tags from `Validator`;
- timing and memory tags.

Current `loss_compare.py` only reads `loss_metrics/global_avg_loss`, so developers doing serious precision alignment should manually inspect or extend comparison to include `grad_norm`.

### Checkpointing and Seed Initialization

Primary files:

- `torchtitan/components/checkpoint.py`;
- `torchtitan/train.py`;
- `docs/checkpoint.md`;
- `scripts/checkpoint_conversion/`.

Checkpointing supports:

- DCP save/load;
- async checkpointing;
- HF conversion;
- model-only export;
- `create_seed_checkpoint`;
- `load_only`;
- `export_dtype`.

Seed checkpoints are central for comparing different parallelism layouts. However, `loss_compare.py` currently appends:

```text
--checkpoint.enable --checkpoint.export_dtype=bfloat16 --checkpoint.load_only
```

when seed checkpointing is enabled (`scripts/loss_compare.py:341`). This means a default seed-checkpoint comparison can start from downcast exported weights. For fp32-sensitive alignment, this should be configurable.

### Validation

Primary files:

- `torchtitan/components/validate.py`;
- `docs/evaluation.md`;
- `tests/integration_tests/features.py`.

The validator reuses trainer parallelism and loss context and logs validation loss. It supports DP/CP/PP-related data handling. It is useful for convergence and post-step behavior, but it should not replace deterministic loss/grad checks for a non-computation refactor.

Known architectural risk: validation data processing duplicates some trainer data-prep logic, and the code has a TODO noting drift risk. Any feature that changes data handling, token masking, or loss normalization should inspect both trainer and validator paths.

### Per-Op Numerics Tooling

Primary files:

- `agent_tooling/numerics_debugging/activation_tracer.py`;
- `agent_tooling/numerics_debugging/compare_numerics.py`.

This is the most direct tool for narrowing "first divergent op" problems. It is not yet integrated as a normal trainer flag, so it should be treated as a diagnostic workflow rather than a ready production feature.

Potential workflow:

1. Temporarily wire the activation tracer around the model forward/backward path.
2. Capture baseline op stats.
3. Capture comparison op stats.
4. Run `compare_numerics.py`.
5. Inspect the generated HTML around the first mismatched op.
6. Revert temporary wiring.

## Existing Module and Script Inventory

| Category | Paths | What it provides |
| --- | --- | --- |
| Launch/debug config | `run_train.sh`, `torchtitan/config/configs.py`, `docs/debugging.md` | `COMM_MODE`, debug config, print/save config, fake/local modes. |
| Determinism | `torchtitan/distributed/utils.py`, `tests/unit_tests/test_set_determinism.py` | Deterministic PyTorch flags, seeding, DTensor RNG behavior, tests. |
| Batch-invariant precision | `torchtitan/distributed/utils.py`, `torchtitan/models/common/attention.py`, `torchtitan/experiments/rl/README.md` | RL-oriented batch-invariant mode; not accepted by standard pretraining trainer. |
| Loss and grad norm | `torchtitan/trainer.py`, `torchtitan/distributed/utils.py`, `torchtitan/components/metrics.py` | Loss aggregation, valid-token normalization, grad norm clipping/logging. |
| Loss comparison | `scripts/loss_compare.py` | Deterministic run orchestration, seed checkpoint creation/load, TensorBoard loss extraction, exact assertion. |
| Validation | `torchtitan/components/validate.py`, `docs/evaluation.md`, `tests/integration_tests/features.py` | In-loop validation loss under parallelism. |
| Metrics dashboards | `torchtitan/components/metrics.py`, `docs/metrics.md` | TensorBoard and W&B scalar logging. |
| Structured tracing | `torchtitan/observability/structured_logger/structured_logging.py`, `torchtitan/observability/structured_logger/gantt_generator.py` | Per-rank spans/scalars and trace visualization. |
| Profiling | `torchtitan/tools/profiler.py`, `docs/debugging.md`, `tests/unit_tests/test_profiler.py` | Kineto traces, memory snapshots, OOM snapshots. |
| Per-op numerics | `agent_tooling/numerics_debugging/activation_tracer.py`, `agent_tooling/numerics_debugging/compare_numerics.py` | Activation stats and HTML diff. |
| Checkpoint conversion | `scripts/checkpoint_conversion/convert_from_hf.py`, `scripts/checkpoint_conversion/convert_to_hf.py`, numerical test scripts | HF/DCP conversion and conversion numerics checks. |
| Test utilities | `tests/utils.py`, `tests/unit_tests/test_loss.py`, `tests/unit_tests/test_loss_dtensor.py`, graph-trainer tests | Hashing helpers, loss parity, DTensor loss parity, graph-trainer bitwise checks. |
| Convergence guidance | `docs/converging.md`, `.codex/skills/validate-numerics/SKILL.md` | Exact-vs-convergence expectations and reporting pattern. |

## Recommended Precision Alignment Workflow

### 1. Cheap Config Validation

Use this before consuming GPU time:

```bash
python -m torchtitan.config.manager --module llama3 --config llama3_debugmodel --help
NGPU=32 COMM_MODE=fake_backend ./run_train.sh --training.steps=1
```

`fake_backend` is appropriate for config and initialization checks. It is not a numerical proof.

### 2. Seed Checkpoint Creation

For cross-parallelism comparisons, create the seed checkpoint on one rank:

```bash
NGPU=1 MODULE=llama3 CONFIG=llama3_debugmodel ./run_train.sh \
  --checkpoint.create_seed_checkpoint \
  --checkpoint.enable \
  --debug.seed=42 \
  --debug.deterministic \
  --metrics.enable_tensorboard \
  --metrics.log_freq=1
```

Use a clean dump folder to avoid loading stale checkpoints.

### 3. Deterministic Baseline and Comparison Runs

For a non-computation feature or refactor, require exact equality:

```bash
python scripts/loss_compare.py . . \
  --baseline-module=llama3 \
  --baseline-config=llama3_debugmodel \
  --test-module=llama3 \
  --test-config=llama3_debugmodel \
  --baseline-options='--parallelism.tensor_parallel_degree=1' \
  --test-options='--parallelism.tensor_parallel_degree=2' \
  --steps=20 \
  --assert-equal \
  --output-folder=outputs/loss_compare_tp
```

Use the same seed, deterministic mode, data setup, and local/global batch semantics.

### 4. Compare Both Loss and Grad Norm

The current script asserts only loss. For a rigorous manual check, inspect TensorBoard for:

```text
loss_metrics/global_avg_loss
loss_metrics/global_max_loss
grad_norm
```

For non-computation changes, both loss and grad norm should be bitwise identical under deterministic settings.

### 5. If Loss Diverges, Narrow the Fault

Recommended narrowing order:

1. Confirm same checkpoint, same dump folder isolation, same seed, same deterministic mode.
2. Run focused unit tests:
   - `tests/unit_tests/test_loss.py`;
   - `tests/unit_tests/test_loss_dtensor.py`;
   - `tests/unit_tests/test_set_determinism.py`;
   - relevant config/checkpoint tests.
3. Compare `global_avg_loss`, `global_max_loss`, and `grad_norm`.
4. Enable structured logging to locate the phase where divergence begins.
5. Use per-op numerics tooling if scalar-level metrics are not enough.
6. For checkpoint/interop issues, run HF/DCP conversion numerical tests.

### 6. For Computation Changes, Check Convergence

For changes that legitimately alter computation, exact equality may be impossible or irrelevant. Use convergence validation:

```bash
torchrun --nproc_per_node=<N> -m torchtitan.train \
  --module <model> \
  --config <config> \
  --training.steps=1000 \
  --training.dataset=c4 \
  --metrics.log_freq=10 \
  --debug.seed=42
```

Report:

- final loss;
- min loss;
- loss trend;
- grad norm trend;
- dataset/config/parallelism;
- any known tolerance justification.

## Code Review Findings and Risks

### High: `loss_compare.py` Can Load a Stale Checkpoint

Evidence:

- The script clears stale TensorBoard data in `run_training()` at `scripts/loss_compare.py:541`.
- It does not clear stale checkpoints under the same dump folder.
- With seed checkpoint enabled, training commands include `--checkpoint.load_only` at `scripts/loss_compare.py:341`.
- Checkpoint loading chooses the latest available step in `torchtitan/components/checkpoint.py`.

Risk:

If `outputs/checkpoints/step-N` exists from a prior run, a comparison intended to load a freshly created seed checkpoint can load the old latest checkpoint. That invalidates the comparison without necessarily failing fast.

Recommended fix:

- Create a unique checkpoint dump folder per comparison run; or
- clear checkpoint directories created by the script; or
- force `--checkpoint.load_step=0` when using seed checkpoints; and
- add tests for stale checkpoint isolation.

### High: `local_tensor` Documentation and Runtime Behavior Diverge

Evidence:

- `CommConfig` says `local_tensor` should simulate distributed computation and preserve numerics at `torchtitan/config/configs.py:353`.
- `torchtitan/train.py:47` returns before trainer construction/training for `local_tensor`.

Risk:

Users may treat `COMM_MODE=local_tensor` as a numerics validation run even though no training/checkpointing path executed.

Recommended fix:

- Either implement minimal training/checkpoint support for `local_tensor`; or
- update docs, config text, and runtime logs to make clear that it is not a numerics proof path today.

### High: `loss_compare.py` Does Not Compare `grad_norm`

Evidence:

- `TB_LOSS_TAG` is hard-coded to `loss_metrics/global_avg_loss` at `scripts/loss_compare.py:77`.
- `assert_losses_equal()` compares only loss dictionaries at `scripts/loss_compare.py:703`.
- `MetricsProcessor.log()` emits `grad_norm` at `torchtitan/components/metrics.py:500`.

Risk:

Optimizer, clipping, gradient reduction, or backward-path regressions can pass if sampled losses match but gradient norm diverges.

Recommended fix:

- Generalize TensorBoard extraction to multiple scalar tags.
- Assert both `loss_metrics/global_avg_loss` and `grad_norm` for exact mode.
- Optionally include `loss_metrics/global_max_loss` to catch local/rank imbalance.

### Medium: Seed Checkpoint Export Defaults to `bfloat16`

Evidence:

- `build_training_command()` appends `--checkpoint.export_dtype=bfloat16` when seed checkpointing is enabled at `scripts/loss_compare.py:341`.

Risk:

fp32-sensitive initialization comparisons may start from already-rounded weights, masking initialization differences or introducing unintended precision changes.

Recommended fix:

- Make seed checkpoint export dtype configurable.
- Default to fp32 for exact numerics comparisons unless a bf16-specific comparison is requested.

### Medium: TensorBoard Scalars Are Not a Bitwise Tensor-State Proof

Evidence:

- The script describes full-precision loss extraction at `scripts/loss_compare.py:146`.
- Metrics are emitted as Python floats through TensorBoard scalar logging.

Risk:

TensorBoard is better than stdout, but it does not prove full model/gradient tensor equality.

Recommended mitigation:

- For exact semantic-preserving graph/compiler/distributed changes, pair scalar comparison with hash-based model/gradient checks where feasible.

### Medium: Rank-0 Hashing Can Miss Distributed Divergence

Evidence:

- `tests/utils.py` hash helpers focus on rank 0 and local DTensor shards.

Risk:

Divergence on non-rank-0 shards, placements, or partial reductions may be invisible.

Recommended fix:

- Hash all ranks.
- Include DTensor placements or materialized global values when feasible.

### Medium: Graph-Trainer Numerics Coverage Is Currently Degraded

Evidence:

- `upstream/main` commit `8e64b62e` skips tests broken by upstream PyTorch nightly regressions.

Risk:

A green graph-trainer CI run currently does not prove all numerics paths.

Recommended mitigation:

- Track skipped tests in any analysis or PR validation.
- Restore coverage once upstream PyTorch regressions are fixed.

## Feature Implementation Opportunities

If the goal is to implement or improve a feature for precision alignment/debugging, the highest-impact roadmap is:

### 1. Multi-Scalar `loss_compare.py`

Add a generic scalar extraction layer:

```text
--compare-tags loss_metrics/global_avg_loss,loss_metrics/global_max_loss,grad_norm
```

Default exact mode should include:

- `loss_metrics/global_avg_loss`;
- `grad_norm`.

Optional strict mode should include:

- `loss_metrics/global_max_loss`;
- validation loss;
- selected memory/timing tags only for diagnostics, not equality.

### 2. Checkpoint Isolation for Seed Comparisons

Make seed checkpoint runs deterministic and isolated:

- unique dump folder per comparison;
- explicit `--checkpoint.load_step=0`;
- no implicit load from stale latest checkpoint;
- clear or namespace checkpoint directories created by the script;
- test stale folder behavior.

### 3. Honest `local_tensor` Semantics

Pick one direction:

- implement a real local tensor numerics run path; or
- remove "numerics should be the same" claims from user-facing docs/config and make runtime output explicit that training is skipped.

### 4. Native Per-Op Numerics Dump Flag

Promote `agent_tooling/numerics_debugging` from temporary patch workflow into a controlled debug feature:

```text
--debug.dump_numerics
--debug.dump_numerics_folder=...
--debug.dump_numerics_steps=...
```

Implementation should avoid impacting normal training and should make cleanup unnecessary.

### 5. Stronger Distributed Hash Tests

Extend graph-trainer bitwise tests and `tests/utils.py` to:

- hash all ranks;
- include placements;
- distinguish model, grad, optimizer, and loss hashes;
- report first divergent step.

## Practical Conclusions

`upstream/main` already has a coherent precision alignment philosophy:

- use deterministic mode for reproducibility;
- use seed checkpoints for cross-parallelism initialization alignment;
- use TensorBoard scalar extraction instead of stdout;
- compare exact loss for non-computation changes;
- use convergence validation for computation changes;
- use structured/per-op tooling when scalar metrics are not enough.

The implementation is usable today, but the current proof is narrower than the documentation-level expectation. A rigorous precision-alignment workflow should not stop at `loss_compare.py --assert-equal` unless the feature only affects forward loss and the checkpoint folder is known clean. For distributed, optimizer, gradient, graph, or checkpoint changes, the workflow should include `grad_norm`, checkpoint isolation, and where feasible rank-aware tensor hashing or per-op traces.

