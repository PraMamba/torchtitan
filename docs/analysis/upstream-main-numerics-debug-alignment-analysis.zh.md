# Upstream Main 数值调试与精度对齐分析

生成时间：2026-06-02

仓库：`/root/torchtitan/.worktrees/source_code_analysis`

分析的 upstream 引用：`upstream/main`

Upstream commit：

```text
8e64b62e02aa8abd35d536ed494be729cc58a8af 2026-06-01T14:19:37-07:00 [graph_trainer] Skip tests broken by upstream PyTorch nightly regressions (#3432)
```

## 范围

本报告分析 `upstream/main` 如何实现有助于训练精度对齐和数值行为对齐的 feature 与 debug workflow，以及当前源码树中暴露了哪些模块、脚本、测试和文档来支持这些工作。

由于没有指定单个 feature 名称，本分析将目标 feature area 视为：

- 确定性精度对齐；
- loss 和 gradient norm 对比；
- 基于 seed checkpoint 的跨 parallelism 对齐；
- validation loss 和 metric 正确性；
- fake/local communication debug modes；
- graph-trainer numerics guardrails；
- per-op activation/numerics tracing。

按要求使用了四个 subagents，并且全部完成后才进行本综合分析：

| Subagent | Focus | Status |
| --- | --- | --- |
| Explore | `gh` CLI 和 `upstream/main` PR/commit 历史 | Completed |
| architect | 源码架构和数据流 | Completed |
| code-reviewer | 风险、盲点、缺失验证 | Completed |
| analyst | 模块/脚本/workflow 清单 | Completed |

## 执行摘要

`upstream/main` 已经围绕 deterministic training runs、seed checkpoints、TensorBoard scalar extraction 和 `scripts/loss_compare.py` 构建了一套实用的 numerics alignment stack。当前 upstream 支持最强的流程是：

```text
seed checkpoint
  -> deterministic training run
  -> TensorBoard scalar extraction
  -> exact loss comparison
  -> inspect grad_norm, structured logs, validation, or per-op traces if mismatch
```

核心实现分布在：

- `scripts/loss_compare.py`：自动化 run orchestration 和 loss comparison。
- `torchtitan/config/configs.py`：`DebugConfig` 和 `CommConfig`。
- `torchtitan/distributed/utils.py`：deterministic flags、seeds 和 grad norm helpers。
- `torchtitan/trainer.py`：train loop、loss normalization、optimizer step、checkpoint、validation 和 metrics logging。
- `torchtitan/components/metrics.py`：TensorBoard/W&B metric emission，包括 `loss_metrics/global_avg_loss` 和 `grad_norm`。
- `torchtitan/components/checkpoint.py`，以及 `torchtitan/train.py` 中的 seed checkpoint creation。
- `torchtitan/components/validate.py`：in-loop validation loss。
- `agent_tooling/numerics_debugging/`：per-op activation/numerics diff tooling。
- `torchtitan/experiments/graph_trainer/tests/` 下的 graph-trainer numerics tests。

最大的 caveats 是：

- `loss_compare.py` 当前只比较 `loss_metrics/global_avg_loss`；虽然 `grad_norm` 已由 `MetricsProcessor` 记录，但脚本不会提取或 assert `grad_norm`。
- `loss_compare.py` 会清理 stale TensorBoard folders，但不会清理 stale checkpoint folders；因此默认 `outputs/checkpoints/step-N` 可能导致基于 seed-checkpoint 的比较加载旧 checkpoint。
- `local_tensor` 被文档描述为 numerically equivalent simulation，但 `torchtitan/train.py` 在 `comm.mode == "local_tensor"` 时会在 trainer construction 和 training 前直接返回。
- Per-op numerics tooling 已存在，但它仍是 agent/tooling oriented，并没有作为 native trainer/profiler CLI flag 接入。
- 当前 graph-trainer numerics coverage 部分退化，因为 PR #3432 跳过了受 upstream PyTorch nightly regressions 影响的测试。

## 方法论

Upstream 分析使用了 `gh` CLI 和 local Git history。源码分析使用了 `rg`、`git grep`、`nl` 和直接文件检查。Subagent 分析期间没有修改源码文件。

代表性命令：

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

本地 `gh` 版本不接受 `gh search prs --state merged`，也不接受 search output 的 `--json mergedAt`，所以命令被修正为 `--state closed --merged`，并通过 `gh pr view` 获取 PR 详情。

## Upstream Feature 演进

### Loss Comparison 作为核心对齐工具

Upstream 将 `scripts/loss_compare.py` 引入并演进为 precision alignment 的主要自动化工具。

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #2029 / `c8ebd7a4` | 添加 `scripts/loss_compare.py` | 提供标准方式，用 deterministic options 和 seed checkpoints 比较 commits/configs。 |
| PR #2063 / `c70310c5` | 添加 golden loss files 的 import/export 和 CI wiring | 支持 expected-loss baselines 和 CI regression checks。 |
| PR #2519 / `e51e914d` | 提取 TensorBoard scalar `loss_metrics/global_avg_loss` | 避免 stdout/log precision truncation，提升 exact comparisons 的可靠性。 |

当前 `scripts/loss_compare.py` 声明：

- fixed deterministic options 位于 `scripts/loss_compare.py:80`；
- TensorBoard tag `loss_metrics/global_avg_loss` 位于 `scripts/loss_compare.py:77`；
- seed checkpoint support 在脚本文档 `scripts/loss_compare.py:9` 中说明为默认开启；
- exact comparison 通过 `--assert-equal`，说明见 `scripts/loss_compare.py:18`。

当前 CI 也使用 loss comparison 检查 feature parity，包括 `.github/workflows/integration_test_8gpu_features.yaml` 中的 FSDP/HSDP 和 golden parity paths。

### Determinism 和 Debug Config 强化

Upstream 通过 debug config 和 distributed utilities 强化了 deterministic controls。

重要 upstream PRs：

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #1807 / `e61f2cce` | 扩展 debug/deterministic config 和 docs | 建立面向用户的 reproducibility knobs。 |
| PR #1983 / `bb308da6` | 修复 single-GPU `set_determinism` | 让小规模 deterministic repro 可用。 |
| PR #2380 / `e347b1e5` | 默认 activation checkpoint `preserve_rng_state=True` | 当 RNG 参与时，保持 checkpointed 和 non-checkpointed paths 可比较。 |
| PR #2578 / `24660921` | 添加 `--debug.detect_anomaly` | 增加基于 stack trace 的 autograd anomaly debugging，并使用 DTensor-safe 的 `check_nan=False`。 |

关键本地实现是 `torchtitan/distributed/utils.py:105` 中的 `set_determinism()`。它会：

- 启用 deterministic algorithms；
- 尊重 `debug.deterministic_warn_only`；
- 设置 CuDNN deterministic flags；
- 禁用 CuDNN benchmark；
- 设置 `CUBLAS_WORKSPACE_CONFIG`；
- 重新编译不带 max-autotune 的 FlexAttention；
- 为 single-process jobs 设置 seed；
- 在 distributed cases 中使用 DTensor RNG tracking；
- 支持 mesh-aware distinct seeds，尤其是 pipeline stages。

主要 config knobs 位于 `torchtitan/config/configs.py:364` 的 `DebugConfig`：

- `seed`;
- `deterministic`;
- `deterministic_warn_only`;
- `moe_force_load_balance`;
- `detect_anomaly`;
- `batch_invariant`;
- `print_config`;
- `save_config_file`;
- structured logging controls。

### Fake Backend 和 Local Tensor Debug Modes

Upstream 添加了 fake/local communication modes，用于 setup 和 debugging。

| PR / Commit | Capability | Intended use |
| --- | --- | --- |
| PR #2057 / `d0393b37` | 用 `comm.mode=fake_backend` 和 `local_tensor` 替代 `dry_run.py` | Config 和 simulated distributed debugging。 |
| PR #2162 / `7e4ab859` | 在 docs 和 `run_train.sh` 中记录 `COMM_MODE` | 让 shell entrypoint 更适合 dry runs。 |

`CommConfig` 定义了：

- `default`;
- `fake_backend`;
- `local_tensor`;
- `torchcomms`。

Config doc 中说 `local_tensor` 应该 rank-by-rank 模拟 computation，并且 "the numerics should be the same"（`torchtitan/config/configs.py:353`）。

然而，当前 `torchtitan/train.py:43` 对 `config.comm.mode == "local_tensor"` 会提前返回：

```text
Local tensor mode enabled - skipping training execution
```

因此当前不应将 `local_tensor` 视为 numerics proof path。在 TODO 中提到的 LocalTensor 缺失 initialization 和 `foreach_allgather` paths 支持之前，它只是 debug/setup mode。

### 用于 Cross-Parallelism Alignment 的 Seed Checkpoints

Seed checkpoints 是比较不同 sharding 和 parallelism layouts 的核心机制。

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #1800 / `eb13ba22` | 添加 `checkpoint.load_only` | 允许只加载 initial model state，而不 resume 完整 training state。 |

`torchtitan/train.py:53` 支持 `--checkpoint.create_seed_checkpoint`，要求 world size 为 1 并启用 checkpointing。它会在 step 0 创建一个未被 rank sharding 的 initial checkpoint，之后可以加载到不同 parallelism configurations 中。

这很重要，因为 deterministic flags 本身不能保证不同 mesh layouts、shard layouts 或 model construction paths 下的 initialization 完全一致。稳健的 cross-parallelism alignment sequence 是：

1. 在 `NGPU=1` 上创建 seed checkpoint。
2. 用 `--checkpoint.enable --checkpoint.load_only` 运行 baseline 和 comparison jobs。
3. 保持 `--debug.seed=42 --debug.deterministic`。
4. 比较 TensorBoard metrics。

### Metrics、Loss Normalization 和 Validation Fixes

Metrics 和 validation 相关工作减少了 false drift，并让 alignment output 更有用。

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #1339 / `a85e2a53` | 记录 `grad_norm` | 在 loss 之外增加 gradient-side signal。 |
| PR #1395 / `53f66422` | Validator 复用 metrics processor | 让 validation logging 与 training metrics infrastructure 对齐。 |
| PR #2166 / `b786a3d9` | Validation 可以记录 extra metrics | 让 validation 更可检查。 |
| PR #1758 / `24e91056` | 修复 gradient accumulation 下的 validation loss scaling | 避免由 scaling semantics 导致的 validation drift。 |
| PR #2206 / `0cb74355` | training loss 使用 global valid-token normalization | 防止 rank/microbatch token imbalance 改变 loss 含义。 |
| PR #3176 / `b2cd149f` | 添加 structured logging spans/scalars | 帮助定位 divergence 开始的阶段。 |

`MetricsProcessor.log()` 发出：

- `loss_metrics/global_avg_loss`;
- `loss_metrics/global_max_loss`;
- `grad_norm`;
- throughput;
- FLOPs;
- timing;
- memory。

见 `torchtitan/components/metrics.py:454`，metric construction 位于 `torchtitan/components/metrics.py:500`。

当前 alignment weakness 不是 metric 不可用。弱点在于 `scripts/loss_compare.py` 只提取一个 scalar tag：

```text
TB_LOSS_TAG = "loss_metrics/global_avg_loss"
```

位于 `scripts/loss_compare.py:77`。

### Graph Trainer Numerics Guardrails

Upstream graph trainer work 将 tolerance-based numerics checks 和 bitwise deterministic checks 分开。

| PR / Commit | Capability | Precision alignment effect |
| --- | --- | --- |
| PR #2457 / `c8d2d718` | 统一 graph trainer 并添加 `test_numerics.py` | 使用 `loss_compare.py` 进行 eager vs graph-trainer comparisons。 |
| PR #2799 / `6c675c81` | 添加 `test_bitwise_deterministic.py` | Hash loss、model weights 和 gradients。 |
| PR #2903 / `4b45999f` | 添加 FlexAttention bitwise tests，并禁用 max-autotune | 提升 attention paths 的 reproducibility。 |
| PR #3174 / `2b935fa3` | 将 bitwise tests 扩展到 Qwen3 MoE | 将 guardrails 扩展到 MoE。 |
| PR #3432 / `8e64b62e` | 跳过被 upstream PyTorch nightly regressions 破坏的测试 | 当前 graph-trainer coverage 部分退化。 |

重要的设计经验是，upstream 不使用单一类型的 numeric proof：

- 对 semantics-preserving runs 使用 exact loss comparison；
- 当 model/gradient/loss state 应该完全一致时使用 bitwise hashing；
- 当 compiler/parallelization order 可能合法改变 floating point reduction order 时使用 tolerant comparisons。

### Per-Op Numerics Debugging

PR #3323 / `19c567f7` 在以下位置添加了 per-op numerics debugging：

- `agent_tooling/numerics_debugging/activation_tracer.py`;
- `agent_tooling/numerics_debugging/compare_numerics.py`;
- `.claude/skills/numerics_debugging`。

该 tooling 可以捕获 op-level activation stats，并将两份 trace 比较成 HTML report。它使用的信息包括：

- op keys；
- shape；
- module FQN；
- source location；
- DebugMode norm hashes；
- input hashes；
- exact/fuzzy/manual matching。

Caveat 是当前 `upstream/main` 没有暴露 native `Profiler.Config.dump_numerics` 或 stable CLI flag。该 tooling 看起来是为 agent-driven temporary wiring 准备的：patch trainer/profiler、capture logs、compare，然后 revert。它对 root-cause analysis 很有价值，但还不是 polished user-facing feature。

## 当前源码架构

### Launch 和 Config Flow

主要文件：

- `run_train.sh`;
- `torchtitan/train.py`;
- `torchtitan/config/manager.py`;
- `torchtitan/config/configurable.py`;
- `torchtitan/config/configs.py`。

流程：

1. `run_train.sh` 读取 `NGPU`、`MODULE`、`CONFIG` 和可选的 `COMM_MODE`。
2. 它启动 `torchrun` 或 debug communication mode。
3. `torchtitan/train.py` 初始化 logging 并解析 config。
4. `ConfigManager` 导入所选 model/experiment registry。
5. CLI overrides 应用在 registry/default TOML values 之上。
6. `config.build()` 通过 configurable system 构造 `Trainer`。

对于 precision alignment，关键点是所有 user-facing knobs 都可以通过 CLI 覆盖：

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

主要文件：

- `torchtitan/trainer.py`。

Trainer 初始化：

- device 和 distributed state；
- `ParallelDims`；
- determinism；
- tokenizer 和 dataloader；
- model 和 loss；
- metrics processor；
- model parallelization；
- optimizer 和 scheduler；
- checkpointer；
- validator。

每个 training step 中，它会：

1. 加载 microbatches；
2. 统计 valid tokens；
3. 执行 forward/backward；
4. 聚合并 normalize loss；
5. 计算或 clip global grad norm；
6. 执行 optimizer 和 LR scheduler step；
7. 记录 metrics；
8. 保存 checkpoints；
9. 可选地执行 validation。

对于 alignment，关键 scalar 是 `global_avg_loss`，它按 global valid token count normalize，而不是只使用 local rank loss。

### Distributed 和 Determinism Flow

主要文件：

- `torchtitan/distributed/parallel_dims.py`;
- `torchtitan/distributed/utils.py`;
- `torchtitan/distributed/tensor_parallel.py`;
- `torchtitan/distributed/context_parallel.py`;
- `torchtitan/distributed/pipeline_parallel.py`;
- `torchtitan/distributed/expert_parallel.py`。

`ParallelDims` 验证 configured parallelism product 是否匹配 world size，并为以下维度构造 named meshes：

- data parallel replicate；
- data parallel shard；
- tensor parallel；
- pipeline parallel；
- context parallel；
- expert parallel。

Precision alignment constraints：

- 永远不要假设 1D mesh；
- seed behavior 必须 mesh-aware；
- 不同 pipeline stages 通常需要 distinct seeds；
- FSDP、TP、CP、PP、EP 可能改变 reduction order 和可见 scalar precision；
- 比较不同 sharding layouts 时需要 seed checkpoints。

### Model Parallelization 和 Mixed Precision

参考路径：

- `torchtitan/models/llama3/parallelize.py`。

一般顺序是：

1. context/tensor parallelism；
2. activation checkpointing；
3. `torch.compile`；
4. FSDP；
5. pipeline scheduling。

Mixed precision 会从 training config 传递到 FSDP `MixedPrecisionPolicy`，用于 parameter 和 reduction dtype。影响 precision 的 feature 应该审计所有 model-specific `parallelize.py` 实现，而不是只看 Llama：

- llama3；
- llama4；
- qwen3；
- deepseek_v3；
- gpt_oss；
- flux；
- worktree 中存在的任何其他 model variants。

### Metrics 和 TensorBoard

主要文件：

- `torchtitan/components/metrics.py`;
- `docs/metrics.md`。

`MetricsProcessor` 会同时记录 loss 和 gradient norm。TensorBoard 比 stdout 更适合 exact comparison，因为 stdout 只显示有限有效数字。

可用的有用 tags 包括：

- `loss_metrics/global_avg_loss`;
- `loss_metrics/global_max_loss`;
- `grad_norm`;
- 来自 `Validator` 的 validation loss tags；
- timing 和 memory tags。

当前 `loss_compare.py` 只读取 `loss_metrics/global_avg_loss`，因此做严肃 precision alignment 的开发者应手动检查或扩展 comparison 以包含 `grad_norm`。

### Checkpointing 和 Seed Initialization

主要文件：

- `torchtitan/components/checkpoint.py`;
- `torchtitan/train.py`;
- `docs/checkpoint.md`;
- `scripts/checkpoint_conversion/`。

Checkpointing 支持：

- DCP save/load；
- async checkpointing；
- HF conversion；
- model-only export；
- `create_seed_checkpoint`；
- `load_only`；
- `export_dtype`。

Seed checkpoints 是比较不同 parallelism layouts 的核心。然而，当启用 seed checkpointing 时，`loss_compare.py` 当前会追加：

```text
--checkpoint.enable --checkpoint.export_dtype=bfloat16 --checkpoint.load_only
```

位置在 `scripts/loss_compare.py:341`。这意味着默认 seed-checkpoint comparison 可能从 downcast 后的 exported weights 开始。对于 fp32-sensitive alignment，这应该是 configurable。

### Validation

主要文件：

- `torchtitan/components/validate.py`;
- `docs/evaluation.md`;
- `tests/integration_tests/features.py`。

Validator 复用 trainer parallelism 和 loss context，并记录 validation loss。它支持 DP/CP/PP 相关 data handling。它对 convergence 和 post-step behavior 有用，但对于 non-computation refactor，不能替代 deterministic loss/grad checks。

已知 architectural risk：validation data processing 复制了一部分 trainer data-prep logic，代码中也有 TODO 指出 drift risk。任何改变 data handling、token masking 或 loss normalization 的 feature 都应该同时检查 trainer 和 validator paths。

### Per-Op Numerics Tooling

主要文件：

- `agent_tooling/numerics_debugging/activation_tracer.py`;
- `agent_tooling/numerics_debugging/compare_numerics.py`。

这是缩小 "first divergent op" 问题范围最直接的工具。它还没有集成为普通 trainer flag，因此应视为 diagnostic workflow，而不是 ready production feature。

潜在 workflow：

1. 临时将 activation tracer 接到 model forward/backward path 周围。
2. 捕获 baseline op stats。
3. 捕获 comparison op stats。
4. 运行 `compare_numerics.py`。
5. 检查生成 HTML 中第一个 mismatched op 附近的信息。
6. Revert temporary wiring。

## 现有模块和脚本清单

| Category | Paths | What it provides |
| --- | --- | --- |
| Launch/debug config | `run_train.sh`, `torchtitan/config/configs.py`, `docs/debugging.md` | `COMM_MODE`、debug config、print/save config、fake/local modes。 |
| Determinism | `torchtitan/distributed/utils.py`, `tests/unit_tests/test_set_determinism.py` | Deterministic PyTorch flags、seeding、DTensor RNG behavior、tests。 |
| Batch-invariant precision | `torchtitan/distributed/utils.py`, `torchtitan/models/common/attention.py`, `torchtitan/experiments/rl/README.md` | RL-oriented batch-invariant mode；standard pretraining trainer 不接受。 |
| Loss and grad norm | `torchtitan/trainer.py`, `torchtitan/distributed/utils.py`, `torchtitan/components/metrics.py` | Loss aggregation、valid-token normalization、grad norm clipping/logging。 |
| Loss comparison | `scripts/loss_compare.py` | Deterministic run orchestration、seed checkpoint creation/load、TensorBoard loss extraction、exact assertion。 |
| Validation | `torchtitan/components/validate.py`, `docs/evaluation.md`, `tests/integration_tests/features.py` | Parallelism 下的 in-loop validation loss。 |
| Metrics dashboards | `torchtitan/components/metrics.py`, `docs/metrics.md` | TensorBoard 和 W&B scalar logging。 |
| Structured tracing | `torchtitan/observability/structured_logger/structured_logging.py`, `torchtitan/observability/structured_logger/gantt_generator.py` | Per-rank spans/scalars 和 trace visualization。 |
| Profiling | `torchtitan/tools/profiler.py`, `docs/debugging.md`, `tests/unit_tests/test_profiler.py` | Kineto traces、memory snapshots、OOM snapshots。 |
| Per-op numerics | `agent_tooling/numerics_debugging/activation_tracer.py`, `agent_tooling/numerics_debugging/compare_numerics.py` | Activation stats 和 HTML diff。 |
| Checkpoint conversion | `scripts/checkpoint_conversion/convert_from_hf.py`, `scripts/checkpoint_conversion/convert_to_hf.py`, numerical test scripts | HF/DCP conversion 和 conversion numerics checks。 |
| Test utilities | `tests/utils.py`, `tests/unit_tests/test_loss.py`, `tests/unit_tests/test_loss_dtensor.py`, graph-trainer tests | Hashing helpers、loss parity、DTensor loss parity、graph-trainer bitwise checks。 |
| Convergence guidance | `docs/converging.md`, `.codex/skills/validate-numerics/SKILL.md` | Exact-vs-convergence expectations 和 reporting pattern。 |

## 推荐的 Precision Alignment Workflow

### 1. Cheap Config Validation

在消耗 GPU 时间前使用：

```bash
python -m torchtitan.config.manager --module llama3 --config llama3_debugmodel --help
NGPU=32 COMM_MODE=fake_backend ./run_train.sh --training.steps=1
```

`fake_backend` 适合 config 和 initialization checks。它不是 numerical proof。

### 2. Seed Checkpoint Creation

对于 cross-parallelism comparisons，在单 rank 上创建 seed checkpoint：

```bash
NGPU=1 MODULE=llama3 CONFIG=llama3_debugmodel ./run_train.sh \
  --checkpoint.create_seed_checkpoint \
  --checkpoint.enable \
  --debug.seed=42 \
  --debug.deterministic \
  --metrics.enable_tensorboard \
  --metrics.log_freq=1
```

使用 clean dump folder，避免加载 stale checkpoints。

### 3. Deterministic Baseline and Comparison Runs

对于 non-computation feature 或 refactor，要求 exact equality：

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

使用相同 seed、deterministic mode、data setup 和 local/global batch semantics。

### 4. 同时比较 Loss 和 Grad Norm

当前脚本只 assert loss。对于 rigorous manual check，应检查 TensorBoard 中的：

```text
loss_metrics/global_avg_loss
loss_metrics/global_max_loss
grad_norm
```

对于 non-computation changes，在 deterministic settings 下，loss 和 grad norm 都应该 bitwise identical。

### 5. 如果 Loss Diverges，缩小 Fault 范围

推荐 narrowing order：

1. 确认相同 checkpoint、相同 dump folder isolation、相同 seed、相同 deterministic mode。
2. 运行 focused unit tests：
   - `tests/unit_tests/test_loss.py`；
   - `tests/unit_tests/test_loss_dtensor.py`；
   - `tests/unit_tests/test_set_determinism.py`；
   - 相关 config/checkpoint tests。
3. 比较 `global_avg_loss`、`global_max_loss` 和 `grad_norm`。
4. 启用 structured logging，定位 divergence 开始的 phase。
5. 如果 scalar-level metrics 不够，使用 per-op numerics tooling。
6. 对于 checkpoint/interop issues，运行 HF/DCP conversion numerical tests。

### 6. 对于 Computation Changes，检查 Convergence

对于确实改变 computation 的 changes，exact equality 可能不可能或不相关。使用 convergence validation：

```bash
torchrun --nproc_per_node=<N> -m torchtitan.train \
  --module <model> \
  --config <config> \
  --training.steps=1000 \
  --training.dataset=c4 \
  --metrics.log_freq=10 \
  --debug.seed=42
```

报告：

- final loss；
- min loss；
- loss trend；
- grad norm trend；
- dataset/config/parallelism；
- 任何 known tolerance justification。

## Code Review Findings and Risks

### High: `loss_compare.py` 可能加载 Stale Checkpoint

Evidence：

- 脚本在 `scripts/loss_compare.py:541` 的 `run_training()` 中清理 stale TensorBoard data。
- 它不会清理同一 dump folder 下的 stale checkpoints。
- 启用 seed checkpoint 时，training commands 会在 `scripts/loss_compare.py:341` 加上 `--checkpoint.load_only`。
- Checkpoint loading 会在 `torchtitan/components/checkpoint.py` 中选择最新 available step。

Risk：

如果先前 run 留下了 `outputs/checkpoints/step-N`，一次本意是加载 freshly created seed checkpoint 的 comparison 可能加载旧的 latest checkpoint。这会让 comparison 失效，而且不一定会 fail fast。

Recommended fix：

- 为每次 comparison run 创建 unique checkpoint dump folder；或
- 清理脚本创建的 checkpoint directories；或
- 使用 seed checkpoints 时强制 `--checkpoint.load_step=0`；并且
- 为 stale checkpoint isolation 增加 tests。

### High: `local_tensor` Documentation 和 Runtime Behavior 不一致

Evidence：

- `CommConfig` 在 `torchtitan/config/configs.py:353` 中说 `local_tensor` 应模拟 distributed computation 并保持 numerics。
- `torchtitan/train.py:47` 对 `local_tensor` 会在 trainer construction/training 前返回。

Risk：

用户可能将 `COMM_MODE=local_tensor` 当作 numerics validation run，即使实际没有执行 training/checkpointing path。

Recommended fix：

- 要么为 `local_tensor` 实现 minimal training/checkpoint support；要么
- 更新 docs、config text 和 runtime logs，明确它今天不是 numerics proof path。

### High: `loss_compare.py` 不比较 `grad_norm`

Evidence：

- `TB_LOSS_TAG` 在 `scripts/loss_compare.py:77` 被 hard-coded 为 `loss_metrics/global_avg_loss`。
- `assert_losses_equal()` 在 `scripts/loss_compare.py:703` 只比较 loss dictionaries。
- `MetricsProcessor.log()` 在 `torchtitan/components/metrics.py:500` 发出 `grad_norm`。

Risk：

Optimizer、clipping、gradient reduction 或 backward-path regressions 可能在 sampled losses 匹配但 gradient norm diverges 时通过。

Recommended fix：

- 将 TensorBoard extraction 泛化到多个 scalar tags。
- 在 exact mode 下同时 assert `loss_metrics/global_avg_loss` 和 `grad_norm`。
- 可选加入 `loss_metrics/global_max_loss`，以捕获 local/rank imbalance。

### Medium: Seed Checkpoint Export 默认使用 `bfloat16`

Evidence：

- 当 seed checkpointing 启用时，`build_training_command()` 在 `scripts/loss_compare.py:341` 追加 `--checkpoint.export_dtype=bfloat16`。

Risk：

fp32-sensitive initialization comparisons 可能从已经 rounded 的 weights 开始，mask initialization differences 或引入非预期 precision changes。

Recommended fix：

- 让 seed checkpoint export dtype configurable。
- 对 exact numerics comparisons 默认使用 fp32，除非明确请求 bf16-specific comparison。

### Medium: TensorBoard Scalars 不是 Bitwise Tensor-State Proof

Evidence：

- 脚本在 `scripts/loss_compare.py:146` 描述 full-precision loss extraction。
- Metrics 以 Python floats 的形式通过 TensorBoard scalar logging 发出。

Risk：

TensorBoard 比 stdout 更好，但它不能证明完整 model/gradient tensor equality。

Recommended mitigation：

- 对于 exact semantic-preserving graph/compiler/distributed changes，在可行时将 scalar comparison 与 hash-based model/gradient checks 配对。

### Medium: Rank-0 Hashing 可能漏掉 Distributed Divergence

Evidence：

- `tests/utils.py` hash helpers 聚焦 rank 0 和 local DTensor shards。

Risk：

Non-rank-0 shards、placements 或 partial reductions 上的 divergence 可能不可见。

Recommended fix：

- Hash all ranks。
- 在可行时包含 DTensor placements 或 materialized global values。

### Medium: Graph-Trainer Numerics Coverage 当前退化

Evidence：

- `upstream/main` commit `8e64b62e` 跳过了被 upstream PyTorch nightly regressions 破坏的测试。

Risk：

当前 green graph-trainer CI run 不能证明所有 numerics paths。

Recommended mitigation：

- 在任何 analysis 或 PR validation 中追踪 skipped tests。
- 在 upstream PyTorch regressions 修复后恢复 coverage。

## Feature Implementation Opportunities

如果目标是实现或改进用于 precision alignment/debugging 的 feature，最高影响力的 roadmap 是：

### 1. Multi-Scalar `loss_compare.py`

添加 generic scalar extraction layer：

```text
--compare-tags loss_metrics/global_avg_loss,loss_metrics/global_max_loss,grad_norm
```

Default exact mode 应包含：

- `loss_metrics/global_avg_loss`;
- `grad_norm`。

Optional strict mode 应包含：

- `loss_metrics/global_max_loss`;
- validation loss；
- selected memory/timing tags 仅用于 diagnostics，不用于 equality。

### 2. Checkpoint Isolation for Seed Comparisons

让 seed checkpoint runs deterministic 且 isolated：

- 每次 comparison 使用 unique dump folder；
- 显式 `--checkpoint.load_step=0`；
- 不从 stale latest checkpoint 隐式 load；
- 清理或 namespace 脚本创建的 checkpoint directories；
- 测试 stale folder behavior。

### 3. Honest `local_tensor` Semantics

选择一个方向：

- 实现 real local tensor numerics run path；或
- 从 user-facing docs/config 中移除 "numerics should be the same" 的说法，并在 runtime output 中明确 training 被跳过。

### 4. Native Per-Op Numerics Dump Flag

将 `agent_tooling/numerics_debugging` 从 temporary patch workflow 提升为 controlled debug feature：

```text
--debug.dump_numerics
--debug.dump_numerics_folder=...
--debug.dump_numerics_steps=...
```

实现上应避免影响 normal training，并且不应需要 cleanup。

### 5. Stronger Distributed Hash Tests

扩展 graph-trainer bitwise tests 和 `tests/utils.py`，使其能够：

- hash all ranks；
- include placements；
- 区分 model、grad、optimizer 和 loss hashes；
- report first divergent step。

## Practical Conclusions

`upstream/main` 已经形成了连贯的 precision alignment philosophy：

- 使用 deterministic mode 实现 reproducibility；
- 使用 seed checkpoints 实现 cross-parallelism initialization alignment；
- 使用 TensorBoard scalar extraction，而不是 stdout；
- 对 non-computation changes 比较 exact loss；
- 对 computation changes 使用 convergence validation；
- 当 scalar metrics 不够时，使用 structured/per-op tooling。

当前实现今天已经可用，但它给出的 proof 比文档层面的 expectation 更窄。严谨的 precision-alignment workflow 不应只停在 `loss_compare.py --assert-equal`，除非该 feature 只影响 forward loss，并且 checkpoint folder 确认是干净的。对于 distributed、optimizer、gradient、graph 或 checkpoint changes，workflow 应包含 `grad_norm`、checkpoint isolation，并在可行时加入 rank-aware tensor hashing 或 per-op traces。

