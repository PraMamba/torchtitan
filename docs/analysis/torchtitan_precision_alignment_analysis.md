# TorchTitan 训练精度对齐体系源码与 Commit History 深度分析

## 0. Executive Summary

**项目名称:** torchtitan (pytorch/torchtitan)

**总体判断:** **较完整** — 在 PyTorch 生态的开源训练框架中,torchtitan 的训练精度对齐能力属于第一梯队。它具备从 seed 控制、golden loss 回归、CI 自动化验证到逐算子 activation 对比的完整链路,但在跨并行策略系统性覆盖和容差模型上仍有缺口。

**最强能力:**
1. 基于 TensorBoard 全精度提取的 bitwise loss 比较工具 (`scripts/loss_compare.py`)
2. 基于 DebugMode 的逐算子 activation 统计捕获与 HTML diff 工具 (`agent_tooling/numerics_debugging/`)
3. 完整的 determinism 控制链路,包括 NCCL 集合通信确定性 (`set_batch_invariance`)
4. CI 中的 100 步 golden loss 回归测试,覆盖 dense 和 MoE 模型

**最大短板:**
1. Golden loss 仅覆盖 FSDP8 单一并行配置,TP/PP/CP/EP 组合缺少 golden baseline
2. `grad_norm` 未纳入 golden 回归(文档要求 bitwise 一致但工具未实现)
3. Activation tracer 未集成到主训练器 CI,仅作为独立调试工具
4. 无系统性跨并行策略数值等价性矩阵测试

**最值得借鉴的源码模块:**
- `scripts/loss_compare.py` — golden loss 比较框架
- `torchtitan/distributed/utils.py:set_determinism` — 多维 mesh seed 传播
- `torchtitan/distributed/utils.py:set_batch_invariance` — NCCL 通信确定性
- `agent_tooling/numerics_debugging/` — DebugMode activation tracer + HTML diff
- `tests/integration_tests/` — OverrideDefinitions 并行组合测试框架

**最值得研究的 commits / PR:**
- `b697cec4` — bitwise loss compare script (#2519)
- `5a1b692d` — batch-invariant mode for RL (#2683 系列)
- `c2a3771a` — ChunkedCELoss + TP gradient placement mismatch (#3412)
- `19c567f7` — Debug Numerics with DebugMode (#3323)
- `7074b056` — MoE SAC deterministic ops (#3146)
- `ad87fad7` — Fix backward batch invariance: cuBLAS deterministic vs Triton
- `cca3be50` — Reproducible training resume across epoch boundaries (#3008)

**是否适合作为训练精度对齐基础设施参考:** **是,强烈推荐。** torchtitan 是 PyTorch 官方参考训练框架,其精度对齐设计直接反映了 PyTorch 团队对 DTensor、FSDP2、FlexAttention 等新原语的数值正确性理解。特别适合作为 PyTorch-native 训练系统精度对齐的蓝本。

---

## 1. 项目训练流程与精度相关架构总览

### 1.1 训练主入口

**入口文件:** `torchtitan/train.py`
- 极简入口:构造 `ConfigManager`,调用 `parse_args()`,委托 `config.build()` 构造 `Trainer`

**核心训练器:** `torchtitan/trainer.py` — `Trainer` 类
- `__init__` 中按固定顺序初始化:
  1. `init_distributed()` — 进程组、`ParallelDims` 构造
  2. `set_determinism()` — seed 和 determinism 控制(**在任何计算之前**)
  3. Tokenizer + DataLoader 构造(注入 DP rank/world_size)
  4. Meta-init + `set_default_dtype()` — dtype 全局应用
  5. `parallelize_fn`/`pipelining_fn` — 应用 FSDP/TP/PP/CP/EP
  6. `to_empty()` + `init_weights()` — 物化分片模型
  7. Optimizer + LR scheduler
  8. `CheckpointManager` — 最后构造

**训练步骤:** `Trainer.train()` → `train_step()`
- 微批次在 CPU 收集,逐个移到 GPU
- `dist_sum` 计算 `global_valid_tokens` (用于 loss 归一化)
- `forward_backward_step()` 执行前向/反向
- `clip_grad_norm_()` 梯度裁剪(支持 PP 跨 stage all-reduce, EP 分组处理)
- Optimizer step + LR scheduler step
- Loss 通过 TensorBoard 记录全精度值

### 1.2 配置系统与精度控制

**配置文件:** `torchtitan/config/configs.py`

| 配置类 | 关键精度字段 | 说明 |
|--------|-------------|------|
| `TrainingConfig` | `dtype: Literal["bfloat16", "float32"]` | 存储 dtype,无 master weights |
| `TrainingConfig` | `mixed_precision_param: Literal["bfloat16", "float32"]` | FSDP 参数 dtype |
| `TrainingConfig` | `mixed_precision_reduce: Literal["float32"]` | FSDP reduction dtype,固定 fp32 |
| `DebugConfig` | `seed: int \| None` | RNG seed |
| `DebugConfig` | `deterministic: bool` | 确定性算法开关 |
| `DebugConfig` | `deterministic_warn_only: bool` | 仅警告模式(**项目明确禁止使用**) |
| `DebugConfig` | `detect_anomaly: bool` | autograd 异常检测 |
| `DebugConfig` | `batch_invariant: bool` | 批次不变性模式(RL) |
| `ActivationCheckpointConfig` | `preserve_rng_state: bool = True` | AC 重计算保持 RNG 状态 |
| `CheckpointConfig` | `export_dtype` | checkpoint 导出 dtype |

### 1.3 精度相关组件架构图

```
训练配置 (configs.py)
    │
    ├── DebugConfig ──→ set_determinism() ──→ CUDA/cuBLAS/cuDNN/FlexAttention determinism
    │                    │                     DTensor RNG per-mesh-axis seed
    │                    └──→ set_batch_invariance() ──→ NCCL env vars + Triton overrides
    │
    ├── TrainingConfig ──→ set_default_dtype() ──→ 模型参数 dtype
    │                   └──→ MixedPrecisionPolicy ──→ FSDP compute/reduce dtype
    │
    ├── Loss (components/loss.py)
    │   ├── cross_entropy_loss() ──→ 硬编码 .float() upcast
    │   ├── ChunkedCELoss ──→ GradAccumulator (fp32 buffer)
    │   └── loss_parallel ──→ DTensor TP loss 分布式计算
    │
    ├── Gradient Clipping (distributed/utils.py)
    │   ├── clip_grad_norm_() ──→ PP 跨 stage all-reduce
    │   └── _clip_grad_norm_with_ep() ──→ EP/non-EP 分组处理
    │
    ├── Checkpoint (components/checkpoint.py)
    │   ├── DCP async save/load
    │   └── export_dtype conversion
    │
    └── 验证工具
        ├── scripts/loss_compare.py ──→ TensorBoard 全精度 loss 比较
        ├── agent_tooling/numerics_debugging/ ──→ DebugMode activation tracer
        └── tests/assets/losses/*.txt ──→ Golden loss 文件
```

---

## 2. 精度对齐能力矩阵

| 能力项 | 是否具备 | 源码证据 | commit/PR 证据 | 成熟度 | 备注 |
|--------|---------|---------|---------------|--------|------|
| 配置一致性扫描 | 间接存在 | `COMM_MODE=fake_backend` 可验证配置 | — | 1 | 无专门工具对比两份配置差异 |
| 随机种子/RNG 控制 | **明确存在** | `distributed/utils.py:set_determinism` L105-227 | `5a1b692d` | **4** | 多维 mesh seed 传播,DTensor RNG,PP distinct seeds |
| 数据加载顺序确定性 | **明确存在** | `components/dataloader.py` DP rank/world_size 注入 | `cca3be50` (#3008) | **3** | 修复了跨 epoch 边界 resume 不一致 |
| 初始权重一致性 | **明确存在** | seed checkpoint 机制 (`loss_compare.py` L505-516) | `ab598d9c` (#2928) | **3** | NGPU=1 创建 seed ckpt,DCP resharding 加载 |
| 单步 forward loss 对齐 | **明确存在** | `loss_compare.py --assert-equal --steps=1` | CI workflow `integration_test_8gpu_features.yaml` | **4** | FSDP8 vs HSDP4 单步 bitwise 对齐 |
| activation dump/compare | **明确存在** | `agent_tooling/numerics_debugging/activation_tracer.py` | `19c567f7` (#3323) | **3** | DebugMode 逐算子统计,HTML diff,但未集成主 CI |
| gradient dump/compare | **明确存在** | `tests/utils.py:hash_gradient()` SHA-256 | `2b935fa3` (#3174) | **3** | 用于 graph_trainer bitwise tests |
| optimizer state 对齐 | 间接存在 | `test_checkpoint.py` L237 `assert_close` optimizer state | — | 2 | 仅 checkpoint round-trip 测试,无跨配置对齐 |
| scheduler/lr curve 对齐 | 间接存在 | `test_lr_scheduler.py` 验证 LR 值 | — | 2 | 单元测试覆盖,无 CI golden curve |
| loss curve golden regression | **明确存在** | `tests/assets/losses/*.txt` (5个文件) | `b697cec4` (#2519), `4e48ebec` (#3081), `903b6c4f` | **4** | 100步 bitwise 精确比较,CI 自动运行 |
| mixed precision 对齐 | **明确存在** | `training.dtype`, `mixed_precision_param`, fp32 loss upcast | `e99e16c9` (#1646) | **3** | bf16/fp32 支持,FP8 via torchao |
| FP16/BF16/FP8 数值稳定性 | 部分存在 | `float8.py`, `mx.py` FP8 converter | `d107aa48` (#3251) | 2 | FP8 有集成测试但无数值精度对比;FP16 未测试 |
| TF32 控制 | **明确存在** | `set_batch_invariance()` 中 `allow_tf32=False` | `ad87fad7` | **3** | 仅在 batch_invariant 模式显式禁用 |
| NaN/Inf/overflow 检测 | **明确存在** | `detect_anomaly` config + `set_detect_anomaly(True, check_nan=False)` | — | 2 | `check_nan=False` 规避 DTensor 限制 |
| checkpoint resume 一致性 | **明确存在** | CI 3D PP+DP+TP resume 测试 (`features.py`) | `cca3be50` (#3008) | **3** | 集成测试验证 resume 不 crash,但无 loss 比较 |
| data parallel correctness | **明确存在** | FSDP8 golden loss + DDP/HSDP 集成测试 | CI workflow | **4** | FSDP8 vs HSDP4 单步 bitwise 等价 |
| tensor parallel correctness | 部分存在 | TP 集成测试 (features.py) + `test_loss_dtensor.py` | `c2a3771a` (#3412) | 2 | 无 TP 独立 golden loss,靠 DTensor loss 单元测试覆盖 |
| pipeline parallel correctness | 部分存在 | PP 集成测试覆盖多种 schedule | — | 2 | 仅验证运行成功,无 PP vs 非 PP loss 比较 |
| sequence parallel correctness | 部分存在 | SP 在 TP 测试中隐含测试 | — | 1 | 无独立 SP 数值正确性测试 |
| expert parallel / MoE correctness | **明确存在** | `qwen3_moe_cuda.txt` golden + EP golden | `903b6c4f`, `4e48ebec` (#3081) | **3** | MoE 有独立 golden loss CI |
| collective communication correctness | **明确存在** | `set_batch_invariance` NCCL 参数 + tree allreduce | `4984c14d` (#2994) | **3** | 修复了 ring → tree allreduce 确定性问题 |
| CI 精度回归测试 | **明确存在** | `integration_test_8gpu_features.yaml` loss_compare steps | CI workflow | **4** | 每 PR + 6h cron,100步 bitwise 回归 |
| 自动化二分定位能力 | 间接存在 | `.claude/skills/torch_bisect/` | — | 1 | Agent skill 而非自动化工具 |
| 跨硬件/跨后端对齐能力 | 部分存在 | CUDA + ROCm 分别有 golden loss | `95ae6a00` (#3196) | 2 | CUDA/ROCm 数值已知不一致,分别维护 golden |

**成熟度说明:** 0=未发现, 1=零散实现, 2=有测试但不系统, 3=有稳定工具/CI, 4=体系化、可复用、可扩展

---

## 3. 源码证据地图

### 3.1 Determinism 控制核心

**文件:** `torchtitan/distributed/utils.py`

**`set_determinism()` (L105-227)**
```python
def set_determinism(parallel_dims, device, debug_config, distinct_seed_mesh_dims):
    # 核心 determinism 设置
    torch.use_deterministic_algorithms(True, warn_only=debug_config.deterministic_warn_only)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    # DeepEP 兼容:禁用 fill_uninitialized_memory
    torch.utils.deterministic.fill_uninitialized_memory = False
    # FlexAttention: 禁用 max-autotune 防止非确定性 kernel 选择
    FlexAttention._compiled_flex_attn = torch.compile(flex_attention)
    # 多维 mesh seed 传播
    torch.distributed.tensor._random.manual_seed(seed, world_mesh)
```

**`set_batch_invariance()` (L229-309)**
```python
# 强化版 determinism:RL 训练的批次不变性
NCCL_LAUNCH_MODE=GROUP
NCCL_PROTO=Simple
NCCL_ALGO=allreduce:tree  # 修复: 从 ring → tree 以保证确定性
allow_bf16_reduced_precision_reduction = False
allow_fp16_reduced_precision_reduction = False
allow_tf32 = False
# 委托 batch_invariant_ops:Triton log_softmax + mean 覆写
```

**设计要点:**
- seed 按 mesh axis 传播:PP ranks 得到不同 seed,TP/DP ranks 共享 seed
- `fill_uninitialized_memory = False` 是有意的安全性妥协,为兼容 DeepEP comm stream
- FlexAttention 专门重编译禁用 max-autotune,因为 autotune 可能选择不同 kernel

### 3.2 Loss 计算精度

**文件:** `torchtitan/components/loss.py`

**`cross_entropy_loss()` — 硬编码 fp32 upcast**
```python
# 所有路径都将 pred upcast 到 float32
pred = pred.float()  # 在 F.cross_entropy 之前
```

**`ChunkedCELoss.GradAccumulator`**
- 梯度累积 buffer 无条件分配为 `torch.float32`
- PR #3412 修复了关键 bug:GradAccumulator 之前错误使用 activation 的 placement (Replicate) 而非 chunk_grad 的实际 placement (Partial(sum)),导致 TP 下 loss 严重偏高

**Loss 归一化:**
- FSDP gradient division 被禁用 (`disable_fsdp_gradient_division()`)
- Loss 手动除以 `global_valid_tokens` 而非 rank 数
- 这意味着可变序列长度 + CP 场景下的 loss 语义一致

### 3.3 Golden Loss 比较框架

**文件:** `scripts/loss_compare.py` (1206行)

**核心设计:**
```python
FIXED_OPTIONS = "--debug.deterministic --debug.seed=42 --metrics.enable_tensorboard --metrics.log_freq=1"
```

**工作流:**
1. 创建 seed checkpoint (NGPU=1) 确保初始权重一致
2. 运行 baseline 和 test 配置
3. 从 TensorBoard EventAccumulator 提取全精度 loss (`loss_metrics/global_avg_loss`)
4. 使用 `repr(float)` 保证 float64 round-trip 精度
5. `assertEqual` 做 bitwise 精确比较——零容差

**Golden 文件:**
| 文件 | 模型 | 步数 | 硬件 |
|------|------|------|------|
| `llama3_cuda.txt` | Llama3 debugmodel FSDP8 | 100 | CUDA |
| `llama3_rocm_mi350x.txt` | Llama3 debugmodel FSDP8 | 100 | ROCm MI350X |
| `qwen3_moe_cuda.txt` | Qwen3 MoE debug FSDP8 | 100 | CUDA |
| `qwen3_moe_rocm_mi350x.txt` | Qwen3 MoE debug FSDP8 | 100 | ROCm MI350X |
| `sft_debugmodel_cuda.txt` | SFT debugmodel | 10 | CUDA |

### 3.4 DebugMode Activation Tracer

**文件:** `agent_tooling/numerics_debugging/activation_tracer.py` (910行)

**`DebugModeTracer` (L502-821):**
- 包装 `torch.utils._debug_mode.DebugMode`
- 捕获每个算子的: Shape, L2 norm, Min, Max, Mean (全部在 float64 计算)
- 归属到 module FQN + forward/backward phase
- 排除基础设施算子 (view, reshape, cat, collectives)

**文件:** `agent_tooling/numerics_debugging/compare_numerics.py` (1151行)

**四轮匹配算法:**
1. Manual overrides — 手动指定映射
2. Exact key match — (op_name, module_fqn, counter) 精确匹配
3. Fuzzy key match — 去掉 counter 的模糊匹配
4. Stats-based match — 按统计值相似度匹配

**输出:** 交互式 HTML,对数色阶着色差异,前向/反向分区,过滤器

**阈值:** `rel_diff > 1e-8` 视为有差异

### 3.5 Distributed Correctness 基础设施

**文件:** `torchtitan/distributed/utils.py`

**`dist_reduce()` (L30-102):**
- 同时处理 DTensor (via `to_local()` + `funcol.all_reduce`) 和 plain tensor
- 支持 `extra_pg` 双进程组 reduction

**`clip_grad_norm_()` (L477-622):**
- PP: `dist.all_reduce` total_norm 跨 stages
- EP: 分离 expert/non-expert 参数,分别计算 norm 再合并
- DTensor: `full_tensor()` 先 reduce 再计算 norm

**`COMM_MODE` 调试模式:**
- `fake_backend` — 单 GPU 模拟分布式,验证配置
- `local_tensor` — 单 GPU 本地执行所有 collectives,数值等价

### 3.6 Checkpoint 精度

**文件:** `torchtitan/components/checkpoint.py`

- `export_dtype` 仅在训练结束导出时应用
- DCP (Distributed Checkpoint) 做分布式 save/load
- seed checkpoint 机制保证跨并行配置的初始权重一致

**文件:** `scripts/checkpoint_conversion/numerical_tests_example.py`
- HF→TorchTitan checkpoint 转换后用 KL divergence 验证
- **未集成 CI,无自动 pass/fail 阈值**

### 3.7 CI 精度回归管线

**文件:** `.github/workflows/integration_test_8gpu_features.yaml`

**三阶段精度验证:**
1. FSDP8 vs HSDP(4,2) — 单步 bitwise 等价 (`--assert-equal --steps=1`)
2. FSDP8 100步 vs `llama3_cuda.txt` — golden 回归 (`--assert-equal --steps=100`)
3. Qwen3 MoE 100步 vs `qwen3_moe_cuda.txt` — MoE golden 回归

**触发条件:** 每 PR + push to main + 6小时 cron

### 3.8 Graph Trainer Bitwise 测试

**文件:** `torchtitan/experiments/graph_trainer/tests/test_bitwise_deterministic.py`

- `torch.equal()` (bitwise) + SHA-256 `hash_model()`/`hash_gradient()` 验证
- `assert_expected_inline` (expecttest) 硬编码期望值
- 覆盖: Llama3, DeepSeek V3, Qwen3 MoE
- 测试: eager 自一致性, eager vs traced, precompile vs traced

---

## 4. Commit / PR / Issue 历史演进时间线

### 时间线总览

```
2025-09 ─ [RFC] full bf16 training (#1646) ─ 奠定 dtype 可配置基础
    │
2026-03-06 ─ bitwise loss compare (#2519) ─ 精度对齐基础设施的里程碑
    │
2026-03-19 ─ batch-invariant mode (#2683系列) ─ RL 精度对齐的核心
    │
2026-03-23 ─ Fix backward batch invariance ─ Triton → cuBLAS 确定性
    │
2026-04-20 ─ Fix NCCL ring → tree allreduce (#2994) ─ 通信确定性修复
    │
2026-04-26 ─ MoE EP loss comparison guard to CI ─ MoE 精度 CI 化
    │
2026-04-27 ─ ChunkedCELoss (#2937) + reproducible resume (#3008)
    │
2026-04-29 ─ MoE loss comparison CI (#3081) ─ Qwen3 MoE golden 加入 CI
    │
2026-04-30 ─ Qwen3 MoE bitwise tests + weight-tying gradient fix (#3174)
    │
2026-05-04 ─ ROCm golden regeneration (#3196) ─ 跨硬件 golden 维护
    │
2026-05-06 ─ Fix RL loss=0 and logprob=NaN (#3232) ─ FAv2 NaN 修复
    │
2026-05-17 ─ Full DTensor for Llama3 (#3159) ─ 新并行范式,数值等价
    │
2026-05-21 ─ ChunkedCELoss + TP gradient placement fix (#3412) ─ 关键精度 bug
    │
2026-05-22 ─ Debug Numerics with DebugMode (#3323) ─ 逐算子调试工具
    │
2026-05-26 ─ MoE SAC deterministic ops (#3146) ─ histc→bincount 确定性修复
```

### 关键 Commit 详解

#### Commit 1: bitwise loss compare script

| 字段 | 内容 |
|------|------|
| **commit** | `b697cec4` |
| **PR** | #2519 |
| **时间** | 2026-03-06 |
| **修改文件** | `scripts/loss_compare.py`, `tests/assets/losses/llama3_cuda.txt` |
| **问题背景** | 原有 loss 比较基于 stdout 文本 regex 解析,只有 ~5 位有效数字,无法验证 bitwise 等价 |
| **修改内容** | 重构为从 TensorBoard EventAccumulator 提取全精度 loss;golden 文件改用 `repr(float)` 存储 |
| **新增测试** | golden 文件更新为全精度值 |
| **影响范围** | 全局——所有后续精度对齐工作依赖此基础设施 |
| **启发** | **精度对比必须从全精度数据源取值**,stdout log 精度不足以验证 bitwise 等价 |

#### Commit 2: batch-invariant mode for RL

| 字段 | 内容 |
|------|------|
| **commit** | `5a1b692d` |
| **PR** | #2683 系列 |
| **时间** | 2026-03-19 |
| **修改文件** | 6个文件 +1186 行,包括 `batch_invariant.py` (564行 Triton kernels) |
| **问题背景** | RL 训练需要 generator/trainer bitwise 等价;不同 batch 组合产生不同 loss |
| **修改内容** | NCCL 确定性 env vars + Triton matmul/log_softmax/mean 覆写 + TF32 禁用 |
| **新增测试** | `test_batch_invariant.py` (230行,单GPU/TP2/TP4 测试) |
| **启发** | **通信层 + 计算层双重确定性缺一不可**;NCCL 默认行为不保证确定性 |

#### Commit 3: Fix backward batch invariance (Triton → cuBLAS)

| 字段 | 内容 |
|------|------|
| **commit** | `ad87fad7` |
| **时间** | 2026-03-23 |
| **修改文件** | `batch_invariant.py`, `test_batch_invariant.py`, `test_tp_logprob_identity.py` |
| **问题背景** | Triton matmul 在 backward 中因 K-tile 分解边界随 batch size 变化导致 fp32 累加顺序不同 |
| **修改内容** | 移除 Triton mm/addmm/bmm 覆写,改用 cuBLAS deterministic + 禁用 TF32/reduced precision |
| **新增测试** | backward batch invariance test + TP=2 forward+backward test |
| **启发** | **Triton kernel 的数值行为可能随 tensor shape 变化**;cuBLAS deterministic 更可靠 |

#### Commit 4: Fix NCCL ring → tree allreduce

| 字段 | 内容 |
|------|------|
| **commit** | `4984c14d` |
| **PR** | #2994 |
| **时间** | 2026-04-20 |
| **问题背景** | NCCL ring-based allreduce 不保证确定性 |
| **修改内容** | 将 `NCCL_ALGO` 从 ring 改为 `allreduce:tree` |
| **启发** | **NCCL 算法选择直接影响数值确定性**;tree allreduce 的累加顺序固定 |

#### Commit 5: ChunkedCELoss + TP gradient placement mismatch

| 字段 | 内容 |
|------|------|
| **commit** | `c2a3771a` |
| **PR** | #3412 |
| **时间** | 2026-05-21 |
| **问题背景** | CP8 vs TP8 对比时 TP loss 显著偏高;排查发现 ChunkedCELoss 的 GradAccumulator 使用了错误的 DTensor placement |
| **修改内容** | GradAccumulator 从第一个 chunk_grad 而非 reference activation 获取 placement |
| **新增测试** | 通过 `loss_compare.py` 验证 |
| **启发** | **DTensor placement 错误可能导致静默的精度偏差**;TP 下 Partial(sum) vs Replicate 的混淆是经典陷阱 |

#### Commit 6: Debug Numerics with DebugMode

| 字段 | 内容 |
|------|------|
| **commit** | `19c567f7` |
| **PR** | #3323 |
| **时间** | 2026-05-22 |
| **修改文件** | `agent_tooling/numerics_debugging/` (新增 2000+ 行) |
| **修改内容** | DebugMode activation tracer + HTML diff 工具;支持 eager vs traced, graph_trainer numerics 对比 |
| **启发** | **逐算子级别的 activation 统计对比是定位精度问题的终极手段** |

#### Commit 7: MoE SAC deterministic ops

| 字段 | 内容 |
|------|------|
| **commit** | `7074b056` |
| **PR** | #3146 |
| **时间** | 2026-05-26 |
| **问题背景** | `torch.histc` 和 `torch.topk` 在 SAC recompute 时不确定性,导致 expert 分配不同,梯度静默损坏 |
| **修改内容** | `histc → bincount` (确定性) + `topk` 加入 SAC save list (避免 recompute) |
| **新增测试** | `test_moe_routing.py` 3个测试:routing 计数 + recompute 一致性 |
| **启发** | **SAC recompute 可能改变非确定性算子的输出**;MoE routing 是高风险区域 |

#### Commit 8: Reproducible training resume across epoch boundaries

| 字段 | 内容 |
|------|------|
| **commit** | `cca3be50` |
| **PR** | #3008 |
| **时间** | 2026-04-27 |
| **问题背景** | HF IterableDataset 的 epoch guard 在跨 epoch resume 时静默失败;MapDataset 的 partial epoch 重放使用错误的 offset |
| **修改内容** | 修复 epoch guard + 修复 partial epoch offset 计算 |
| **启发** | **数据加载的 resume 正确性直接影响训练可复现性** |

#### Commit 9: Fix RL loss=0 and logprob=NaN

| 字段 | 内容 |
|------|------|
| **commit** | `e62ab096` |
| **PR** | #3232 |
| **时间** | 2026-05-06 |
| **问题背景** | vLLM FlashInfer JIT 编译失败导致 NaN;FAv2 num_splits 不当导致 NaN |
| **修改内容** | 设置 `VLLM_USE_FLASHINFER_SAMPLER=0` + `num_splits=1` |
| **启发** | **第三方推理库的 kernel 选择也会导致 NaN**;CI 环境差异是常见触发因素 |

#### Commit 10: ROCm golden loss regeneration

| 字段 | 内容 |
|------|------|
| **commit** | `95ae6a00` |
| **PR** | #3196 |
| **时间** | 2026-05-04 |
| **问题背景** | MoE ROCm golden 文件是占位符而非实际值,CI 在 main 上持续失败 |
| **修改内容** | 用实际 MI350X 运行结果替换占位符 |
| **启发** | **跨硬件 golden 必须在目标硬件上生成**;placeholder 值是 CI 定时炸弹 |

---

## 5. 典型精度问题案例复盘

### Case 1: ChunkedCELoss + TP 梯度 placement 不匹配 (#3412)

**现象:** CP8 vs TP8 对比时,TP 的 loss 显著高于 CP 和单卡 baseline。

**根因:** `GradAccumulator` 用 reference activation 的 placement (Replicate) 包装 buffer,但 buffer 实际持有 `chunk_grad` 的值,其 placement 在 TP + loss_parallel 下是 `Partial(sum)`。`to_local()` 返回每个 rank 的 partial slice 而非 all-reduce 后的完整值,但 Replicate 标签让 autograd 误认为已经做过 reduce,导致 decoder backward 收到错误的梯度。

**如何定位:** 通过 `scripts/loss_compare.py` 对比 TP vs 单卡 loss,发现 TP loss 系统性偏高;深入分析 DTensor placement 找到 GradAccumulator 的 placement 来源错误。

**如何修复:** 从第一个 `chunk_grad` 而非 reference activation 获取 `_placements`。

**新增测试:** 通过 `loss_compare.py` 验证修复,但未新增专门的单元测试。

**借鉴:** DTensor placement 错误可以导致静默精度偏差。任何在 DTensor 上做手动 buffer 管理的代码都需要特别注意 placement 传播。

### Case 2: Triton matmul backward batch invariance 失败

**现象:** RL 训练中,不同 batch 组合产生不同的 loss(forward 相同,backward 不同)。

**根因:** Triton matmul kernel 的 K-tile 分解边界随 batch size (K = batch * seq) 变化,导致 fp32 累加顺序不同,产生不同的浮点舍入误差。

**如何定位:** 分离 forward/backward 测试,发现 backward 中 `grad_weight = activation^T @ grad_output` 是不一致的来源。

**如何修复:** 移除 Triton mm/addmm/bmm 覆写,改用 cuBLAS deterministic 算法 + 禁用 TF32 和 reduced precision reduction。保留 Triton log_softmax 和 mean(这两个是 row-independent,batch size 仅改变行数)。

**新增测试:** backward batch invariance test + TP=2 full forward+backward test。

**借鉴:** Triton kernel 的数值行为可能隐含依赖 tensor shape;cuBLAS deterministic 在需要批次不变性时更可靠。

### Case 3: NCCL ring allreduce 非确定性

**现象:** batch-invariant mode 下训练结果仍不确定。

**根因:** NCCL ring-based allreduce 的累加顺序依赖启动时机和网络状态,不保证确定性。

**如何定位:** 逐层排查 NCCL 环境变量,发现 `NCCL_ALGO` 未正确限制为确定性算法。

**如何修复:** `NCCL_ALGO=allreduce:tree`,tree 算法的累加顺序是固定的。

**新增测试:** 已有 batch invariance test 覆盖。

**借鉴:** 分布式训练的确定性不仅需要计算层面,还需要通信层面。NCCL 的默认算法选择是性能优先而非确定性优先。

### Case 4: MoE SAC recompute 导致 expert 分配不一致

**现象:** 在 Intel XPU 上,SAC (Selective Activation Checkpointing) 下 MoE 梯度损坏。

**根因:** `torch.histc` 和 `torch.topk` 在 SAC recompute 时可能产生不同结果(非确定性),导致 expert 分配与 forward 不一致,backward 梯度发送到错误的 expert。

**如何定位:** 在非 CUDA 后端发现问题,追踪到 MoE routing 中使用的非确定性算子。

**如何修复:** `histc → bincount`(确定性等价);`topk` 加入 SAC save list(recompute 时直接复用 forward 结果)。

**新增测试:** `test_moe_routing.py` — routing count 正确性 + recompute 一致性。

**借鉴:** SAC recompute 是精度问题的高风险区域,任何非确定性算子在 SAC 下都可能导致前后不一致。

### Case 5: 跨 epoch 边界 resume 数据顺序不一致

**现象:** 从 epoch N > 0 的 checkpoint resume 后,streaming dataset 从 shard 0 重新开始而非恢复到正确位置。

**根因:** HF IterableDataset 的 epoch guard `self.epoch == self._starting_state_dict["epoch"]` 在新构造的 dataset (epoch=0) vs checkpoint (epoch=N) 不匹配,静默跳过恢复。

**如何修复:** 在 `load_state_dict` 时正确设置 `self.epoch`;修复 MapDataset 的 partial epoch offset 计算。

**新增测试:** 是,PR 包含数据加载 resume 测试。

**借鉴:** 数据加载的 resume 逻辑是精度一致性的隐藏依赖——不同的数据顺序意味着不同的训练轨迹。

### Case 6: FAv2 num_splits 导致 NaN

**现象:** RL CI 中出现 loss=0 和 logprob=NaN。

**根因:** vLLM FlashInfer JIT 编译在 CI 环境失败(无 nvcc);FAv2 默认 num_splits 在某些配置下导致 NaN。

**如何修复:** 禁用 FlashInfer sampler + 设置 `num_splits=1`。

**借鉴:** 第三方 attention kernel 的默认配置可能在特定硬件/环境下产生 NaN;CI 环境与开发环境的差异是常见触发因素。

### Case 7: ROCm golden loss placeholder 导致 CI 回归

**现象:** main 上 ROCm CI 持续失败,loss 不匹配。

**根因:** MoE ROCm golden 文件使用了占位符值而非实际 MI350X 运行结果。

**如何修复:** 在 MI350X 硬件上实际运行并生成正确的 golden 值。

**借鉴:** 跨硬件 golden 文件必须在目标硬件上生成;任何 placeholder 或复制 CUDA golden 到其他后端的做法都是 CI 定时炸弹。

### Case 8: Weight-tying 导致 gradient doubling

**现象:** graph_trainer 中 weight-tied 模型 (Qwen3 debugmodel) 的梯度是正确值的 2倍。

**根因:** `_make_fx_forward_backward_step` 的 traced graph 为 tied parameter 的两个出现都返回同一个 full gradient tensor,但 writeback loop 累加了两次。

**如何修复:** 按参数 identity 去重。

**新增测试:** Qwen3 MoE bitwise deterministic tests。

**借鉴:** 编译器 tracing 可能改变梯度累加语义;weight-tying 是特别容易出错的场景。

---

## 6. 三阶段精度对齐流程映射

### 阶段一:训练前准备与基础对齐

| 检查项 | torchtitan 状态 | 证据 |
|--------|----------------|------|
| 配置一致性 | ✅ 有 `COMM_MODE=fake_backend` 验证 | `docs/debugging.md` L66-87 |
| 环境一致性 | ⚠️ CUDA/ROCm 分别维护 golden | `tests/assets/losses/` 分后端文件 |
| seed/RNG | ✅ 完整的多维 mesh seed 传播 | `distributed/utils.py:set_determinism` |
| 数据顺序 | ✅ 修复了跨 epoch resume | `cca3be50` (#3008) |
| 模型结构 | ✅ 可用 `COMM_MODE=fake_backend` 验证 | — |
| 初始化权重 | ✅ seed checkpoint 机制 | `loss_compare.py` seed checkpoint 创建 |
| dropout/正则 | ✅ `preserve_rng_state=True` for AC | `config/configs.py:ActivationCheckpointConfig` |
| deterministic flags | ✅ 完整的 deterministic + batch_invariant | `distributed/utils.py` |

**评价:** 阶段一**做得很好**,是 torchtitan 最成熟的部分。

### 阶段二:单卡/单步对齐

| 检查项 | torchtitan 状态 | 证据 |
|--------|----------------|------|
| forward loss | ✅ 单步 bitwise 比较 | CI `--assert-equal --steps=1` |
| activation | ✅ DebugMode tracer | `activation_tracer.py` |
| backward gradient | ✅ SHA-256 gradient hash | `tests/utils.py:hash_gradient` |
| optimizer update | ⚠️ 仅 checkpoint round-trip | `test_checkpoint.py` |
| scheduler | ⚠️ 单元测试覆盖 | `test_lr_scheduler.py` |
| loss scaling | N/A | torchtitan 不使用 dynamic loss scaling |
| tensor dump | ✅ activation tracer 支持 | `activation_tracer.py` |
| operator-level compare | ✅ DebugMode HTML diff | `compare_numerics.py` |

**评价:** 阶段二**具备完整工具链**,但 activation tracer 未自动化到 CI。

### 阶段三:多步/分布式/长稳对齐

| 检查项 | torchtitan 状态 | 证据 |
|--------|----------------|------|
| loss curve | ✅ 100步 golden regression | `tests/assets/losses/*.txt` + CI |
| checkpoint resume | ✅ 集成测试 (3D PP+DP+TP resume) | `features.py` resume test |
| DP correctness | ✅ FSDP8 vs HSDP4 bitwise | CI workflow |
| TP correctness | ⚠️ 集成测试但无独立 golden | `features.py` TP tests |
| PP correctness | ⚠️ 集成测试(多种 schedule)但无 golden | `features.py` PP tests |
| CP correctness | ⚠️ 集成测试 | `features.py` CP tests |
| EP correctness | ✅ MoE EP golden loss | `903b6c4f` |
| gradient accumulation | ✅ ChunkedCELoss 测试 | `test_loss.py` |
| communication collectives | ✅ NCCL tree allreduce 确定性 | `4984c14d` (#2994) |
| mixed precision stability | ⚠️ bf16 有 golden,FP8 无数值对比 | — |
| NaN/Inf monitoring | ✅ `detect_anomaly` + `error_if_nonfinite` | `config/configs.py` |
| CI regression | ✅ 每 PR + cron | CI workflow |

**评价:** 阶段三**核心能力已建立**(DP + MoE EP golden),但 TP/PP/CP 缺少独立 golden baseline,依赖集成测试的 "不 crash" 保证。

---

## 7. 可复用设计模式

### 模式 1: TensorBoard 全精度 Golden Loss 回归

**设计目标:** 保证训练 loss 跨 commit 精确一致

**源码位置:** `scripts/loss_compare.py`, `tests/assets/losses/*.txt`

**工作流:**
1. 创建 NGPU=1 seed checkpoint (固定初始权重)
2. 运行 baseline 配置,从 TensorBoard events 提取全精度 loss
3. 用 `repr(float)` 存储为 golden 文件
4. CI 中运行相同配置,提取 loss,用 `assertEqual` bitwise 比较

**优点:**
- 全精度 (float64 event storage) 而非 stdout log 的 5 位有效数字
- 零容差确保任何数值变化都被捕获
- seed checkpoint 消除初始化差异
- FIXED_OPTIONS 强制 determinism 确保可复现

**局限:**
- 仅覆盖 FSDP8 和 MoE 两种配置
- 零容差在跨硬件场景过于严格(需分别维护 golden)
- 未包含 grad_norm

**迁移建议:**
- 可直接复用 TensorBoard 提取逻辑
- 考虑增加可配置容差模式(bitwise / rtol-based / convergence)
- 增加 grad_norm 到 golden 比较

### 模式 2: 小模型快速数值回归 (debugmodel)

**设计目标:** 在 CI 中快速验证数值正确性

**源码位置:** 各模型 `config_registry.py` 中的 debugmodel 配置

**工作流:**
- debugmodel 是极小的模型配置 (e.g., 2层,128 hidden)
- 100步训练在 8 GPU 上几分钟完成
- 用于验证全训练流程的数值一致性

**优点:**
- 快速 (< 5min)
- 在 CI 中每 PR 运行
- 仍然覆盖完整训练流程

**迁移建议:** 为每个模型架构定义 debugmodel 配置,确保测试覆盖。

### 模式 3: DebugMode Activation 统计对比

**设计目标:** 逐算子级别定位数值差异

**源码位置:** `agent_tooling/numerics_debugging/`

**工作流:**
1. 在两次运行中分别启用 DebugModeTracer
2. 捕获每个算子的 L2 norm, Min, Max, Mean (float64 计算)
3. 导出 log 文件
4. 用 compare_numerics.py 的四轮匹配算法对齐算子
5. 生成交互式 HTML diff

**优点:**
- 算子粒度的精度对比
- float64 统计消除 reduction order drift
- HTML 可视化便于人工分析
- 支持 forward/backward 分别比较

**局限:**
- 需要两次完整运行
- DebugMode 显著减慢执行
- 未集成到 CI

**迁移建议:** 可作为独立调试工具集成到任何 PyTorch 训练系统。

### 模式 4: 多维 Mesh Seed 传播

**设计目标:** 在多维并行下正确设置 RNG

**源码位置:** `torchtitan/distributed/utils.py:set_determinism`

**工作流:**
- Base seed 从 rank 0 broadcast
- PP ranks 得到 `seed + pp_local_rank` (不同初始化)
- TP/DP/CP ranks 共享 seed (DTensor RNG tracker 管理分片)
- DTensor `manual_seed` 在 world_mesh 上设置

**优点:**
- 正确处理多维 mesh 的 seed 语义
- PP 需要不同 seed(不同层在不同 rank),TP/DP 需要相同 seed

**迁移建议:** 关键是理解每个并行维度的 seed 语义——哪些需要相同,哪些需要不同。

### 模式 5: NCCL 通信确定性控制

**设计目标:** 保证集合通信的数值确定性

**源码位置:** `torchtitan/distributed/utils.py:set_batch_invariance`

**关键环境变量:**
```
NCCL_LAUNCH_MODE=GROUP
NCCL_PROTO=Simple
NCCL_ALGO=allreduce:tree  (非 ring!)
NCCL_COLLNET_ENABLE=0
NCCL_NVLS_ENABLE=0
NCCL_MIN_NCHANNELS=1
NCCL_MAX_NCHANNELS=1
```

**优点:**
- 覆盖所有已知的 NCCL 非确定性来源
- tree allreduce 保证固定累加顺序

**局限:**
- 性能显著下降
- 仅在 batch_invariant 模式启用

### 模式 6: Checkpoint Round-Trip 验证

**设计目标:** 验证 save/load 不改变模型/优化器状态

**源码位置:** `tests/unit_tests/test_checkpoint.py`

**工作流:**
- 创建模型 + optimizer
- Save checkpoint
- Load to new model + optimizer
- `assert_close` 比较所有参数和优化器状态

**局限:** 仅验证 round-trip 精度,未验证跨并行配置 resharding 精度。

### 模式 7: expecttest 内联期望值

**设计目标:** bitwise 验证特定值,自动更新

**源码位置:** `experiments/graph_trainer/tests/test_bitwise_deterministic.py`

**工作流:**
```python
assert_expected_inline(loss_str, """7.961757659912109""")
assert_expected_inline(model_hash, """abc123...""")
assert_expected_inline(grad_hash, """def456...""")
```

**优点:**
- 值直接在测试代码中,一目了然
- `EXPECTTEST_ACCEPT=1` 自动更新
- SHA-256 hash 覆盖完整模型/梯度状态

---

## 8. 缺口分析与改造建议

### P0: 必须补齐

#### 8.1 跨并行策略 Golden Loss 矩阵

**问题:** 目前 golden loss 仅覆盖 FSDP8,TP/PP/CP 组合无独立 golden baseline。TP、PP 的数值正确性仅靠集成测试的 "不 crash" 保证。

**为什么重要:** TP placement 错误 (如 #3412) 可能导致静默 loss 偏差,单靠运行成功无法发现。

**当前部分实现:** FSDP8 vs HSDP4 单步对比 (CI),MoE EP golden (CI)

**建议设计:**
```
Golden matrix:
  FSDP8 (baseline) ──→ golden_fsdp8.txt
  TP2+FSDP4        ──→ golden_tp2_fsdp4.txt
  PP2+FSDP4        ──→ golden_pp2_fsdp4.txt
  CP2+FSDP4        ──→ golden_cp2_fsdp4.txt
  TP2+PP2+FSDP2    ──→ golden_3d.txt
CI: loss_compare baseline vs each, rtol=1e-5 (跨并行允许小误差)
```

**涉及模块:** `scripts/loss_compare.py` (增加 rtol 模式), CI workflow, `tests/assets/losses/`

**预期收益:** 捕获任何并行策略引入的 loss 偏差

#### 8.2 grad_norm Golden 回归

**问题:** CLAUDE.md 要求 "bit-wise identical loss **and grad_norm**",但 `loss_compare.py` 仅提取 loss,不提取 grad_norm。

**为什么重要:** grad_norm 对梯度裁剪行为有直接影响,loss 相同但 grad_norm 不同可能导致后续步骤发散。

**当前部分实现:** grad_norm 已记录到 TensorBoard (`loss_metrics/grad_norm`)

**建议设计:** 扩展 `loss_compare.py` 同时提取并比较 `grad_norm` tag。

**涉及模块:** `scripts/loss_compare.py`

#### 8.3 Activation Tracer CI 集成

**问题:** activation tracer 是强大的调试工具但未集成到 CI。

**为什么重要:** 逐算子级别的数值回归是发现细微精度问题的终极手段。

**建议设计:** 选择关键算子 (RoPE, RMSNorm, attention) 的 activation 统计作为 golden,在 CI 中用容差比较。

**涉及模块:** `agent_tooling/numerics_debugging/`, CI workflow

### P1: 强烈建议补齐

#### 8.4 Checkpoint Resume Loss 连续性验证

**问题:** checkpoint resume 集成测试仅验证不 crash,不验证 resume 后的 loss 与连续训练一致。

**建议设计:** 运行 N 步 → save → 运行 M 步 → 对比与直接运行 N+M 步的 loss。

#### 8.5 容差模型 (Tolerance Model)

**问题:** 当前只有 bitwise exact 比较,跨硬件/跨并行策略需要容差。

**建议设计:** 在 `loss_compare.py` 增加 `--rtol`/`--atol` 参数和 `--convergence-threshold` 模式。

#### 8.6 FP8 数值精度对比测试

**问题:** `test_quantization.py` 仅测试配置应用,无 FP8 vs FP32 forward 精度对比。

**建议设计:** FP8 forward output 与 FP32 baseline 的 `assert_close` + 明确容差。

#### 8.7 Checkpoint 转换数值测试 CI 化

**问题:** `numerical_tests_example.py` 和 `numerical_tests_qwen3_vl.py` 无 pass/fail 阈值,未集成 CI。

**建议设计:** 添加 KL divergence 阈值断言 + CI job。

### P2: 长期优化

#### 8.8 跨硬件数值差异根因分析

**问题:** CUDA vs ROCm golden 文件已知不一致 (step 2 即发散),根因未分析。

**建议:** 用 activation tracer 定位首个发散算子。

#### 8.9 RMSNorm / Linear 数值精度单元测试

**问题:** `test_rmsnorm.py` 无数值精度测试;`test_linear.py` 无 forward 精度测试。

**建议:** 增加 vs `torch.nn.functional` 参考实现的 `assert_close` 测试,覆盖多种 dtype。

#### 8.10 Validation Loss Golden

**问题:** `Validator` 组件存在但 CI 未启用,无 validation loss golden。

**建议:** 在 CI 中启用 validator 并记录 validation loss。

---

## 9. 推荐学习路线

### 第 1 步:读文档 (0.5天)

1. `docs/debugging.md` — 理解 seed, determinism, COMM_MODE, seed checkpoint
2. `docs/converging.md` — 理解 loss 对齐方法论和多并行策略验证思路
3. `CLAUDE.md` 的 "Validating Numerics" 和 "Core Principles" 节
4. `.claude/rules/testing.md` — 测试规范
5. `.claude/rules/distributed.md` — 分布式代码规范

### 第 2 步:跑 examples/tests (1天)

1. 运行 `pytest tests/unit_tests/test_set_determinism.py -v` — 理解 seed 传播
2. 运行 `pytest tests/unit_tests/test_loss.py -v` — 理解 loss 精度测试
3. 运行 `pytest tests/unit_tests/test_loss_dtensor.py -v` (需要 GPU) — 理解 DTensor loss
4. 尝试 `scripts/loss_compare.py` 的 `--export-result` 和 `--assert-equal` 模式
5. 如果有 GPU:运行 `tests/integration_tests/run_tests.py --test_suite features`

### 第 3 步:读源码 (2-3天)

**按以下顺序:**

1. `torchtitan/config/configs.py` — `TrainingConfig`, `DebugConfig` (精度配置入口)
2. `torchtitan/distributed/utils.py` — `set_determinism`, `set_batch_invariance`, `clip_grad_norm_` (精度控制核心)
3. `torchtitan/components/loss.py` — `cross_entropy_loss`, `ChunkedCELoss`, `GradAccumulator` (loss 精度)
4. `torchtitan/trainer.py` — `train_step` (训练循环中的精度关键路径)
5. `scripts/loss_compare.py` — 完整阅读 (golden loss 框架)
6. `agent_tooling/numerics_debugging/activation_tracer.py` — `DebugModeTracer`, `CapturedActivation` (激活追踪)
7. `agent_tooling/numerics_debugging/compare_numerics.py` — `match_entries`, `generate_html` (对比工具)
8. `tests/integration_tests/features.py` — 所有 `OverrideDefinitions` (并行组合测试)
9. `torchtitan/experiments/graph_trainer/tests/test_bitwise_deterministic.py` — bitwise 测试模式

### 第 4 步:复现 commit/PR 中的问题 (1-2天)

1. **复现 #3412 (ChunkedCELoss + TP placement)**:在修复前的代码上运行 TP 配置,观察 loss 偏高
2. **复现 batch invariance 问题**:对比 Triton matmul vs cuBLAS deterministic 在不同 batch size 下的 backward 结果
3. **复现 NCCL ring vs tree**:在不同 `NCCL_ALGO` 下运行相同训练,观察确定性差异
4. **复现 MoE SAC recompute 不一致**:在 SAC 下用非确定性 topk,观察梯度差异

### 第 5 步:抽象设计模式 (0.5天)

- 提炼本报告第 7 节的 7 个设计模式
- 评估哪些可直接复用,哪些需要适配
- 重点关注: golden loss 框架、DebugMode tracer、NCCL 确定性控制

### 第 6 步:迁移到自己的训练系统 (持续)

1. 移植 `loss_compare.py` 框架(适配你的日志系统)
2. 移植 `set_determinism` 逻辑(适配你的 mesh 设计)
3. 建立 golden loss 文件和 CI 管线
4. 移植 activation tracer(可直接使用,依赖 DebugMode)
5. 扩展:增加 grad_norm golden,增加跨并行策略矩阵测试

---

## 10. 对自研分布式训练系统的迁移建议

### 10.1 直接可复用的组件

| 组件 | 文件 | 迁移难度 | 依赖 |
|------|------|---------|------|
| TensorBoard loss 提取 + 比较 | `scripts/loss_compare.py` | 低 | tensorboard |
| DebugMode activation tracer | `agent_tooling/numerics_debugging/activation_tracer.py` | 低 | PyTorch DebugMode |
| HTML diff 生成器 | `agent_tooling/numerics_debugging/compare_numerics.py` | 低 | 无 |
| Model/gradient SHA-256 hash | `tests/utils.py:hash_model/hash_gradient` | 低 | 无 |
| NCCL 确定性环境变量 | `distributed/utils.py:set_batch_invariance` | 低 | NCCL |

### 10.2 需要适配的组件

| 组件 | 适配要点 |
|------|---------|
| `set_determinism` | 适配你的 mesh 设计和 seed 传播语义 |
| Golden loss 框架 | 适配你的日志系统和 CI 管线 |
| OverrideDefinitions 测试框架 | 适配你的配置系统 |
| seed checkpoint | 适配你的 checkpoint 系统 |

### 10.3 建议建设顺序

**Phase 1 (1周): 基础设施**
- 移植 `set_determinism` + seed 控制
- 建立 golden loss 比较框架
- 建立第一个 golden baseline (1D FSDP)

**Phase 2 (2周): CI 集成**
- 接入 CI 管线,每 PR 运行 golden 回归
- 增加 grad_norm 比较
- 建立 debugmodel 配置

**Phase 3 (2周): 多并行覆盖**
- 为每种并行组合建立 golden
- 增加容差模型 (bitwise 同硬件,rtol 跨硬件)
- 增加 checkpoint resume loss 连续性验证

**Phase 4 (1周): 调试工具**
- 集成 activation tracer
- 建立 HTML diff 查看流程
- 文档化精度排查 SOP

---

## Appendix A. 检索关键词与命令记录

### 源码搜索关键词 (已执行)

```
accuracy, precision, numerical, correctness, deterministic, determinism, seed,
random, rng, dropout, golden, baseline, expected, regression, loss, gradient,
grad, activation, tensor dump, dump, debug, compare, allclose, rtol, atol,
tolerance, nan, inf, overflow, underflow, fp32, tf32, fp16, bf16, fp8, amp,
loss_scale, grad_scaler, optimizer_state, checkpoint, resume, distributed,
all_reduce, reduce_scatter, all_gather, broadcast, data_parallel, tensor_parallel,
pipeline_parallel, sequence_parallel, expert_parallel, moe, zero, fsdp,
pytest, unit_test, integration_test, batch_invariant, bitwise, hash_model,
hash_gradient, DebugMode, activation_tracer, compare_numerics
```

### Git 搜索命令 (已执行)

```bash
git log --oneline --all --grep="precision"
git log --oneline --all --grep="determin"
git log --oneline --all --grep="golden"
git log --oneline --all --grep="loss"
git log --oneline --all --grep="numerical"
git log --oneline --all --grep="seed"
git log --oneline --all --grep="bf16\|fp16\|fp8\|float8\|tf32"
git log --oneline --all --grep="checkpoint"
git log --oneline --all --grep="gradient\|grad_norm"
git log --oneline --all --grep="accuracy\|correctness\|bitwise"
git log --oneline --all --grep="nan\|NaN\|overflow\|anomaly"
git log --oneline --all --grep="reproducib\|rng\|random\|dropout"
git log --oneline --all --grep="batch.invarian"
git log --oneline --all --grep="all_reduce\|reduce_scatter\|all_gather\|collective"
git log --oneline --all --grep="tensor.parallel\|pipeline.parallel\|expert.parallel"
git log --oneline --all --grep="resume\|mismatch\|diverge\|drift"
git show --stat <commit_hash>  # 对 15+ 关键 commits
```

### 检查过的核心目录

```
torchtitan/config/configs.py ✓
torchtitan/distributed/utils.py ✓
torchtitan/components/loss.py ✓
torchtitan/components/checkpoint.py ✓
torchtitan/components/metrics.py ✓
torchtitan/components/dataloader.py ✓
torchtitan/components/validate.py ✓
torchtitan/components/quantization/ ✓
torchtitan/trainer.py ✓
torchtitan/train.py ✓
torchtitan/tools/profiler.py ✓
torchtitan/tools/logging.py ✓
torchtitan/experiments/graph_trainer/tests/ ✓
torchtitan/experiments/rl/tests/ ✓
torchtitan/experiments/rl/batch_invariant.py ✓
agent_tooling/numerics_debugging/ ✓
scripts/loss_compare.py ✓
scripts/checkpoint_conversion/ ✓
tests/unit_tests/ (全部 .py 文件) ✓
tests/integration_tests/ (全部 .py 文件) ✓
tests/assets/losses/ ✓
tests/utils.py ✓
.github/workflows/ (全部 .yaml 文件) ✓
docs/debugging.md ✓
docs/converging.md ✓
.claude/CLAUDE.md ✓
.claude/rules/ ✓
.claude/skills/validate-numerics/ ✓
.claude/skills/debug-distributed/ ✓
```

---

## Appendix B. 关键文件清单

### 精度控制核心

| 文件 | 角色 |
|------|------|
| `torchtitan/distributed/utils.py` | set_determinism, set_batch_invariance, dist_reduce, clip_grad_norm_ |
| `torchtitan/config/configs.py` | TrainingConfig.dtype, DebugConfig, ActivationCheckpointConfig |
| `torchtitan/components/loss.py` | cross_entropy_loss (fp32 upcast), ChunkedCELoss, GradAccumulator |
| `torchtitan/trainer.py` | train_step, forward_backward_step, loss reduction |
| `torchtitan/components/checkpoint.py` | export_dtype, DCP save/load |
| `torchtitan/distributed/fsdp.py` | disable_fsdp_gradient_division |

### 验证工具

| 文件 | 角色 |
|------|------|
| `scripts/loss_compare.py` | Golden loss 比较框架 (1206行) |
| `agent_tooling/numerics_debugging/activation_tracer.py` | DebugMode activation 捕获 (910行) |
| `agent_tooling/numerics_debugging/compare_numerics.py` | HTML diff 生成 (1151行) |
| `tests/utils.py` | hash_model, hash_gradient |
| `scripts/checkpoint_conversion/numerical_tests_example.py` | HF↔TT KL divergence |
| `scripts/checkpoint_conversion/numerical_tests_qwen3_vl.py` | Multimodal 数值验证 |

### 测试

| 文件 | 角色 |
|------|------|
| `tests/unit_tests/test_set_determinism.py` | Seed 传播 + determinism 设置 |
| `tests/unit_tests/test_loss.py` | Loss 精度 (atol=1e-5, rtol=1e-5) |
| `tests/unit_tests/test_loss_dtensor.py` | DTensor loss (rtol=0/1e-6) |
| `tests/unit_tests/test_activation_checkpoint.py` | AC output/gradient assert_close |
| `tests/unit_tests/test_rope.py` | RoPE fp32 computation (bitwise exact) |
| `tests/unit_tests/test_expert_parallel.py` | EP routing correctness |
| `tests/integration_tests/features.py` | 并行组合 OverrideDefinitions |
| `tests/integration_tests/models.py` | 模型变体测试 |
| `tests/integration_tests/h100.py` | H100 特性 (FP8, async TP) |
| `tests/integration_tests/run_tests.py` | GPU pool 并行测试运行器 |
| `experiments/graph_trainer/tests/test_bitwise_deterministic.py` | Bitwise hash 测试 |
| `experiments/graph_trainer/tests/test_numerics.py` | loss_compare 集成 |
| `experiments/rl/tests/test_bitwise_parity.py` | RL trainer vs vLLM 对齐 |

### Golden 文件

| 文件 | 内容 |
|------|------|
| `tests/assets/losses/llama3_cuda.txt` | Llama3 FSDP8 100步 CUDA |
| `tests/assets/losses/llama3_rocm_mi350x.txt` | Llama3 FSDP8 100步 ROCm |
| `tests/assets/losses/qwen3_moe_cuda.txt` | Qwen3 MoE FSDP8 100步 CUDA |
| `tests/assets/losses/qwen3_moe_rocm_mi350x.txt` | Qwen3 MoE FSDP8 100步 ROCm |
| `tests/assets/losses/sft_debugmodel_cuda.txt` | SFT 10步 CUDA |

### CI 工作流

| 文件 | 角色 |
|------|------|
| `.github/workflows/integration_test_8gpu_features.yaml` | 主要精度回归 CI |
| `.github/workflows/integration_test_8gpu_models.yaml` | 模型功能 CI |
| `.github/workflows/integration_test_8gpu_h100.yaml` | H100 特性 CI |
| `.github/workflows/unit_test_cpu.yaml` | CPU 单元测试 CI |
| `.github/workflows/integration_test_4gpu_rl.yaml` | RL 集成 CI |

---

## Appendix C. 关键 commits / PR / issues 清单

| commit | PR# | 时间 | 标题 | 精度影响 |
|--------|-----|------|------|---------|
| `b697cec4` | #2519 | 2026-03-06 | bitwise loss compare script | 🏗️ 精度基础设施:全精度 loss 比较 |
| `5a1b692d` | #2683系列 | 2026-03-19 | batch-invariant mode for RL | 🏗️ 精度基础设施:NCCL + Triton 确定性 |
| `ad87fad7` | — | 2026-03-23 | Fix backward batch invariance | 🐛 精度修复:Triton → cuBLAS |
| `4984c14d` | #2994 | 2026-04-20 | Fix NCCL ring → tree allreduce | 🐛 精度修复:通信确定性 |
| `903b6c4f` | — | 2026-04-26 | MoE EP loss comparison CI guard | 🏗️ 精度 CI:EP golden |
| `786e26f8` | #2937 | 2026-04-27 | ChunkedCELoss | ✨ 新功能:分块 CE loss |
| `cca3be50` | #3008 | 2026-04-27 | Reproducible training resume | 🐛 精度修复:数据加载 resume |
| `4e48ebec` | #3081 | 2026-04-29 | MoE loss comparison CI guard | 🏗️ 精度 CI:MoE golden |
| `2b935fa3` | #3174 | 2026-04-30 | Qwen3 MoE bitwise tests + weight-tying fix | 🐛 精度修复:梯度 doubling |
| `95ae6a00` | #3196 | 2026-05-04 | ROCm golden regeneration | 🔧 维护:跨硬件 golden |
| `e62ab096` | #3232 | 2026-05-06 | Fix RL loss=0 and logprob=NaN | 🐛 精度修复:NaN |
| `94d5f599` | #3214 | 2026-05-07 | Re-land FlexAttention bitwise tests | 🏗️ 精度测试:FlexAttention |
| `d64eabcc` | #3159 | 2026-05-17 | Full DTensor for Llama3 | ✨ 新功能:全 DTensor,数值等价 |
| `c2a3771a` | #3412 | 2026-05-21 | ChunkedCELoss + TP gradient placement fix | 🐛 精度修复:TP placement |
| `19c567f7` | #3323 | 2026-05-22 | Debug Numerics with DebugMode | 🏗️ 精度工具:activation tracer |
| `7074b056` | #3146 | 2026-05-26 | MoE SAC deterministic ops | 🐛 精度修复:SAC recompute |
| `e99e16c9` | #1646 | 2025-09-16 | RFC: full bf16 training | ✨ 新功能:bf16 训练 dtype |
| `065c2625` | #3452 | 最近 | Remove redundant deterministic call | 🔧 清理 |
| `f39e1245` | #3331 | 最近 | Re-enable FlexAttention bitwise tests | 🏗️ 精度测试:恢复 |

**图例:** 🏗️=基础设施, 🐛=bug 修复, ✨=新功能, 🔧=维护/清理
