# causal-conv1d-mars 算子覆盖率清单（ops-coverage）

> 覆盖类别：**算子**（GPU kernel / 计算原语）。本项目为纯 CUDA extension 算子库，
> 不涉及 CLI / 服务 API / Web 界面，故不建对应清单文件。
>
> **覆盖率 = 支持数 /（支持 + 不支持）总数 = 4 / 4 = 100%**
> （4 条算子路径全部支持并真卡验证通过；上游测试 81 项 dweight 断言失败已取证为
> **参考侧 TF32 伪差**（kernel 与 fp64 精确值一致），单列于下。）
>
> 验证环境：Mars GPU 真卡（air-gapped），HTHPCC SDK 3.10.2.6，torch 2.13（Mars 构建，cp312），
> causal_conv1d 1.7.0（本仓 HEAD 源码 `CAUSAL_CONV1D_FORCE_BUILD=TRUE` 构建）。
> 验证入口：`mars/tests/run_mars_tests.sh`（上游 pytest 门禁 + `mars/tests/verify_mars_ops.py` 结构化逐项）。

## 支持清单

| # | 算子 / kernel | 说明 | 验证方式 / 结果 |
|---|---|---|---|
| 1 | `causal_conv1d_fwd`（前向） | 因果深度可分离 Conv1d 前向；支持 fp32/fp16/bf16、width∈{2,3,4}、bias、silu/swish 激活、channel-first/last 布局、`seq_idx`（varlen 分段）、`initial_states`/`return_final_states`/`final_states_out`。源：`csrc/causal_conv1d_fwd.cu` | pytest `test_causal_conv1d`（前向 vs `causal_conv1d_ref`，全参数面）+ verify `fwd-*`/`fwd-seq-idx`/`fwd-initial+final-states`；前向输出与参考一致（fp32/fp16 <1e-6 量级，bf16 在容差内）。**通过** |
| 2 | `causal_conv1d_bwd`（反向） | 一次调用计算 `dx`/`dweight`/`dbias`（及 `dinitial_states`）；非 varlen 路径。源：`csrc/causal_conv1d_bwd.cu` | pytest `test_causal_conv1d` 反向段 + verify `bwd-*`/`bwd-no-bias`/`bwd-initial-states`/`bwd-deterministic`；`dx`/`dbias` 与参考 <1e-6，非 varlen `dweight` 满足 (1e-3,1e-3)；确定性模式（`torch.use_deterministic_algorithms(True)`）逐位可复现。**通过** |
| 3 | `causal_conv1d_update`（增量更新） | decode 场景单步因果卷积更新；`conv_state` 原地滚动，支持 `cache_seqlens`（环形缓冲）、`conv_state_indices`（continuous batching 批内选行）、2D/3D 输入、silu。源：`csrc/causal_conv1d_update.cu` | pytest `test_causal_conv1d_update` / `_with_batch_gather` / `_with_padding` + verify `update-*`（含 gather 未选行不变、选行状态逐位一致）；输出与 `causal_conv1d_update_ref` 一致、`conv_state` 原地更新逐位一致。**通过** |
| 4 | `causal_conv1d_varlen_states`（varlen 状态提取，Triton kernel） | 从 packed varlen 序列 `x:(total_tokens,dim)` 按 `cu_seqlens` 提取每序列末尾 `state_len` 个元素为状态；经 hcTriton 编译。源：`causal_conv1d/causal_conv1d_varlen.py` | pytest `test_causal_conv1d_get_states` + verify `varlen-states API`；与 `causal_conv1d_varlen_states_ref` **逐位相等**。**通过** |

## varlen 前向/反向（`seq_idx` 路径，归入算子 1/2 的变体）

| 路径 | 说明 | 结果 |
|---|---|---|
| varlen 前向 | `causal_conv1d_fn(..., seq_idx=...)` 分段因果前向 | pytest `test_causal_conv1d_varlen` 前向段 + verify `varlen-*`；与分段参考一致。**通过** |
| varlen `dx` / `dbias` | varlen 反向输入梯度 / 偏置梯度 | verify `varlen-*`；`dx`/`dbias` 与参考一致。**通过** |
| varlen `dweight` | varlen 反向**权重梯度** | kernel 与 fp64 精确值一致（≤1.5e-5）；默认环境参考侧 TF32 伪差 ~2e-3，取证见下节 |

## 已知限制与取证（非"不支持"）

### 上游 pytest 默认环境 81 项 dweight 断言失败 = 参考侧 TF32 伪差（根因已实证）

- **现象**：默认环境（`cudnn.allow_tf32=True`）上游 pytest 81 项失败，全部为
  `dweight`（权重梯度）断言：63 项 `test_causal_conv1d_varlen` + 18 项
  `test_causal_conv1d`（fp32 + seqlen=1 + channel_last 角落）。偏差 ~2e-3–3.4e-3
  （绝对），超出测试 `atol=1e-3`（小幅值权重元素处）。`forward`/`dx`/`dbias` 不受影响。
- **根因（2026-12-23 fp64 三方对拍取证）**：本平台 `torch.backends.cudnn.allow_tf32`
  默认 `True`，上游参考实现 `causal_conv1d_ref` 的 `F.conv1d` 反向（grad_weight）走
  **TF32**（~1e-3 相对精度）→ 对精确 `dweight` 产生 ~2e-3 级伪差：

  | 对比 | 偏差 |
  |---|---|
  | kernel `dweight` vs fp64 精确值 | **≤1.5e-5（fp32 舍入级，kernel 精确）** |
  | 上游参考 `causal_conv1d_ref` vs fp64 精确值 | ~2e-3（参考侧伪差） |
  | 关闭 TF32 后 kernel vs 参考 | ≤2.3e-5（一致） |

- **结论**：kernel `dweight` 精确，无精度缺陷；失败仅因测试 oracle 在本平台默认
  TF32 下降级。旧假设（kernel `--use_fast_math` 累加误差 / htcore 归约顺序）**已排除**。
- **口径/规避**：严格对拍先 `torch.backends.cudnn.allow_tf32=False`
  （`mars/tests/verify_mars_ops.py` 与 `mars/tests/run_mars_tests.sh` 已内置）；
  关闭后 pytest **9485 passed / 0 failed / 3888 skipped 全量通过**。
  调用方自研对拍若以 `F.conv1d` 反向为参考比较 `dweight`，需关 TF32 或放宽容差至 ~5e-3。

## 不支持清单

无。本项目为纯算子库，4 条算子路径（fwd / bwd / update / varlen_states）全部支持并真卡
验证通过；无硬件门控缺口、无编译器缺口、无有意裁剪。上游测试的 81 项 dweight 断言失败
已取证为参考侧 TF32 伪差（见上），kernel 侧无失败项。
