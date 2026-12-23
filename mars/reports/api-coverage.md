# causal-conv1d-mars 函数 API 覆盖率清单（api-coverage）

> 覆盖类别：**函数 API**（Python 对外接口）。本项目无 CLI / 服务 / Web 界面。
>
> **覆盖率 = 支持数 /（支持 + 不支持）总数 = 6 / 6 = 100%**
>
> 验证环境同 `ops-coverage.md`（Mars GPU 真卡，causal_conv1d 1.7.0）。
> 验证入口：`mars/tests/verify_mars_ops.py`（逐项）+ `tests/test_causal_conv1d.py`（上游全参数面）。
> 2026-12-23 实测：结构化验证 **31/31 PASS**（含本清单 6 项 API 的参数面与边界行为）；
> 上游 pytest TF32 关闭口径 **9485/9485 通过**（默认环境 81 项 dweight 失败为参考侧
> TF32 伪差，取证见 `ops-coverage.md`）。

## 支持清单

| # | API | 签名要点 | 验证方式 / 结果 |
|---|---|---|---|
| 1 | `causal_conv1d_fn` | `(x, weight, bias=None, seq_idx=None, initial_states=None, return_final_states=False, final_states_out=None, activation=None)`；autograd Function，支持 `dx`/`dweight`/`dbias`/`dinitial_states` 反向 | verify `fwd-*`（fp32/fp16/bf16 × width 2/3/4 × bias × silu × channel-last × initial/final-states）+ `bwd-*` + `api-final-states-out` + pytest `test_causal_conv1d` 全参数面；前向/梯度与 `causal_conv1d_ref` 一致。**通过** |
| 2 | `causal_conv1d_update` | `(x, conv_state, weight, bias=None, activation=None, cache_seqlens=None, conv_state_indices=None)`；decode 单步更新，`conv_state` 原地滚动 | verify `update-basic-fp16/fp32`、`update-cache-seqlens`（环形缓冲）、`update-batch-gather`（选行/未选行不变）、`update-seqlen4/5` + pytest `test_causal_conv1d_update*`；与 `causal_conv1d_update_ref` 一致。**通过** |
| 3 | `causal_conv1d_varlen_states` | `(x:(total_tokens,dim), cu_seqlens, state_len) -> (batch, dim, state_len)`；Triton kernel（hcTriton），仅前向 | verify `varlen-states API` + pytest `test_causal_conv1d_get_states`；与参考**逐位相等**。**通过** |
| 4 | `causal_conv1d_ref` | 参考实现（纯 PyTorch `F.conv1d` 语义，含 seq_idx/initial_states/final_states/activation 全参数） | 作为 #1/#2 全部对比的 oracle 贯穿使用；自身与 `F.conv1d` 语义一致（上游测试基准）。**通过** |
| 5 | `causal_conv1d_update_ref` | update 参考实现（含环形缓冲 `cache_seqlens` 语义） | 作为 #2 对比 oracle + 原地状态一致性断言。**通过** |
| 6 | `causal_conv1d_varlen_states_ref` | varlen states 参考实现 | 作为 #3 对比 oracle（逐位相等）。**通过** |

## 边界行为验证

| 项 | 结果 |
|---|---|
| 非法 `activation`（非 None/silu/swish）抛 `NotImplementedError` | verify `api-invalid-activation` **通过** |
| `seq_idx` 与 `return_final_states` 互斥（上游 assert） | 上游契约保留（`CausalConv1dFn.forward` assert） |
| `final_states_out` 仅 channel-last 布局支持（上游 assert） | 上游契约保留；verify `api-final-states-out` 验证写出路径 |
| `__version__` 导出（"1.7.0"） | verify `api-version/torch-env` **通过** |

## 不支持清单

无。上游 `causal_conv1d` 1.7.0 公开 Python API 面（`causal_conv1d/__init__.py` 导出 +
varlen 模块）全部支持；无裁剪、无门控缺口。
