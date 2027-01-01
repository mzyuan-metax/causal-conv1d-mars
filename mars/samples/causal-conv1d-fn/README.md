# 案例：causal_conv1d_fn 前向 + 反向最小用例

## 入口

```bash
# 前置：HPCC_PATH 环境门槛 + FORCE_BUILD 构建的 wheel（mars/QUICK_START.md §2–§3）
python mars/samples/causal-conv1d-fn/sample_causal_conv1d.py
# 预期输出：fp16/bf16/fp32 × width 2/3/4 逐行 [OK] + ALL PASS
```

## 内容

- `sample_causal_conv1d.py`：`causal_conv1d_fn`（silu 激活 + bias）前向与反向
  （dx/dweight/dbias）vs 参考实现 `causal_conv1d_ref` 对拍；TF32 关闭严格口径，
  容差与上游 `tests/test_causal_conv1d.py` 一致。

## 在案真机结果（引用，不在本案例重复运行口径）

| 项 | 结果 | 出处 |
|---|---|---|
| 结构化逐项验证（同参数面全集） | **31/31 PASS**（fwd 10 / bwd 6 / update 6 / varlen 4 / 函数 API 5） | AGENTS.md §6；`mars/tests/verify_mars_ops.py` |
| 上游 pytest（TF32 关闭严格口径） | **9485 passed / 0 failed** / 3888 skipped | AGENTS.md §6 |
| 前向时延基线（B1/D2048/L4096/W4 bf16） | 中位 **0.073 ms** | `mars/PERF.md` |
| dweight 定界 | kernel 与 fp64 精确值一致（≤1.5e-5）；默认环境 81 项失败 = 参考侧 TF32 伪差 | AGENTS.md §7；`mars/QUICK_START.md` §5 |

真卡条件：Mars GPU / SDK 3.10.2.6 / torch 2.13 Mars cp312（2026-12-23 实测口径，
详见 `mars/ENV.md`）。
