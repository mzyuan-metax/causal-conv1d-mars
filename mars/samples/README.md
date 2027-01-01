# samples/ — demo 案例总述（causal-conv1d-mars）

一案例一文件夹（入口脚本 / 结果说明 / README）。本仓案例的结果均引用**在案真机
记录**（AGENTS.md §6 / PERF.md / reports/），samples/ 本身不新增真机运行口径。

| 案例 | 内容 | 在案结果引用 |
|---|---|---|
| `causal-conv1d-fn/` | `causal_conv1d_fn` 前向 + 反向最小用例（fp16/bf16/fp32 × width 2/3/4 × bias/silu 参数面口径） | 结构化验证 31/31 PASS；pytest TF32 关闭口径 9485/0 全量通过（AGENTS.md §6）；前向时延中位 0.073 ms（PERF.md） |

运行前置：`HPCC_PATH` 环境门槛 + FORCE_BUILD 构建的 wheel（见
`mars/QUICK_START.md` §2–§3）。
