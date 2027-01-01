# causal-conv1d-mars

[English](README.md)

## 1. 概述

causal-conv1d 是深度可分离因果 Conv1d 的 CUDA 实现与 PyTorch 接口，是 Mamba 系模型的核心
算子之一。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 causal-conv1d 算法与接口，经
cu-bridge 工具链（`nvcc → cucc → htcc`）完成到 hpcc 栈的适配，并已在真实 Mars GPU 上完成
编译与功能验证。

> 上游源：[Dao-AILab/causal-conv1d](https://github.com/Dao-AILab/causal-conv1d)（BSD-3-Clause）。
> 版本线与发布标识见 tags 与 [AGENTS.md](AGENTS.md)。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.7.0 | 当前版本线：纯 CUDA 扩展经 cu-bridge 构建，真卡验证通过 |

## 2. 特性

**支持**：

1. 因果 Conv1d 前向与反向：forward、输入梯度 `dx`、偏置梯度 `dbias` 与 PyTorch 参考一致
   （<1e-6，真卡实测）
2. fp32 / fp16 / bf16；kernel width 2 / 3 / 4；bias、silu/swish 激活、channel-first/last 布局
3. 增量更新（decode）：`causal_conv1d_update`，含环形缓冲 `cache_seqlens` 与
   continuous batching `conv_state_indices`
4. varlen 分段路径：`seq_idx` 前向、varlen `dx`/`dbias`、`causal_conv1d_varlen_states`
   状态提取（Triton kernel 经 hcTriton）

**测试口径说明（非功能缺陷）**：

1. 上游 pytest 默认环境有 81 项 `dweight`（权重梯度）断言失败，根因已实证为**参考侧 TF32
   伪差**：本平台 `cudnn.allow_tf32` 默认开启，参考实现的 `F.conv1d` 反向走 TF32，对精确
   `dweight` 产生 ~2e-3 伪差；kernel 自身与 fp64 精确值一致（≤1.5e-5）
2. 关闭 TF32 后 9485 项全量通过（详见 [AGENTS.md](AGENTS.md) §7 与
   `mars/reports/ops-coverage.md`）

## 3. 功能

核心能力：因果深度可分离 Conv1d 的 train（前向+反向）与 decode（单步增量更新）算子，服务
Mamba/线性注意力系模型的序列卷积层。

**测试覆盖**（本项目涉及的类别；逐项清单见 `mars/reports/`）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 4/4 kernel 路径（fwd / bwd(dx,dweight,dbias) / update / varlen_states），100% | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 6/6 公开 Python API，100%；结构化逐项验证 31/31 | [api-coverage.md](mars/reports/api-coverage.md) |

1. 上游 pytest 门禁，严格口径（TF32 关闭）：**9485/9485 通过**（3888 跳过为参数面互斥
   组合）；默认环境 9404 通过 / 81 失败（参考侧 TF32 伪差，见特性节）
2. 逐项测试数据与方法：[AGENTS.md](AGENTS.md) §6；复现入口：`mars/tests/run_mars_tests.sh`

## 4. 提示词

完整结构化提示词（环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo）见
[mars/PROMPT.md](mars/PROMPT.md)。精简版：

```text
在 Mars GPU 真机完成 causal-conv1d-mars 编译与验证：
1. 环境检测：python3 ≥3.9、htcc/ninja、/opt/hpcc cu-bridge、torch.cuda.is_available()、ht-smi 确认目标 GPU 空闲
2. 取源码：git clone https://github.com/mzyuan-metax/causal-conv1d-mars.git
3. 编译：配置 cu-bridge 环境并 export CAUSAL_CONV1D_FORCE_BUILD=TRUE（见 AGENTS.md），python3 setup.py bdist_wheel -d dist
4. 安装：bash mars/scripts/install_deps.sh && python3 -m pip install --no-index dist/causal_conv1d-*.whl
5. 验证：bash mars/tests/run_mars_tests.sh
```

## 5. 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（Python venv）；完整环境
详细编译/验证/运行步骤见 [mars/QUICK_START.md](mars/QUICK_START.md)，环境快照见
[mars/ENV.md](mars/ENV.md)，细节见 [AGENTS.md](AGENTS.md) §4。

```bash
export CAUSAL_CONV1D_FORCE_BUILD=TRUE   # 离线构建必设
python setup.py bdist_wheel -d dist
```

## 6. 验证

```bash
bash mars/tests/run_mars_tests.sh          # 上游 pytest 门禁 + 结构化功能验证
bash mars/tests/run_mars_tests.sh --quick  # 仅结构化验证（快速冒烟）
```

1. runner 自动设置 `HPCC_PATH` 环境门槛与 GPU flock/等待逻辑；手动跑 pytest 需先 export
   `HPCC_PATH`（见 [mars/QUICK_START.md](mars/QUICK_START.md) §3）
2. 测试条件：Mars GPU 真卡；forward/`dx`/`dbias` 与 PyTorch 参考一致（<1e-6 量级）
3. 默认环境 81 项 `dweight` 失败为参考侧 TF32 伪差（kernel 与 fp64 精确值一致，取证见
   [AGENTS.md](AGENTS.md) §7）；逐项数据在 AGENTS.md §6

## 7. 运行（Demo）

```python
import torch
from causal_conv1d import causal_conv1d_fn

# x: (batch, dim, seqlen)；weight: (dim, width)；width ∈ {2, 3, 4}
x = torch.randn(2, 2048, 1024, dtype=torch.float16, device="cuda", requires_grad=True)
weight = torch.randn(2048, 4, dtype=torch.float32, device="cuda", requires_grad=True)
bias = torch.randn(2048, dtype=torch.float32, device="cuda", requires_grad=True)
out = causal_conv1d_fn(x, weight, bias, activation="silu")
out.sum().backward()   # dx / dweight / dbias
```

前向+反向最小用例（附在案真机结果）见 [mars/samples/](mars/samples/README.md)；
decode 增量更新（`causal_conv1d_update`）与 varlen 状态提取示例见
[mars/PROMPT.md](mars/PROMPT.md)。

## 8. Requirements

1. **硬件**：Mars GPU
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（htcc + cu-bridge 编译链）；驱动随 SDK 环境
3. **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（Mars 构建） | 2.13 | PyPI torch 不可直接替代 |
| triton（Mars 构建） | 3.6 | 可选：仅 `causal_conv1d_varlen_states`（Triton kernel）需要 |
| Python | 3.12（真机基线，≥3.9） | |

依赖清单与精确版本：[mars/DEPS.md](mars/DEPS.md)；安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布，本发布为源码发布（预编译 wheel 可由上述命令构建）；见
[Releases](../../releases) 页。许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause，保留上游
许可与 AUTHORS 署名）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.