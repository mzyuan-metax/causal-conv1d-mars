# causal-conv1d-mars

## 概述

causal-conv1d 是深度可分离因果 Conv1d 的 CUDA 实现与 PyTorch 接口，是 Mamba 系模型的
核心算子之一。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 causal-conv1d 算法与接口，
经 cu-bridge 工具链（`nvcc → cucc → htcc`）完成到 hpcc 栈的适配，并已在真实 Mars GPU 上
完成编译与功能验证。

> 上游源：[Dao-AILab/causal-conv1d](https://github.com/Dao-AILab/causal-conv1d)（BSD-3-Clause）。
> **Mars 版本**：`causal-conv1d1.7.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 因果 Conv1d 前向与反向：forward、输入梯度 `dx`、偏置梯度 `dbias` 与 PyTorch 参考
  一致（<1e-6，真卡实测）
- 非 varlen 反向全量通过（上游测试套件 9404 项通过）
- varlen 路径前向与 `dx`/`dbias` 不受精度限制影响

**不支持 / 已知限制**：
- varlen 反向权重梯度 `dweight` 存在精度限制：与参考偏差可达 ~2e-3（绝对），超出测试
  `atol=1e-3`（小幅度权重元素处）；疑似 `--use_fast_math` 归约累加或归约顺序所致，
  已记录为后续项（详见 AGENTS.md）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.7.0 | 当前版本线：纯 CUDA 扩展经 cu-bridge 构建，真卡验证通过 |

## 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（Python venv）；
完整环境与包装目录见 AGENTS.md。

```bash
export CAUSAL_CONV1D_FORCE_BUILD=TRUE   # 离线构建必设
python setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
pytest tests/test_causal_conv1d.py -q
```

测试条件：Mars GPU 真卡；forward/`dx`/`dbias` 与 PyTorch 参考 <1e-6 一致；
varlen 权重梯度精度限制见 [AGENTS.md](AGENTS.md)，逐项测试数据在 AGENTS.md。

## 运行

部署、Demo、模型与算子性能信息见 [AGENTS.md](AGENTS.md)。

## Release 情况

各版本以 tag 发布，本发布为源码发布（预编译 wheel 可由上述命令构建）；
见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause，保留上游许可与 AUTHORS 署名）；
若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.