# ENV — 真机环境快照（causal-conv1d-mars）

> 环境快照供复现参考；无 IP/凭据/运维信息。

| 项 | 值 |
|---|---|
| GPU | Mars GPU（htcore 架构） |
| SDK | Mars HTHPCC SDK 3.10.2.6（`/opt/hpcc`：htcc / cu-bridge / hc_runtime） |
| 编译器包装 | `$HOME/fa-cudir`（bin/nvcc、bin/gnu → cucc → htcc） |
| Python | 3.12（cp312 wheel） |
| torch | Mars 版 2.13（cp312 构建） |
| 运行时门槛 | `HPCC_PATH` 必须先于任何 causal_conv1d 调用/测试设置（Mars torch `USE_HPCC` 门控，QUICK_START §3） |
| 构建开关 | `CAUSAL_CONV1D_FORCE_BUILD=TRUE`（离线必须，禁止下载预编轮） |
| 资源纪律 | 构建 `taskset -c 0-7 nice -n 10` 限核降优先级；测试 GPU flock 排队（`mars/scripts/wait_gpu_and_test.sh`） |

## wheel 与源码对应关系（在案口径）

既有 wheel（`causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl`）所用源码树与仓内
HEAD 逐字节一致（setup.py/csrc/Python 全文件 md5 核对）；wheel 内 `.so` 与已安装
`.so` md5 一致（setup.py 无 git SHA 戳，对应关系按内容哈希认定）。

换 SDK / torch 世代须复核：cu-bridge flag 翻译表、FORCE_BUILD 口径、HPCC_PATH
门槛、pytest 双口径对比失败集（TF32 关闭口径应恒为 0 failed，新失败即真回归）。
