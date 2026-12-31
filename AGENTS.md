# causal-conv1d-mars（HPCC 栈）

## 1. 仓库概述

Upstream [Dao-AILab/causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) **v1.7.0** source,
verified to compile and run on **Mars HTHPCC (hpcc)** GPUs through the cu-bridge toolchain.
Built against HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12.

> **Mars 版本**：`causal-conv1d1.7.0-hpcc3.10.2.6`。

causal_conv1d is a pure CUDA extension with no vendor-specific fork; on hpcc it builds via
cu-bridge (`nvcc`→`cucc`→`htcc`), which translates the nvcc-only flags
(`--expt-relaxed-constexpr`, `--use_fast_math`, `-gencode`, `--threads`) that bare `htcc` rejects.

分支布局：`main`（当前版本线，孤儿单提交规范）+ tag `v1.7.0`（与上游同名）。
目标栈：hpcc（htcore 架构经 cu-bridge 目标翻译）；wheel 无 `+mars` 戳（上游 setup.py 口径）。

## 2. 迁移规则与工具

零源码适配（上游源码原样，移植工作全部在构建层）；工具与方法见本地技能
`mars-hpcc-causal-conv1d`（本项目口径）、`mars-hpcc-offline-build`（离线真卡编译底座）、
`mars-hpcc-github`（发布规范）。规则明细不赘列。

## 3. 目录结构

| 路径 | 说明 |
|---|---|
| `causal_conv1d/` | Python 包（接口/autograd/varlen states，上游原样） |
| `csrc/` | CUDA kernel 源（fwd/bwd/update，上游原样） |
| `tests/` | 上游 pytest 门禁 + benchmark_determinism_kernels |
| `rocm_patch/` | 上游 ROCm 补丁（本栈不涉及，保留） |
| `mars/` | 移植新增：PROMPT.md / DEPS.md / reports/（覆盖率清单）/ tests/（复现脚本）/ scripts/（install_deps、GPU 排队测试） |

## 4. 构建指南

完整环境（真机）：

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc（cu-bridge）
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CAUSAL_CONV1D_FORCE_BUILD=TRUE  # 离线必须：禁止下载预编轮，强制源码编译

python setup.py bdist_wheel -d dist
# → dist/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
```

资源提示：CPU 密集（htcc 单翻译单元分钟级）；共享真卡机用
`taskset -c 0-7 nice -n 10` 限核降优先级。cu-bridge 驱动依赖自身目录定位 `conf.json`，
`CUDA_HOME` 直接指包装目录本尊，勿把 cucc/nvcc 软链进中转目录。

## 5. 已知问题与规避

- **现象**：测试/推理全量失败，`ImportError: cannot import name 'hpcc' from
  'torch._inductor.config'`（任何 causal_conv1d 自定义算子调用都触发）。
  **原因/规避**：Mars torch 的 `USE_HPCC` 由环境变量 `HPCC_PATH` 判定
  （`torch._utils_internal`: `USE_HPCC = bool(os.getenv("HPCC_PATH"))`）；未设置时
  `torch._inductor.config` 不导出 `hpcc`，torch._dynamo 导入链断裂。**跑测试前必须
  export `HPCC_PATH=/opt/hpcc`**（及 LD_LIBRARY_PATH/PATH，见 §4）；
  `mars/tests/run_mars_tests.sh` 已自动设置。
- **现象**：`htkwCreateQueueBlock ioctl ... timeout` 反复重试、测试挂起。
  **原因/规避**：目标 GPU 卡上有外部负载（其他工作线服务）时抢卡所致——先
  `ht-smi` 确认卡空闲再跑；共享机用 `mars/scripts/wait_gpu_and_test.sh` 排队
  （轮询空闲 + flock 锁），严禁抢卡。
- **现象**：`setup.py` 在无 `CAUSAL_CONV1D_FORCE_BUILD=TRUE` 时尝试下载预编轮失败。
  **规避**：离线环境必设该环境变量。
- **现象**：ssh 长连接跑长测试被中断。
  **规避**：`nohup setsid ... < /dev/null > log 2>&1 &` detached + 轮询日志。

## 6. 验证状态

真卡实测（Mars GPU，HTHPCC SDK 3.10.2.6，torch 2.13 Mars 构建 cp312，
causal_conv1d 1.7.0 本仓 HEAD 源码 FORCE_BUILD 构建，2026-12-23）：

- 上游 pytest 门禁 `tests/test_causal_conv1d.py`：
  - 默认环境（cudnn TF32=True，上游默认）：**9404 passed / 81 failed / 3888 skipped**
    （64.75s）；81 项失败全部为 `dweight` 断言，根因=参考侧 TF32 伪差（§7），
    非 kernel 缺陷
  - TF32 关闭（`torch.backends.cudnn.allow_tf32=False`，严格口径）：
    **9485 passed / 0 failed / 3888 skipped**（59.67s）——**全量通过**
- forward、`dx`、`dbias` 与 PyTorch 参考一致（<1e-6 量级；bf16 在测试容差内）
- 非 varlen 反向（`dx`/`dweight`/`dbias`）全量通过；确定性模式
  （`torch.use_deterministic_algorithms(True)`）反向逐位可复现
- **dweight 精度取证（fp64 精确值对拍）**：kernel `dweight` 与 fp64 精确值一致
  （≤1.5e-5，fp32 舍入级）；上游参考 `causal_conv1d_ref`（F.conv1d 反向，TF32）
  对精确值偏差 ~2e-3——偏差在参考侧（§7）
- `causal_conv1d_varlen_states`（Triton kernel 经 hcTriton）与参考逐位相等
- `causal_conv1d_update`（含 cache_seqlens 环形缓冲 / conv_state_indices 批内选行）
  与参考一致、conv_state 原地更新逐位一致
- 结构化逐项验证（`mars/tests/verify_mars_ops.py`，TF32 关闭口径）：
  **31/31 PASS**（fwd 10 项 / bwd 6 项 / update 6 项 / varlen 4 项 / 函数 API 5 项，
  含 fp32/fp16/bf16 × width 2/3/4 × bias/silu/布局/initial+final_states/seq_idx 参数面）

### 测试覆盖明细

- 算子覆盖率清单：`mars/reports/ops-coverage.md`（4/4 kernel 路径，覆盖率 100%；
  dweight 参考侧 TF32 伪差取证单列）
- 函数 API 覆盖率清单：`mars/reports/api-coverage.md`（6/6，支持率 100%）
- 复现入口：`mars/tests/run_mars_tests.sh`（一键：pytest 门禁 + 结构化验证，
  内含 GPU flock 锁与等待逻辑 `mars/scripts/wait_gpu_and_test.sh`）；
  单跑结构化验证 `mars/tests/verify_mars_ops.py`（条件见文件头注释）
- wheel 与源码对应关系：既有 wheel（`causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl`，
  2026-12-17 构建）所用源码树与本仓 HEAD **逐字节一致**（setup.py/csrc/Python 全文件
  md5 核对）；wheel 内 `.so` 与已安装 `.so` md5 一致（setup.py 无 git SHA 戳，
  对应关系按内容哈希认定）

## 7. 已知限制 / 边界

### 上游测试 dweight 断言失败 = 参考侧 TF32 伪差（根因已实证，非 kernel 缺陷）

**现象**：上游 pytest 默认环境 81 项失败，全部为 `dweight`（权重梯度）断言：
63 项 `test_causal_conv1d_varlen` + 18 项 `test_causal_conv1d`（fp32 + seqlen=1 +
channel_last 角落）。偏差 ~2e-3–3.4e-3（绝对），超出测试 `atol=1e-3`（小幅值权重元素处）。

**根因（2026-12-23 fp64 取证实证）**：本平台 `torch.backends.cudnn.allow_tf32` 默认
`True`，上游参考实现 `causal_conv1d_ref` 的 `F.conv1d` 反向（grad_weight）走 **TF32**
（~1e-3 相对精度）→ 对精确 `dweight` 产生 ~2e-3 级伪差。三方对拍：

| 对比 | 偏差 |
|---|---|
| kernel `dweight` vs fp64 精确值 | **≤1.5e-5（fp32 舍入级，kernel 精确）** |
| 上游参考 `causal_conv1d_ref` vs fp64 精确值 | ~2e-3（**参考侧伪差**） |
| 关闭 TF32 后 kernel vs 参考 | ≤2.3e-5（一致） |

**结论/口径**：kernel `dweight` 精确，无精度缺陷；失败仅因测试 oracle（F.conv1d 反向）
在本平台默认 TF32 下降级。严格对拍口径=先 `torch.backends.cudnn.allow_tf32=False`
（`mars/tests/verify_mars_ops.py` 与 `run_mars_tests.sh` 第 [2/3] 段已内置）；关闭后
pytest **9485/0/3888 全量通过**。旧假设（kernel `--use_fast_math` 累加误差）**已排除**。

**调用方须知**：自研对拍/训练监控若以 `F.conv1d` 反向为参考比较 `dweight`，需关 TF32
或放宽容差至 ~5e-3，否则会把精确的 kernel 误判为有误差。

其余无已知限制：无硬件门控缺口、无编译器缺口、无有意裁剪。

## 8. 相关技能

`mars-hpcc-causal-conv1d`（本项目验证口径）、`mars-hpcc-offline-build`（离线真卡编译）、
`mars-hpcc-github`（发布规范）。

## 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-31 | 全树红线 + `--text`（README 对齐文档分支推送前） | `docs/readme-align-105`（README.md / README_CN.md / commit message） | AUDIT PASS | 零真命中；README 中 `mzyuan-metax` clone URL=自有 org 白名单、`HTHPCC SDK ≥ 3.10.2.6`=最低约束豁免（判例库在案），均免清 | 无需处理 |

## License

Preserves the upstream license — see [`LICENSE`](LICENSE).
