# QUICK_START — causal-conv1d-mars

详细编译 / 验证 / 运行步骤（根 README 对应节只保留可复制代码块；约束与取证见
`AGENTS.md`）。

## 1. 环境（cu-bridge 编译链）

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CAUSAL_CONV1D_FORCE_BUILD=TRUE  # 离线必须：禁止下载预编轮，强制源码编译
```

资源提示：CPU 密集（htcc 单翻译单元分钟级）；共享真卡机用
`taskset -c 0-7 nice -n 10` 限核降优先级。cu-bridge 驱动依赖自身目录定位
`conf.json`，`CUDA_HOME` 直接指包装目录本尊，勿把 cucc/nvcc 软链进中转目录。

## 2. 编译构建

```bash
python setup.py bdist_wheel -d dist
# → dist/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
pip install dist/causal_conv1d-*.whl
```

移植形态：纯 CUDA extension 经 cu-bridge（nvcc→cucc→htcc），零源码适配——
cu-bridge 翻译裸 htcc 拒绝的 flag（--expt-relaxed-constexpr、--use_fast_math、
-gencode、--threads）。

## 3. 环境门槛（必守）

跑任何 causal_conv1d 调用/测试前必须 `export HPCC_PATH=/opt/hpcc`（及上面的
LD_LIBRARY_PATH/PATH）。Mars torch 的 `USE_HPCC = bool(os.getenv("HPCC_PATH"))`
（torch._utils_internal）——缺失时 `torch._inductor.config` 不导出 `hpcc`，任何
自定义算子调用触发 `ImportError: cannot import name 'hpcc'`（全量测试失败，
易误判为算子问题）。

## 4. 验证（pytest 双口径）

```bash
# 一键入口（GPU flock 锁 + HPCC 环境自动设置 + pytest 双口径 + 结构化验证）
bash mars/tests/run_mars_tests.sh
bash mars/tests/run_mars_tests.sh --quick   # 仅结构化验证（快速冒烟）

# 手动双口径：
pytest tests/test_causal_conv1d.py -q                      # 默认环境
python -c "import torch; torch.backends.cudnn.allow_tf32=False; import pytest,sys; sys.exit(pytest.main(['tests/test_causal_conv1d.py','-q']))"   # TF32 关闭严格口径（门禁）
python mars/tests/verify_mars_ops.py                       # 结构化 31 项（内部已关 TF32）
```

共享机被外部负载占卡时：`bash mars/scripts/wait_gpu_and_test.sh`（轮询 ht-smi
空闲 + flock，严禁抢卡——抢卡症状 = `htkwCreateQueueBlock ioctl timeout` 反复
重试挂起）。

**双口径判读**（真卡在案记录，AGENTS.md §6）：

| 口径 | 结果 |
|---|---|
| 默认环境（cudnn TF32=True 上游默认） | 9404 passed / 81 failed / 3888 skipped |
| TF32 关闭（严格口径，门禁） | **9485 passed / 0 failed** / 3888 skipped（全量通过） |
| 结构化验证 verify_mars_ops.py | 31/31 PASS（fwd 10 / bwd 6 / update 6 / varlen 4 / 函数 API 5） |

## 5. dweight 定界（调用方须知）

默认环境 81 项失败全部为 `dweight`（权重梯度）断言，**根因 = 参考侧 TF32 伪差**
（2026-12-23 fp64 取证实证，非 kernel 缺陷）：本平台 `cudnn.allow_tf32` 默认
True，上游参考 `causal_conv1d_ref` 的 `F.conv1d` 反向走 TF32（~1e-3 相对精度）
→ 对精确 dweight 产生 ~2e-3 级伪差；kernel dweight 与 fp64 精确值一致
（≤1.5e-5，kernel 精确）。forward/dx/dbias 不受影响。

自研对拍/训练监控若以 `F.conv1d` 反向为参考比较 dweight：需关 TF32
（`torch.backends.cudnn.allow_tf32=False`）或放宽容差至 ~5e-3。

## 6. 运行（Demo）

见 `mars/samples/causal-conv1d-fn/`（前向+反向最小用例；结果引用在案真机记录，
本目录不新增真机运行口径）。
