# causal-conv1d-mars 安装与运行提示词

> 结构化提示词：环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo。
> 仓库维护约定与真机细节见 [AGENTS.md](../../AGENTS.md)。

## 1. 环境检测

```bash
python3 --version                       # 需 ≥ 3.9（真机 cp312）
which htcc ninja make                   # HTHPCC 工具链 + 构建工具
ls /opt/hpcc/bin/cucc /opt/hpcc/tools/cu-bridge   # SDK 与 cu-bridge 编译链
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
ht-smi | tail -14                       # 确认目标 GPU 空闲（共享机纪律）
```

## 2. 下载源码

```bash
git clone https://github.com/mzyuan-metax/causal-conv1d-mars.git
cd causal-conv1d
```

## 3. 编译

```bash
# cu-bridge 编译链（nvcc/gnu → cucc → htcc）；完整环境变量见 AGENTS.md §Build
export CUDA_HOME=$HOME/fa-cudir
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CAUSAL_CONV1D_FORCE_BUILD=TRUE   # 离线必须：强制源码编译

python3 setup.py bdist_wheel -d dist
# → dist/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
```

共享真卡机编译建议限核降优先级：`taskset -c 0-7 nice -n 10 python3 setup.py bdist_wheel -d dist`。

## 4. 安装

```bash
bash mars/scripts/install_deps.sh        # Python 依赖（离线感知：优先本地 wheelhouse）
python3 -m pip install --no-index dist/causal_conv1d-*.whl
```

## 5. 运行 Demo

```bash
python3 - <<'EOF'
import torch
from causal_conv1d import causal_conv1d_fn

# x: (batch, dim, seqlen)；weight: (dim, width)；width ∈ {2, 3, 4}
x = torch.randn(2, 2048, 1024, dtype=torch.float16, device="cuda", requires_grad=True)
weight = torch.randn(2048, 4, dtype=torch.float32, device="cuda", requires_grad=True)
bias = torch.randn(2048, dtype=torch.float32, device="cuda", requires_grad=True)

out = causal_conv1d_fn(x, weight, bias, activation="silu")   # (2, 2048, 1024)
out.sum().backward()                                          # dx/dweight/dbias
print(out.shape, x.grad.shape, weight.grad.shape)
EOF

# 增量更新（decode 场景，conv_state 原地滚动）
python3 - <<'EOF'
import torch
from causal_conv1d import causal_conv1d_update

x = torch.randn(8, 2048, 1, dtype=torch.float16, device="cuda")
conv_state = torch.randn(8, 2048, 8, dtype=torch.float16, device="cuda")  # state_len >= width-1
weight = torch.randn(2048, 4, dtype=torch.float32, device="cuda")
out = causal_conv1d_update(x, conv_state, weight, activation="silu")
print(out.shape)   # (8, 2048, 1)
EOF
```

## 6. 测试门禁

```bash
bash mars/tests/run_mars_tests.sh          # 上游 pytest 全量 + 结构化功能验证
bash mars/tests/run_mars_tests.sh --quick  # 仅结构化验证（快速冒烟）
```

测试条件：Mars GPU 真卡 + HTHPCC SDK（htcc/cu-bridge 编译链）；
共享机 GPU 访问须经锁（见 `mars/tests/run_mars_tests.sh` 文件头）。
