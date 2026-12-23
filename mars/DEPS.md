# causal-conv1d-mars 依赖清单（C++/Python 混合项目）

> 单一事实源：本文件 + `mars/scripts/install_deps.sh`。
> 上游已有依赖声明（`setup.py` install_requires / `pyproject.toml` build-system）保留在原位。
> 真机验证基线：HTHPCC SDK 3.10.2.6，torch 2.13（Mars 构建，cp312）。

## 软件栈门槛

| 组件 | 版本 | 说明 |
|---|---|---|
| HTHPCC SDK | ≥ 3.10.2.6（验证基线 3.10.2.6） | `htcc` 编译器、`cu-bridge`（`nvcc`/`gnu` → `cucc`）、htgpu_llvm 运行时 |
| Mars 版 PyTorch | 2.13（Mars 构建，cp312） | torch.cuda 映射 hc_runtime；PyPI torch 不可直接替代 |
| Python | ≥ 3.9（真机 cp312） | 上游 `python_requires=">=3.9"` |
| gcc/g++ | — | 宿主 C++ 编译（cu-bridge 下游） |
| ninja | — | setup.py 并行构建后端（install_requires 已含） |

## Python 依赖（pip）

| 包 | 版本 | 必选 | 说明 |
|---|---|---|---|
| torch | 2.13（Mars 构建） | 运行 | 见上；install_requires 已含 |
| packaging | — | 构建 | 版本解析（install_requires 已含） |
| ninja | — | 构建 | 并行后端（install_requires 已含） |
| triton | 3.6（Mars 构建） | 可选 | 仅 `causal_conv1d_varlen_states`（Triton kernel）需要；主路径 `causal_conv1d_fn`/`causal_conv1d_update` 不依赖 |
| einops | — | 测试 | 上游 `tests/test_causal_conv1d.py` 使用 |
| pytest | — | 测试 | 测试门禁运行器 |

> 快速安装（与 install_deps.sh 一致）：
> `pip install packaging ninja einops pytest`
> 离线真卡机：`pip install --no-index --find-links <wheelhouse> packaging ninja einops pytest`。
> torch/triton 使用 Mars HTHPCC 构建版本，随构建环境预装，不走 PyPI。

## 编译环境（真机构建口径）

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc（cu-bridge）
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CAUSAL_CONV1D_FORCE_BUILD=TRUE  # 离线必须：禁止下载预编轮，强制源码编译
```

编译为 CPU 密集步骤（单 `.cu` 翻译单元 htcc 编译分钟级）；共享真卡机建议
`taskset -c <核范围> nice -n 10` 限核降优先级。
