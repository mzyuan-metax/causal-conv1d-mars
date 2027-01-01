# causal-conv1d-mars

[中文版](README_CN.md)

## 1. Overview

causal-conv1d is a CUDA implementation of depthwise-separable causal Conv1d with a PyTorch
interface, and one of the core operators of Mamba-style models. This repository is its Mars
HTHPCC (hpcc) source port: the algorithm and interface of causal-conv1d are kept intact,
adapted to the hpcc stack through the cu-bridge toolchain (`nvcc → cucc → htcc`), and built
and functionally verified on a real Mars GPU.

> Upstream: [Dao-AILab/causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) (BSD-3-Clause).
> Version line and release identity: see tags and [AGENTS.md](AGENTS.md).

### Version

| Branch | Version | Highlights |
|---|---|---|
| `main` | 1.7.0 | Current version line: pure CUDA extension built via cu-bridge, verified on real hardware |

## 2. Features

**Supported**:

1. Causal Conv1d forward and backward: `forward`, input gradient `dx`, and bias gradient
   `dbias` match the PyTorch reference (<1e-6, measured on a real GPU)
2. fp32 / fp16 / bf16; kernel width 2 / 3 / 4; bias, silu/swish activation, and
   channel-first/last layouts
3. Incremental update (decode): `causal_conv1d_update`, including the ring-buffer
   `cache_seqlens` and continuous-batching `conv_state_indices`
4. Varlen segmented path: `seq_idx` forward, varlen `dx`/`dbias`, and
   `causal_conv1d_varlen_states` state extraction (Triton kernel via hcTriton)

**Test-criteria note (not a functional defect)**:

1. In the default environment, 81 upstream pytest `dweight` (weight-gradient) assertions
   fail; the root cause is proven to be a **reference-side TF32 artifact**: on this platform
   `cudnn.allow_tf32` is enabled by default, so the reference implementation's `F.conv1d`
   backward runs in TF32 and shows ~2e-3 deviation against the exact `dweight`; the kernel
   itself matches the fp64 exact value (≤1.5e-5)
2. With TF32 disabled, all 9485 tests pass (details: [AGENTS.md](AGENTS.md) §7 and
   `mars/reports/ops-coverage.md`)

## 3. Functionality

Core capabilities: train (forward + backward) and decode (single-step incremental update)
operators for causal depthwise-separable Conv1d, serving the sequence-convolution layers of
Mamba / linear-attention models.

**Test coverage** (categories this project covers; itemized lists in `mars/reports/`):

| Coverage category | Coverage | List |
|---|---|---|
| Operators | 4/4 kernel paths (fwd / bwd(dx,dweight,dbias) / update / varlen_states), 100% | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 6/6 public Python APIs, 100%; structured checks 31/31 | [api-coverage.md](mars/reports/api-coverage.md) |

1. Upstream pytest gate, strict criterion (TF32 off): **9485/9485 passed** (3888 skipped are
   mutually exclusive parameter combinations); default environment 9404 passed / 81 failed
   (reference-side TF32 artifact, see Features)
2. Itemized test data and method: [AGENTS.md](AGENTS.md) §6; reproduction entry point:
   `mars/tests/run_mars_tests.sh`

## 4. Prompt

Full structured prompt (environment check → source download → build → install → run Demo):
[mars/PROMPT.md](mars/PROMPT.md). Compact version:

```text
Build and verify causal-conv1d-mars on a real Mars GPU machine:
1. Check environment: python3 >= 3.9, htcc/ninja, /opt/hpcc cu-bridge,
   torch.cuda.is_available(), target GPU idle per ht-smi
2. Get source: git clone https://github.com/mzyuan-metax/causal-conv1d-mars.git
3. Build: set up the cu-bridge environment and export CAUSAL_CONV1D_FORCE_BUILD=TRUE
   (see AGENTS.md), then python3 setup.py bdist_wheel -d dist
4. Install: bash mars/scripts/install_deps.sh &&
   python3 -m pip install --no-index dist/causal_conv1d-*.whl
5. Verify: bash mars/tests/run_mars_tests.sh
```

## 5. Build

Prerequisites: HPCC SDK (`htcc` + `tools/cu-bridge`) and a Mars build of PyTorch (Python
venv); full build/verify/run steps: [mars/QUICK_START.md](mars/QUICK_START.md),
environment snapshot: [mars/ENV.md](mars/ENV.md), details: [AGENTS.md](AGENTS.md) §4.

```bash
export CAUSAL_CONV1D_FORCE_BUILD=TRUE   # required for offline builds
python setup.py bdist_wheel -d dist
```

## 6. Verification

```bash
bash mars/tests/run_mars_tests.sh          # upstream pytest gate + structured checks
bash mars/tests/run_mars_tests.sh --quick  # structured checks only (quick smoke)
```

1. The runner sets up the `HPCC_PATH` environment gate and the GPU flock/wait logic
   automatically; for manual pytest runs, export `HPCC_PATH` first (see
   [mars/QUICK_START.md](mars/QUICK_START.md) §3)
2. Test condition: real Mars GPU; forward/`dx`/`dbias` match the PyTorch reference
   (<1e-6 magnitude)
3. The 81 default-environment `dweight` failures are reference-side TF32 artifacts (the
   kernel matches the fp64 exact value; forensics: [AGENTS.md](AGENTS.md) §7); itemized
   data: AGENTS.md §6

## 7. Run (Demo)

```python
import torch
from causal_conv1d import causal_conv1d_fn

# x: (batch, dim, seqlen); weight: (dim, width); width in {2, 3, 4}
x = torch.randn(2, 2048, 1024, dtype=torch.float16, device="cuda", requires_grad=True)
weight = torch.randn(2048, 4, dtype=torch.float32, device="cuda", requires_grad=True)
bias = torch.randn(2048, dtype=torch.float32, device="cuda", requires_grad=True)
out = causal_conv1d_fn(x, weight, bias, activation="silu")
out.sum().backward()   # dx / dweight / dbias
```

Minimal forward + backward sample (with recorded real-GPU results):
[mars/samples/](mars/samples/README.md). Decode incremental update
(`causal_conv1d_update`) and varlen state extraction examples:
[mars/PROMPT.md](mars/PROMPT.md).

## 8. Requirements

1. **Hardware**: Mars GPU
2. **Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (htcc + cu-bridge toolchain); the driver
   ships with the SDK environment
3. **Key dependencies**:

| Dependency | Version | Notes |
|---|---|---|
| torch (Mars build) | 2.13 | PyPI torch is not a drop-in replacement |
| triton (Mars build) | 3.6 | Optional: only needed by `causal_conv1d_varlen_states` (Triton kernel) |
| Python | 3.12 (real-machine baseline, ≥3.9) | |

Dependency list and exact versions: [mars/DEPS.md](mars/DEPS.md); installer:
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh) (offline-aware).

## 9. Release Status

Each version is published as a tag; this release is source-only (prebuilt wheels can be
built with the commands above); see the [Releases](../../releases) page.
License and citation: see [LICENSE](LICENSE) (BSD-3-Clause, preserves the upstream license
and AUTHORS attribution); if this work helps your research, please cite the original work.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.