# causal-conv1d-mars 构建与验证（HPCC 栈）

Upstream [Dao-AILab/causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) **v1.7.0** source,
verified to compile and run on **Mars HTHPCC (hpcc)** GPUs through the cu-bridge toolchain.
Built against HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12.

causal_conv1d is a pure CUDA extension with no vendor-specific fork; on hpcc it builds via
cu-bridge (`nvcc`→`cucc`→`htcc`), which translates the nvcc-only flags
(`--expt-relaxed-constexpr`, `--use_fast_math`, `-gencode`, `--threads`) that bare `htcc` rejects.


> **Mars 版本**：`causal-conv1d1.7.0-hpcc3.10.2.6`。

## Build

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export CAUSAL_CONV1D_FORCE_BUILD=TRUE

python setup.py bdist_wheel -d dist
# → dist/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
```

## Real-card verification (Mars X201)

```bash
pytest tests/test_causal_conv1d.py -q
# 9404 passed, 81 failed, 3888 skipped
```

Forward output, input gradient (`dx`) and bias gradient (`dbias`) match the PyTorch
reference to `<1e-6`.

### Known limitation: varlen weight-gradient precision

The 81 failures are all `test_causal_conv1d_varlen`. The variable-length backward
**weight gradient (`dweight`)** differs from the reference by up to `~2e-3` (absolute),
which exceeds the test's `atol=1e-3` on small-magnitude weight elements. `forward`,
`dx` and `dbias` are unaffected (`<1e-6`), and the non-varlen backward passes.

Suspected source: `--use_fast_math` accumulation in the varlen reduction, or htcore
reduction ordering. Fix direction: inspect the varlen backward `dweight` accumulation
(possibly disable `--use_fast_math` for that kernel). Tracked as a follow-up.

## License

Preserves the upstream license — see [`LICENSE`](LICENSE).