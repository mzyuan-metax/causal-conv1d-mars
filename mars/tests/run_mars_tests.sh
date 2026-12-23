#!/usr/bin/env bash
# =============================================================================
# mars/tests/run_mars_tests.sh — causal-conv1d-mars 真卡测试一键运行（包装）
#
# 内容：
#   1) GPU 锁获取（flock fd 锁，共享真卡机纪律）
#   2) 上游 pytest 门禁：tests/test_causal_conv1d.py（全参数面）
#      - 默认环境（cudnn TF32=True，上游默认）：81 项 dweight 断言失败为预期
#        （参考侧 TF32 伪差，非 kernel 缺陷，见 AGENTS.md §7；记录性运行）
#      - TF32 关闭：严格门禁，预期 0 failed（退出码计入）
#   3) 结构化功能验证：mars/tests/verify_mars_ops.py（算子/API 逐项，TF32 关闭口径）
#
# 运行条件：
#   - Mars GPU 真卡（air-gapped）；Python 环境已装 causal_conv1d（本仓 HEAD
#     FORCE_BUILD 构建）+ Mars 栈 torch/triton
#   - HPCC 运行环境：脚本自动 export HPCC_PATH（默认 /opt/hpcc）等——
#     torch 的 USE_HPCC 由 HPCC_PATH 判定，缺失时自定义算子调用会 ImportError
#   - GPU 锁文件存在或可创建（默认 /home/test/.gpu-test.lock）
#
# 用法（真机）：
#   bash mars/tests/run_mars_tests.sh            # pytest 门禁 + 结构化验证
#   bash mars/tests/run_mars_tests.sh --quick    # 仅结构化验证（跳过 pytest）
#   bash mars/tests/run_mars_tests.sh --pytest-only
#
# 可用环境变量覆盖：
#   VENV_PY   Python 解释器（默认 /home/test/fa-venv/bin/python）
#   GPU_LOCK  GPU 锁文件（默认 /home/test/.gpu-test.lock）
#   GPU_ID    CUDA_VISIBLE_DEVICES（默认 1；另一卡常载外部服务，勿用）
# =============================================================================
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_PY="${VENV_PY:-/home/test/fa-venv/bin/python}"
GPU_LOCK="${GPU_LOCK:-/home/test/.gpu-test.lock}"
GPU_ID="${GPU_ID:-1}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

# HPCC 运行环境（AGENTS.md §4）：torch 的 USE_HPCC 由 HPCC_PATH 环境变量判定
# （torch._utils_internal: USE_HPCC = bool(os.getenv("HPCC_PATH"))）；缺失时
# torch._inductor.config 不导出 hpcc，任何自定义算子调用都会 ImportError。
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export PATH="$HPCC_PATH/htgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64:${LD_LIBRARY_PATH:-}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"

RUN_PYTEST=1
RUN_VERIFY=1
case "${1:-}" in
  --quick) RUN_PYTEST=0 ;;
  --pytest-only) RUN_VERIFY=0 ;;
  "") ;;
  *) echo "unknown option: $1" >&2; exit 2 ;;
esac

if [ ! -x "$VENV_PY" ]; then
  echo "ERROR: python not found: $VENV_PY (set VENV_PY)" >&2
  exit 2
fi

echo "=== causal-conv1d-mars 真卡测试 ==="
echo "repo:   $REPO_DIR"
echo "python: $VENV_PY"
echo "GPU:    CUDA_VISIBLE_DEVICES=$GPU_ID, lock=$GPU_LOCK"

# GPU 锁（fd 9）：等待至多 3600s；拿不到锁则退出
exec 9>"$GPU_LOCK"
if ! flock -w 3600 9; then
  echo "ERROR: could not acquire GPU lock $GPU_LOCK within 3600s" >&2
  exit 3
fi
echo "GPU lock acquired: $GPU_LOCK"

cd "$REPO_DIR"
rc=0

if [ "$RUN_PYTEST" = "1" ]; then
  echo "--- [1/3] 上游 pytest 门禁（默认环境，cudnn TF32=True 上游默认）---"
  "$VENV_PY" -m pytest tests/test_causal_conv1d.py -q > /tmp/cc1d_pytest_default.log 2>&1
  prc=$?
  tail -2 /tmp/cc1d_pytest_default.log
  echo "pytest(default) exit=$prc (log: /tmp/cc1d_pytest_default.log)"
  echo "  注：默认环境下 81 项 dweight 断言失败为参考侧 TF32 伪差（见 AGENTS.md §7，"
  echo "  非 kernel 缺陷）；严格门禁见下一段（TF32 关闭，预期 0 failed）。"

  echo "--- [2/3] 上游 pytest 门禁（TF32 关闭，严格口径）---"
  "$VENV_PY" -c '
import torch
torch.backends.cudnn.allow_tf32 = False
import pytest, sys
sys.exit(pytest.main(["tests/test_causal_conv1d.py", "-q"]))
' > /tmp/cc1d_pytest_notf32.log 2>&1
  prc2=$?
  tail -2 /tmp/cc1d_pytest_notf32.log
  echo "pytest(no-tf32) exit=$prc2 (log: /tmp/cc1d_pytest_notf32.log)"
  [ "$prc2" -ne 0 ] && rc=1
fi

if [ "$RUN_VERIFY" = "1" ]; then
  echo "--- [3/3] 结构化功能验证 ---"
  "$VENV_PY" mars/tests/verify_mars_ops.py
  vrc=$?
  echo "verify exit=$vrc"
  [ "$vrc" -ne 0 ] && rc=1
fi

exit $rc
