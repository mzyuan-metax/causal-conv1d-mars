#!/usr/bin/env bash
# =============================================================================
# cc1d_gpu_wait_run.sh — 等 GPU1 空闲后自动跑 causal-conv1d-mars 真卡测试
#
# 背景：真机 GPU1 被外部 vllm-omni 服务（其他工作线，禁 kill）临时占用时，
# 本看门狗每 60s 轮询 ht-smi Process 段；一旦 GPU1 无进程，即调用
# run_mars_tests.sh（内含 flock GPU 锁）跑 pytest 门禁 + 结构化验证。
#
# 用法（真机，detached）：
#   nohup setsid bash mars/scripts/wait_gpu_and_test.sh > /home/test/cc1d_waitrun.log 2>&1 < /dev/null &
#
# 环境变量：
#   MAX_WAIT_S  最长等待秒数（默认 10800 = 3h）
#   GPU_ID      目标卡（默认 1）
#   RUN_ARGS    传给 run_mars_tests.sh 的参数（默认空 = pytest+verify）
# =============================================================================
set -uo pipefail

GPU_ID="${GPU_ID:-1}"
MAX_WAIT_S="${MAX_WAIT_S:-10800}"
RUN_ARGS="${RUN_ARGS:-}"
SRC_DIR="${SRC_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
POLL_S=60
WAITED=0

log() { echo "[$(date '+%F %T')] $*"; }

gpu_busy() {
  # 返回 0 = GPU1 上有进程（忙）；1 = 空闲
  local out
  out=$(ht-smi 2>/dev/null | sed -n '/Process:/,$p' | grep -E "^\|[[:space:]]+${GPU_ID}[[:space:]]" || true)
  [ -n "$out" ]
}

log "watcher start: GPU_ID=$GPU_ID max_wait=${MAX_WAIT_S}s run_args='${RUN_ARGS}'"
while true; do
  if gpu_busy; then
    log "GPU${GPU_ID} busy, waiting... (${WAITED}s/${MAX_WAIT_S}s)"
  else
    log "GPU${GPU_ID} idle -> running tests"
    cd "$SRC_DIR" || { log "ERROR: cannot cd $SRC_DIR"; exit 2; }
    # shellcheck disable=SC2086
    bash mars/tests/run_mars_tests.sh $RUN_ARGS
    rc=$?
    log "tests finished rc=$rc"
    exit $rc
  fi
  if [ "$WAITED" -ge "$MAX_WAIT_S" ]; then
    log "ERROR: GPU${GPU_ID} still busy after ${MAX_WAIT_S}s; giving up"
    exit 3
  fi
  sleep "$POLL_S"
  WAITED=$((WAITED + POLL_S))
done
