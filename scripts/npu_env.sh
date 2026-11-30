#!/usr/bin/env bash
# =============================================================================
# NPU 服务器上的「环境变量 + 激活」脚本。跑任何命令之前先 source 它：
#
#     source scripts/npu_env.sh
#     python scripts/check_env.py
#     pytest tests/test_triton_fa.py -v
#
# 也可以带参数指定 venv 路径：
#     source scripts/npu_env.sh /path/to/.venv
# =============================================================================
# 注意：本文件会被 source，不要用 set -e（会污染调用者的 shell）。

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${1:-${REPO_ROOT}/.venv}"

# -----------------------------------------------------------------------------
# 1) CANN toolkit：昇腾的编译器/运行时（aclnn、ascendc、hccl...）
#    `set_env.sh` 会设置 ASCEND_HOME_PATH / LD_LIBRARY_PATH / PYTHONPATH 等，
#    不 source 它，最典型的报错是：
#      "ModuleNotFoundError: No module named 'acl'"
#      "libascendcl.so: cannot open shared object file"
# -----------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
  for cand in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/latest "${HOME}/Ascend/ascend-toolkit/latest"; do
    if [ -f "${cand}/set_env.sh" ]; then
      export ASCEND_HOME_PATH="${cand}"
      break
    fi
  done
fi

if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
  # shellcheck disable=SC1091
  source "${ASCEND_HOME_PATH}/set_env.sh"
else
  echo "[npu_env] 警告：没找到 CANN 的 set_env.sh，请手动设置 ASCEND_HOME_PATH"
fi

# 驱动侧环境（只在使用 profiling / 多卡通信时需要，找不到就跳过）
if [ -f /usr/local/Ascend/driver/bin/setenv.bash ]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/driver/bin/setenv.bash
fi

# 指定用哪几张卡，例如 0,1；默认全用
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"

# Triton 的编译缓存目录（NPU 上首次编译 kernel 比较慢，第二次会命中缓存）
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${REPO_ROOT}/.triton_cache}"

# 可选：grid 很大（>65535 个 program）时打开，避免 coreDim 超限报错
# export TRITON_ALL_BLOCKS_PARALLEL=1

# 可选：只让昇腾日志打 WARNING，否则刷屏
export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-3}"

# -----------------------------------------------------------------------------
# 2) 激活 venv 并把仓库加进 PYTHONPATH
# -----------------------------------------------------------------------------
if [ -f "${VENV}/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"
else
  echo "[npu_env] 提示：${VENV} 不存在，先跑 scripts/setup_npu.sh"
fi

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# -----------------------------------------------------------------------------
# 3) 打印一行状态，方便确认
# -----------------------------------------------------------------------------
echo "[npu_env] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<未设置>}"
echo "[npu_env] VENV=${VENV}"
python - <<'PY' 2>/dev/null || echo "[npu_env] python 不可用"
import sys
print(f"[npu_env] python={sys.version.split()[0]}")
for mod in ("torch", "torch_npu", "triton"):
    try:
        m = __import__(mod)
        print(f"[npu_env] {mod}={getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"[npu_env] {mod} 不可用: {type(e).__name__}")
PY
