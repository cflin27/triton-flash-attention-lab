#!/usr/bin/env bash
# =============================================================================
# 在 NPU 服务器上一键搭建本项目的 Python 环境。
#
#   bash scripts/setup_npu.sh
#
# 可用环境变量覆盖版本（版本必须和机器上的 CANN 对齐，见 docs/npu_notes.md）：
#   PYTHON_BIN=python3.11 TORCH_VER=2.14.0 TORCH_NPU_VER=2.14.0 \
#   TRITON_ASCEND_VER=3.2.0 PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
#   bash scripts/setup_npu.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
VENV="${VENV:-${REPO_ROOT}/.venv}"
TORCH_VER="${TORCH_VER:-2.14.0}"
TORCH_NPU_VER="${TORCH_NPU_VER:-2.14.0}"
TRITON_ASCEND_VER="${TRITON_ASCEND_VER:-3.2.0}"
PIP_INDEX="${PIP_INDEX:-}"

pip_install() {
  if [ -n "${PIP_INDEX}" ]; then
    python -m pip install -i "${PIP_INDEX}" --trusted-host "$(echo "${PIP_INDEX}" | awk -F[/:] '{print $4}')" "$@"
  else
    python -m pip install "$@"
  fi
}

echo "=== [0/5] 检查机器 ==="
if ! command -v npu-smi >/dev/null 2>&1; then
  echo "!! 找不到 npu-smi：这台机器可能不是昇腾 NPU，或驱动没装" >&2
  exit 1
fi
npu-smi info | head -15 || true

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  for cand in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/latest; do
    [ -f "${cand}/set_env.sh" ] && export ASCEND_HOME_PATH="${cand}" && break
  done
fi
if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
  echo "!! 没找到 CANN（ASCEND_HOME_PATH）—— 先装 CANN toolkit 再回来" >&2
  exit 1
fi
echo "CANN: ${ASCEND_HOME_PATH}"
# shellcheck disable=SC1090
source "${ASCEND_HOME_PATH}/set_env.sh"

echo "=== [1/5] 创建 venv (${PYTHON_BIN}) ==="
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "!! 找不到 ${PYTHON_BIN}；昇腾侧建议 3.10/3.11，用 PYTHON_BIN=... 指定" >&2
  exit 1
fi
"${PYTHON_BIN}" -m venv "${VENV}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
python -m pip install -U pip

echo "=== [2/5] 安装 torch + torch_npu（版本必须严格配对）==="
# torch_npu 的元数据里写着 torch==X.*，配错版本 import 时就会崩
pip_install "torch==${TORCH_VER}" "torch_npu==${TORCH_NPU_VER}"

echo "=== [3/5] 安装 triton-ascend ==="
# 注意：不要再装 PyPI 的 triton，两者都提供 `triton` 包，会互相覆盖
pip_install "triton-ascend==${TRITON_ASCEND_VER}"

echo "=== [4/5] 安装本项目（editable）+ 开发依赖 ==="
pip_install -e "${REPO_ROOT}[dev]"

echo "=== [5/5] 验证 ==="
python - <<'PY'
import torch
print("torch:", torch.__version__)
try:
    import torch_npu
    print("torch_npu:", torch_npu.__version__)
    print("npu available:", torch.npu.is_available())
    print("npu count:", torch.npu.device_count())
except Exception as e:
    print("torch_npu 导入失败:", type(e).__name__, e)
try:
    import triton
    print("triton:", triton.__version__)
except Exception as e:
    print("triton 导入失败:", type(e).__name__, e)
PY

python "${REPO_ROOT}/scripts/check_env.py" || true

cat <<'EOF'

=== 完成 ===
之后每次开新 shell 先执行：
    source scripts/npu_env.sh
然后：
    python scripts/smoke_add.py          # 最小 Triton 冒烟测试
    pytest tests/test_triton_fa.py -v    # FlashAttention 正确性
    python scripts/bench.py --causal     # 性能
EOF
