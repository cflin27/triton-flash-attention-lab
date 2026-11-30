#!/usr/bin/env bash
# 在本地把命令送到远程 NPU 容器执行（自动同步代码）。
#
#   bash scripts/remote.sh python3 lessons/01_kernel_basics/example.py
#   bash scripts/remote.sh python3 lessons/run_all.py
#   bash scripts/remote.sh --shell
#
# 配置：项目根目录的 .remote.env（HOST / PASSWORD，见 .remote.env.example）
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || PY=python3
exec "$PY" "$REPO/scripts/_remote_exec.py" "$@"
