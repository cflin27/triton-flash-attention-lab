#!/usr/bin/env bash
# =============================================================================
# 在昇腾容器里跑本项目（课程 / 测试 / benchmark）。
#
# 为什么需要容器：宿主机上直接 pip 装 torch_npu 版本很难对齐
# （CANN 9.2.1 + Ascend950 需要专门的 torch_npu 构建），
# 而官方的 Ascend 镜像里已经带好了 torch + torch_npu + triton-ascend。
#
# 启动方式参考机器上现成的 /root/docker.sh：关键是 --privileged + 设备挂载。
#
# 用法：
#   bash scripts/run_in_container.sh                  # 只启动容器（名字 fa-learn）
#   bash scripts/run_in_container.sh python3 lessons/run_all.py --sol
#   IMAGE=... DEV=1 bash scripts/run_in_container.sh  # 换镜像 / 换卡
# =============================================================================
set -euo pipefail

IMAGE="${IMAGE:-quay.io/ascend/vllm-omni:nightly-20261127-94c2906-a5}"
NAME="${NAME:-fa-learn}"
DEV="${DEV:-0}"                      # 用哪张卡（多卡机器上别抢别人的）
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"

if ! command -v docker >/dev/null 2>&1; then
  echo "!! 没有 docker" >&2; exit 1
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "!! 本机没有镜像 $IMAGE" >&2
  echo "   可用镜像：docker images | grep -iE 'cann|vllm|ascend'" >&2
  exit 1
fi

echo "=== 启动容器 $NAME (image=$IMAGE, device=davinci$DEV) ==="
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --privileged --name "$NAME" --network=host --ipc=host --shm-size=16g \
  --device="/dev/davinci${DEV}" \
  --device=/dev/davinci_manager \
  --device=/dev/hisi_hdc \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v "${REPO}":/work \
  --entrypoint bash "$IMAGE" -lc "sleep infinity" >/dev/null

echo "=== 容器内自检 ==="
docker exec "$NAME" bash -lc "
  source '${CANN_ENV}' 2>/dev/null
  python3 -c 'import torch, torch_npu, triton; print(\"torch\", torch.__version__, \"| torch_npu\", torch_npu.__version__, \"| triton\", triton.__version__, \"| npu\", torch.npu.is_available())'
"

if [ $# -gt 0 ]; then
  echo "=== 执行：$* ==="
  docker exec "$NAME" bash -lc "source '${CANN_ENV}' 2>/dev/null; cd /work && $*"
else
  cat <<EOF

容器已就绪。进去跑：
  docker exec -it ${NAME} bash -lc 'source ${CANN_ENV}; cd /work && bash'
然后：
  python3 lessons/run_all.py            # 做练习
  python3 lessons/run_all.py --sol      # 看答案
  python3 -m pytest tests/ -q
  python3 scripts/bench.py --sizes 1024,2048 --dtype bf16 --causal
EOF
fi
