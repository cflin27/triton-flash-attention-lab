"""把本地命令送到远程 NPU 容器里执行（本地开发用）。

流程：打包仓库 → sftp 上传 → 解开到 REMOTE_DIR → docker exec 进容器执行。
容器没起时会自动调 remote 上的 scripts/run_in_container.sh 起一个。

由 scripts/remote.sh 调用，一般不用直接跑。
"""

from __future__ import annotations

import argparse
import io
import os
import shlex
import sys
import tarfile
from pathlib import Path

import paramiko

REPO = Path(__file__).resolve().parents[1]
EXCLUDE = {".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".triton_cache", ".remote.env"}
DEFAULTS = {
    "CONTAINER": "fa-learn",
    "REMOTE_DIR": "/root/fa-lab",
    "DEV": "0",
    "IMAGE": "quay.io/ascend/vllm-omni:nightly-20261127-94c2906-a5",
    "CANN_ENV": "/usr/local/Ascend/ascend-toolkit/set_env.sh",
}


def load_config() -> dict[str, str]:
    cfg: dict[str, str] = {}
    env_file = REPO / ".remote.env"
    if env_file.exists():
        for raw in env_file.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip("\"'")
    for k, v in DEFAULTS.items():
        cfg[k] = os.environ.get(k, cfg.get(k, v))
    for key in ("HOST", "PASSWORD"):
        cfg[key] = os.environ.get(key, cfg.get(key, ""))
    if not cfg["HOST"] or not cfg["PASSWORD"]:
        sys.exit("缺少 HOST/PASSWORD：在项目根目录建 .remote.env（参考 .remote.env.example）")
    return cfg


def make_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for root, dirs, files in os.walk(REPO):
            dirs[:] = [d for d in dirs if d not in EXCLUDE]
            for f in files:
                p = Path(root) / f
                tar.add(p, arcname=str(p.relative_to(REPO)))
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--no-sync", action="store_true", help="跳过上传，直接执行")
    args, cmd = ap.parse_known_args()
    cfg = load_config()

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(cfg["HOST"], username="root", password=cfg["PASSWORD"], timeout=20,
                allow_agent=False, look_for_keys=False)
    print(f"[remote] {cfg['HOST']} · container={cfg['CONTAINER']}", file=sys.stderr)

    if not args.no_sync:
        blob = make_tarball()
        sftp = ssh.open_sftp()
        with sftp.open("/root/fa-lab.tar.gz", "wb") as f:
            f.write(blob)
        sftp.close()
        cmdline = (f"mkdir -p {cfg['REMOTE_DIR']} && tar xzf /root/fa-lab.tar.gz -C {cfg['REMOTE_DIR']}")
        _i, out, _e = ssh.exec_command(cmdline, timeout=300)
        if out.channel.recv_exit_status() != 0:
            print("[remote] 上传/解包失败", file=sys.stderr)
            return 1

    # 容器没起就起一个
    _i, out, _e = ssh.exec_command(
        f"docker inspect -f '{{{{.State.Running}}}}' {cfg['CONTAINER']} 2>/dev/null || echo no", timeout=60
    )
    running = out.read().decode().strip() == "true"
    if not running:
        print("[remote] 容器未运行，正在启动 …", file=sys.stderr)
        _i, out, _e = ssh.exec_command(
            f"cd {cfg['REMOTE_DIR']} && DEV={cfg['DEV']} IMAGE={cfg['IMAGE']} "
            f"CONTAINER={cfg['CONTAINER']} bash scripts/run_in_container.sh",
            timeout=300,
        )
        print(out.read().decode()[-1500:], file=sys.stderr)
        if out.channel.recv_exit_status() != 0:
            return 1

    if not cmd:
        print("用法：bash scripts/remote.sh python3 lessons/01_kernel_basics/example.py", file=sys.stderr)
        return 2

    inner = shlex.join(cmd)
    # 把命令写成脚本再执行：绕开 ssh -> docker -> bash 的多层引号地狱，也支持多行
    script = (
        "#!/usr/bin/env bash\n"
        f"source {cfg['CANN_ENV']} 2>/dev/null\n"
        "cd /work\n"
        f"{inner}\n"
    )
    sftp = ssh.open_sftp()
    with sftp.open(f"{cfg['REMOTE_DIR']}/.remote_cmd.sh", "wb") as f:
        f.write(script.encode())
    sftp.close()
    remote_cmd = f"docker exec {cfg['CONTAINER']} bash /work/.remote_cmd.sh"
    _i, out, err = ssh.exec_command(remote_cmd, timeout=3600, get_pty=True)
    for line in iter(out.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
    code = out.channel.recv_exit_status()
    tail = err.read().decode("utf-8", "replace")
    if tail.strip():
        sys.stderr.write(tail)
    ssh.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
