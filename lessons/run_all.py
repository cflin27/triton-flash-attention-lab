"""一次跑完所有课程的自测。

    python lessons/run_all.py          # 跑所有 exercise
    python lessons/run_all.py --sol    # 跑所有 solution（验证环境/答案本身）

macOS 上没有 triton 时，每课会打印提示并 exit 0，统计为 SKIP。
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

LESSONS = [
    "01_kernel_basics",
    "02_shapes_reduce",
    "03_mask",
    "04_dot_matmul",
    "05_constexpr",
    "06_softmax",
    "07_online_softmax",
    "08_attention",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sol", action="store_true", help="跑 solution.py 而不是 exercise.py")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent
    name = "solution.py" if args.sol else "exercise.py"

    results = []
    for lesson in LESSONS:
        script = root / lesson / name
        if not script.exists():
            results.append((lesson, "MISSING", ""))
            continue
        print(f"\n{'=' * 62}\n>>> {lesson}/{name}\n{'=' * 62}")
        proc = subprocess.run(
            [sys.executable, str(script)], cwd=str(root.parent), capture_output=True, text=True
        )
        sys.stdout.write(proc.stdout)
        if proc.stderr.strip():
            sys.stdout.write(proc.stderr)
        if "没有 triton" in proc.stdout:
            results.append((lesson, "SKIP", "本机无 triton"))
        elif proc.returncode == 0:
            results.append((lesson, "PASS", ""))
        else:
            results.append((lesson, "FAIL", f"exit {proc.returncode}"))

    print(f"\n{'=' * 62}\n汇总\n{'=' * 62}")
    for lesson, status, extra in results:
        mark = {"PASS": "✅", "FAIL": "❌", "SKIP": "⏭", "MISSING": "…"}[status]
        print(f"  {mark} {lesson:<22} {status} {extra}")

    failed = [r for r in results if r[1] == "FAIL"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
