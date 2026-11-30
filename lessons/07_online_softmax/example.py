"""第 07 课 · 例题：NumPy 版在线 softmax（不依赖 triton，本机可跑）。

运行：
    python lessons/07_online_softmax/example.py

重点看打印出来的 (m, l) 演化表。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from _common import header  # noqa: E402


def online_softmax(x: np.ndarray, block: int, verbose: bool = False) -> np.ndarray:
    n = x.shape[0]
    m = -np.inf
    l = 0.0
    if verbose:
        print(f"  {'chunk':<14}{'m':>10}{'l':>14}")
        print(f"  {'初始化':<12}{m:>10}{l:>14.4f}")

    for start in range(0, n, block):
        chunk = x[start : start + block]
        m_new = max(m, float(chunk.max()))
        alpha = float(np.exp(m - m_new)) if np.isfinite(m) else 0.0
        l = l * alpha + float(np.exp(chunk - m_new).sum())
        m = m_new
        if verbose:
            print(f"  [{start:>3}:{start + len(chunk):<3}] {m:>10.4f}{l:>14.4f}")
    out = np.empty_like(x)
    for start in range(0, n, block):
        out[start : start + block] = np.exp(x[start : start + block] - m) / l
    return out


def main() -> None:
    header("第 07 课 · 例题", "在线 softmax：running max + alpha 修正")

    print("1) 小例子 x = [1, 2, 3, 4]，chunk=2")
    x = np.array([1.0, 2.0, 3.0, 4.0])
    out = online_softmax(x, 2, verbose=True)
    ref = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    print(f"  结果      = {out}")
    print(f"  参考      = {ref}")
    print(f"  max|diff| = {np.abs(out - ref).max():.3e}\n")

    print("2) 大 logits（x*50），分块 128")
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000) * 50
    out = online_softmax(x, 128)
    ref = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    print(f"  max|diff| = {np.abs(out - ref).max():.3e}")
    print(f"  是否有限  = {np.isfinite(out).all()}\n")

    print("3) 不同 chunk 大小，结果必须一致")
    outs = [online_softmax(x, b) for b in (64, 128, 512)]
    print(f"  max|diff| = {max(np.abs(o - outs[0]).max() for o in outs):.3e}")
    print("\n  结论：chunk 只影响性能，不影响结果 —— 这正是 FlashAttention 允许分块的前提。")


if __name__ == "__main__":
    main()
