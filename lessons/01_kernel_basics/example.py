"""第 01 课 · 例题：axpy（a*x + y）。

先跑一遍，再逐行读注释。重点看：
  - grid 是怎么算出来的
  - offs 是一个「下标张量」，不是标量
  - mask 是怎么保护最后一块的
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from _common import DEVICE, Checker, bench, header, require_triton  # noqa: E402

require_triton()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


# ---------------------------------------------------------------------------
# kernel：每个 program 处理 BLOCK 个连续元素
# ---------------------------------------------------------------------------
@triton.jit
def axpy_kernel(x_ptr, y_ptr, out_ptr, a, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)  # 本 program 的编号，0 .. grid-1
    offs = pid * BLOCK + tl.arange(0, BLOCK)  # (BLOCK,) 的下标张量
    mask = offs < n_elements  # (BLOCK,) bool

    # mask=False 的位置不访问内存，用 other 填 0（防止把垃圾数据算进去）
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)

    # 1024 个元素同时做 a*x + y
    tl.store(out_ptr + offs, a * x + y, mask=mask)


def axpy(x: torch.Tensor, y: torch.Tensor, a: float, block: int = 1024) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, block),)  # ceil(n / block)
    axpy_kernel[grid](x, y, out, a, n, BLOCK=block)
    return out


def main() -> None:
    header("第 01 课 · 例题", "axpy：a*x + y，任意长度")
    c = Checker("例题自检")

    for n in (1024, 10007, 1):
        x = torch.randn(n, device=DEVICE)
        y = torch.randn(n, device=DEVICE)
        out = axpy(x, y, 2.5)
        print(f"  n={n:<6} grid={triton.cdiv(n, 1024):<4} BLOCK=1024")
        c.close(f"axpy n={n}", out, 2.5 * x + y, atol=1e-5, rtol=1e-5)

    # 换个 BLOCK，结果必须不变
    x = torch.randn(4096, device=DEVICE)
    y = torch.randn(4096, device=DEVICE)
    c.close("换 BLOCK=256", axpy(x, y, -1.0, block=256), -x + y, atol=1e-5)

    # 计时：注意 warmup 与不 warmup 的差别（第一次包含编译）
    x = torch.randn(1 << 20, device=DEVICE)
    y = torch.randn(1 << 20, device=DEVICE)
    ms = bench(lambda: axpy(x, y, 1.0), DEVICE)
    print(f"\n  1M 元素 axpy 平均耗时：{ms:.3f} ms")

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
