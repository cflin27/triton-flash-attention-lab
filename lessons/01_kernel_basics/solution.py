"""第 01 课 · 练习参考答案（先自己写，卡住再看）。"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from _common import DEVICE, Checker, header, require_triton, run_case  # noqa: E402

require_triton()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

BLOCK = 1024


@triton.jit
def fill_kernel(out_ptr, value, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # 标量 value 会自动广播到 (BLOCK,)
    tl.store(out_ptr + offs, value, mask=mask)


def fill_tensor(x: torch.Tensor, value: float) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    fill_kernel[(triton.cdiv(n, BLOCK),)](out, value, n, BLOCK=BLOCK)
    return out


@triton.jit
def scale_kernel(x_ptr, a, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, x * a, mask=mask)


def scale_inplace(x: torch.Tensor, a: float) -> torch.Tensor:
    n = x.numel()
    scale_kernel[(triton.cdiv(n, BLOCK),)](x, a, n, BLOCK=BLOCK)
    return x


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x + y, mask=mask)


def add_vectors(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    add_kernel[(triton.cdiv(n, BLOCK),)](x, y, out, n, BLOCK=BLOCK)
    return out


def main() -> None:
    header("第 01 课 · 参考答案", "逐元素算子：fill / scale / add")
    c = Checker("01 逐元素算子（答案）")

    for n in (1024, 10007, 1):
        x = torch.randn(n, device=DEVICE)
        run_case(c, f"fill n={n}", lambda x=x: fill_tensor(x, 3.5), torch.full_like(x, 3.5))

    for n in (4096, 10007):
        x = torch.randn(n, device=DEVICE)
        run_case(c, f"scale n={n}", lambda x=x: scale_inplace(x.clone(), -2.0), x * -2.0, atol=1e-6)

    for n in (1, 1024, 10007):
        x = torch.randn(n, device=DEVICE)
        y = torch.randn(n, device=DEVICE)
        run_case(c, f"add n={n}", lambda x=x, y=y: add_vectors(x, y), x + y, atol=1e-6)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
