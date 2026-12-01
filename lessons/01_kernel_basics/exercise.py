"""第 01 课 · 练习：逐元素算子。

把三个 TODO 补完，然后：
    python lessons/01_kernel_basics/exercise.py
全 PASS 就算过关（参考答案在 solution.py，卡住 20 分钟再看）。

小提示：
  - BLOCK 建议 1024；所有 kernel 都要有 mask（任意长度都要对）
  - fill 不需要读内存；scale 的读写是同一个指针
  - 不需要传递 out 参数的，自己 torch.empty_like
"""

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


# ---------------------------------------------------------------------------
# 练习 1：fill —— 把张量填成常数 value
# ---------------------------------------------------------------------------
@triton.jit
def fill_kernel(out_ptr, value, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # TODO: 把 value 写进 out_ptr + offs（记得 mask）
    tl.store(out_ptr+offs,value,mask=mask)
    return
    raise NotImplementedError("补完 fill_kernel")


def fill_tensor(x: torch.Tensor, value: float) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    fill_kernel[(triton.cdiv(n, BLOCK),)](out, value, n, BLOCK=BLOCK)
    return out


# ---------------------------------------------------------------------------
# 练习 2：scale —— 原地 x *= a
# ---------------------------------------------------------------------------
@triton.jit
def scale_kernel(x_ptr, a, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # TODO: 读出 x，乘 a，再写回同一个位置
    x=tl.load(x_ptr+offs,mask=mask,other=0.0)
    tl.store(x_ptr+offs,a*x,mask=mask)
    return
    raise NotImplementedError("补完 scale_kernel")


def scale_inplace(x: torch.Tensor, a: float) -> torch.Tensor:
    n = x.numel()
    scale_kernel[(triton.cdiv(n, BLOCK),)](x, a, n, BLOCK=BLOCK)
    return x


# ---------------------------------------------------------------------------
# 练习 3：add —— x + y（任意长度，自己分配输出）
# ---------------------------------------------------------------------------
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # TODO: 读 x、y，相加，写 out
    x=tl.load(x_ptr+offs,mask=mask,other=0.0)
    y=tl.load(y_ptr+offs,mask=mask,other=0.0)
    tl.store(out_ptr+offs,x+y,mask=mask)
    return
    raise NotImplementedError("补完 add_kernel")


def add_vectors(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # TODO: 分配 out、算 grid、启动 kernel、返回 out
    out = torch.empty_like(x)
    n = x.numel()
    add_kernel[(triton.cdiv(n,BLOCK),)](x,y,out,n,BLOCK)
    return out
    raise NotImplementedError("补完 add_vectors")


def main() -> None:
    header("第 01 课 · 练习", "逐元素算子：fill / scale / add")
    c = Checker("01 逐元素算子")

    for n in (1024, 10007, 1):
        x = torch.randn(n, device=DEVICE)
        expected = torch.full_like(x, 3.5)
        run_case(c, f"fill n={n}", lambda x=x: fill_tensor(x, 3.5), expected)

    for n in (4096, 10007):
        x = torch.randn(n, device=DEVICE)
        expected = x * -2.0
        run_case(c, f"scale n={n}", lambda x=x: scale_inplace(x.clone(), -2.0), expected, atol=1e-6)

    for n in (1, 1024, 10007):
        x = torch.randn(n, device=DEVICE)
        y = torch.randn(n, device=DEVICE)
        run_case(c, f"add n={n}", lambda x=x, y=y: add_vectors(x, y), x + y, atol=1e-6)

    # 换 BLOCK 不影响结果（这个不用改代码，验证你的实现没有依赖 BLOCK=1024）
    x = torch.randn(4096, device=DEVICE)
    y = torch.randn(4096, device=DEVICE)
    run_case(c, "add 大张量", lambda: add_vectors(x, y), x + y, atol=1e-6)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
