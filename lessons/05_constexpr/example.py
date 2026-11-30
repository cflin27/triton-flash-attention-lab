"""第 05 课 · 例题：用 constexpr 做静态分支。

一个 kernel 实现三种逐元素运算，ACT 编译期决定用哪一种。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from _common import DEVICE, Checker, header, require_triton  # noqa: E402

require_triton()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

BLOCK = 1024


@triton.jit
def act_kernel(x_ptr, out_ptr, n_elements, ACT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # 静态分支：ACT 是编译期常量，生成代码里只会保留命中的那一条
    if ACT == 0:
        y = x
    elif ACT == 1:
        y = tl.maximum(x, 0.0)  # relu
    else:
        y = tl.sigmoid(x)

    tl.store(out_ptr + offs, y, mask=mask)


def apply_act(x: torch.Tensor, act: int) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    act_kernel[(triton.cdiv(n, BLOCK),)](x, out, n, ACT=act, BLOCK=BLOCK)
    return out


def main() -> None:
    header("第 05 课 · 例题", "constexpr 静态分支")
    c = Checker("例题自检")

    x = torch.randn(10007, device=DEVICE)
    c.close("ACT=0 identity", apply_act(x, 0), x)
    c.close("ACT=1 relu", apply_act(x, 1), torch.relu(x))
    c.close("ACT=2 sigmoid", apply_act(x, 2), torch.sigmoid(x), atol=1e-5)

    print("\n  ACT 不同 -> 三份独立的编译产物（改 ACT 会触发重新编译）")

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
