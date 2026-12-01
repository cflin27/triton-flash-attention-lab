"""第 03 课 · 练习：masked softmax 与因果求和。

两个 TODO：
  1. masked_softmax(x, lens): 每行只对前 lens[i] 个元素做 softmax，其余输出 0
  2. causal_row_sum(x): 对 (M, M) 方阵只加下三角（j <= i）

要求：
  - 用 -1.0e6 做屏蔽（不要用 -inf）
  - lens[i] == 0 的行不能出 nan（提示：分母可能是 0，除之前保护一下）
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


@triton.jit
def masked_softmax_kernel(x_ptr, lens_ptr, out_ptr, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    length = tl.load(lens_ptr + row)

    valid = cols < length  # 逻辑有效（变长）
    store_mask = cols < N  # 物理不越界

    # TODO:
    #   1) 加载 x，无效位置填 -1.0e6
    #   2) 减行最大值、exp、把无效位置清零
    #   3) 求分母，加保护（分母为 0 时用 1.0），再相除
    #   4) 写回 out（无效位置写 0）
    x = tl.load(x_ptr+row*N+cols,mask=valid,other=-1.0e6)# (BN,)
    mx = tl.max(x,0)
    ex = tl.exp(x-mx)
    ex=tl.where(valid,ex,0.0)
    sum_of_ex=tl.sum(ex,0)
    sum_of_ex=tl.where(sum_of_ex!=0,sum_of_ex,1)
    ex = ex/sum_of_ex
    tl.store(out_ptr+row*N+cols,ex,mask=store_mask)
    return
    raise NotImplementedError("补完 masked_softmax_kernel")


def masked_softmax(x: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    masked_softmax_kernel[(m,)](x, lens, out, N=n, BLOCK_N=triton.next_power_of_2(n))
    return out


@triton.jit
def causal_sum_kernel(x_ptr, out_ptr, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    causal = cols <= row                             # 下三角（一维 mask）
    x = tl.load(x_ptr + row * N + cols, mask=causal, other=0.0)
    tl.store(out_ptr + row, tl.sum(x, 0))


def causal_row_sum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    assert m == n
    out = torch.empty(m, device=x.device)
    causal_sum_kernel[(m,)](x, out, N=n)
    return out


def main() -> None:
    header("第 03 课 · 练习", "masked softmax / causal sum")
    c = Checker("03 mask")

    m, n = 6, 64
    x = torch.randn(m, n, device=DEVICE)
    lens = torch.tensor([64, 1, 0, 32, 2, 63], device=DEVICE, dtype=torch.int32)

    cols = torch.arange(n, device=DEVICE)[None, :]
    valid = cols < lens[:, None].float()
    xm = x.masked_fill(~valid, float("-inf"))
    ref = torch.softmax(xm, -1)
    ref = torch.where(valid, ref, torch.zeros_like(ref))
    ref[2] = 0.0  # lens=0 的行

    run_case(c, "masked_softmax", lambda: masked_softmax(x, lens), ref, atol=1e-5)

    sq = torch.randn(32, 32, device=DEVICE)
    run_case(c, "causal_row_sum", lambda: causal_row_sum(sq), torch.tril(sq).sum(1), atol=1e-5)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
