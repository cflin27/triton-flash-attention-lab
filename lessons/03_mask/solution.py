"""第 03 课 · 练习参考答案。"""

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

    valid = cols < length
    store_mask = cols < N

    x = tl.load(x_ptr + row * N + cols, mask=valid, other=-1.0e6)
    m = tl.max(x, 0)
    p = tl.exp(x - m)
    p = tl.where(valid, p, 0.0)
    s = tl.sum(p, 0)
    s = tl.where(s > 0.0, s, 1.0)  # length=0 时避免 0/0
    out = tl.where(valid, p / s, 0.0)
    tl.store(out_ptr + row * N + cols, out, mask=store_mask)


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
    header("第 03 课 · 参考答案", "masked softmax / causal sum")
    c = Checker("03 mask（答案）")

    m, n = 6, 64
    x = torch.randn(m, n, device=DEVICE)
    lens = torch.tensor([64, 1, 0, 32, 2, 63], device=DEVICE, dtype=torch.int32)

    cols = torch.arange(n, device=DEVICE)[None, :]
    valid = cols < lens[:, None].float()
    ref = torch.softmax(x.masked_fill(~valid, float("-inf")), -1)
    ref = torch.where(valid, ref, torch.zeros_like(ref))
    ref[2] = 0.0

    run_case(c, "masked_softmax", lambda: masked_softmax(x, lens), ref, atol=1e-5)

    sq = torch.randn(32, 32, device=DEVICE)
    run_case(c, "causal_row_sum", lambda: causal_row_sum(sq), torch.tril(sq).sum(1), atol=1e-5)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
