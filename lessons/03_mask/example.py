"""第 03 课 · 例题：变长行的求和 / 求最大值。

对比看：
  - 求和时 other=0.0 是安全的
  - 求最大值时 other 必须是 -inf，否则全负数的行会得到 0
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


@triton.jit
def masked_sum_kernel(x_ptr, lens_ptr, out_ptr, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    length = tl.load(lens_ptr + row)
    mask = cols < length  # 有效元素
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row, tl.sum(x, 0))


@triton.jit
def masked_max_kernel(x_ptr, lens_ptr, out_ptr, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    length = tl.load(lens_ptr + row)
    mask = cols < length
    # 求 max：other 必须是 -inf，否则 0 会污染最大值（如果数据全负）
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))
    tl.store(out_ptr + row, tl.max(x, 0))


def main() -> None:
    header("第 03 课 · 例题", "变长行：mask + other 的选择")
    c = Checker("例题自检")

    m, n = 8, 64
    x = torch.randn(m, n, device=DEVICE) - 5.0  # 故意全负数
    lens = torch.tensor([64, 1, 0, 32, 63, 2, 10, 64], device=DEVICE, dtype=torch.int32)

    out_sum = torch.empty(m, device=DEVICE)
    masked_sum_kernel[(m,)](x, lens, out_sum, N=n, BLOCK_N=64)

    out_max = torch.empty(m, device=DEVICE)
    masked_max_kernel[(m,)](x, lens, out_max, N=n, BLOCK_N=64)

    # 参考实现：用 mask 构造
    cols = torch.arange(n, device=DEVICE)[None, :]
    valid = cols < lens[:, None].float()
    ref_sum = torch.where(valid, x, torch.zeros_like(x)).sum(1)
    ref_max = torch.where(valid, x, torch.full_like(x, float("-inf"))).max(1).values
    ref_max[2] = -float("inf")  # 第 2 行长度为 0

    print("  lens  =", lens.tolist())
    print("  sum   =", [round(v, 3) for v in out_sum.tolist()[:4]], "...")
    c.close("masked sum", out_sum, ref_sum)
    c.close("masked max", out_max.clamp(min=-1e9), ref_max.clamp(min=-1e9))

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
