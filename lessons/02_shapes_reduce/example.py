"""第 02 课 · 例题：按行去均值（row-wise centering）。

重点观察：
  - 一个 program 处理一行，cols 是一维块
  - tl.sum(x, 0) 把一维块压成标量
  - x - mean 是标量广播到整块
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
def center_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)  # 一行一个 program
    cols = tl.arange(0, BLOCK_N)  # (BLOCK_N,)
    mask = cols < N

    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)  # (BLOCK_N,)
    mean = tl.sum(x, 0) / N  # 0 维：把这一维压掉
    tl.store(out_ptr + row * N + cols, x - mean, mask=mask)


def center(x: torch.Tensor) -> torch.Tensor:
    assert x.dim() == 2 and x.is_contiguous()
    m, n = x.shape
    out = torch.empty_like(x)
    block_n = triton.next_power_of_2(n)
    center_kernel[(m,)](x, out, n, BLOCK_N=block_n)
    return out


def main() -> None:
    header("第 02 课 · 例题", "按行去均值：归约 + 广播")
    c = Checker("例题自检")

    for shape in [(8, 16), (4, 100), (1, 1)]:
        x = torch.randn(*shape, device=DEVICE)
        out = center(x)
        print(f"  shape={shape}  BLOCK_N={triton.next_power_of_2(shape[1])}")
        c.close(f"center {shape}", out, x - x.mean(dim=1, keepdim=True))

    # 去均值后每行的和应该 ~0（除了 fp 误差）
    x = torch.randn(64, 128, device=DEVICE)
    row_sums = center(x).sum(dim=1).abs().max().item()
    c.check("每行和 ≈ 0", row_sums < 1e-4, f"max|rowsum| = {row_sums:.2e}")

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
