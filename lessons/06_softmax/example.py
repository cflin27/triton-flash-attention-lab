"""第 06 课 · 例题：单块 softmax。

一行必须能塞进一个 BLOCK（BLOCK >= N）。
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
def softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    # other=-inf：求 max 时不吃亏，exp 之后变 0
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    tl.store(out_ptr + row * n_cols + cols, e / s, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    softmax_kernel[(m,)](x, out, n, BLOCK=triton.next_power_of_2(n))
    return out


def main() -> None:
    header("第 06 课 · 例题", "单块 softmax")
    c = Checker("例题自检")

    for shape in [(8, 64), (4, 100), (1, 1)]:
        x = torch.randn(*shape, device=DEVICE)
        c.close(f"softmax {shape}", softmax(x), torch.softmax(x, -1), atol=1e-6)

    # 每行和应该 = 1
    x = torch.randn(16, 128, device=DEVICE)
    sums = softmax(x).sum(-1)
    c.check(
        "每行和 = 1",
        torch.allclose(sums, torch.ones_like(sums), atol=1e-5),
        f"max|sum-1| = {(sums - 1).abs().max().item():.2e}",
    )

    # 大 logits：不减最大值就会溢出
    x = torch.randn(4, 64, device=DEVICE) * 50
    out = softmax(x)
    print(f"  大 logits：输出是否有限 = {bool(torch.isfinite(out).all())}")
    c.close("大 logits 不溢出", out, torch.softmax(x, -1), atol=1e-5)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
