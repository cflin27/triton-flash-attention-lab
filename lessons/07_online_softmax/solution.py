"""第 07 课 · 练习参考答案：Triton 在线 softmax。"""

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
def online_softmax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    out_base = out_ptr + row * N
    cols = tl.arange(0, BLOCK)

    m = -float("inf")
    l = 0.0
    for start in range(0, N, BLOCK):
        idx = start + cols
        x = tl.load(base + idx, mask=idx < N, other=float("-inf"))

        m_new = tl.maximum(m, tl.max(x, 0))
        l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
        m = m_new

    m = tl.where(m == float("-inf"), 0.0, m)
    l = tl.where(l > 0.0, l, 1.0)

    for start in range(0, N, BLOCK):
        idx = start + cols
        x = tl.load(base + idx, mask=idx < N, other=float("-inf"))
        tl.store(out_base + idx, tl.exp(x - m) / l, mask=idx < N)


def online_softmax(x: torch.Tensor, block: int = 256) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    online_softmax_kernel[(m,)](x, out, n, BLOCK=block)
    return out


def main() -> None:
    header("第 07 课 · 参考答案", "Triton 在线 softmax")
    c = Checker("07 在线 softmax（答案）")

    for n in (1024, 1000, 8192):
        for block in (256, 1024):
            x = torch.randn(4, n, device=DEVICE)
            run_case(
                c,
                f"N={n} BLOCK={block}",
                lambda x=x, b=block: online_softmax(x, b),
                torch.softmax(x, -1),
                atol=1e-5,
            )

    x = torch.randn(2, 4096, device=DEVICE) * 40
    run_case(c, "大 logits", lambda: online_softmax(x, 512), torch.softmax(x, -1), atol=1e-5)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
