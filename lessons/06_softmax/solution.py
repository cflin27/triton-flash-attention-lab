"""第 06 课 · 练习参考答案：分块 softmax（三遍扫描）。"""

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
def softmax_chunked_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    out_base = out_ptr + row * N
    cols = tl.arange(0, BLOCK)

    # ---- pass 1: 全局最大值 ----
    m = -float("inf")
    for start in range(0, N, BLOCK):
        idx = start + cols
        x = tl.load(base + idx, mask=idx < N, other=float("-inf"))
        m = tl.maximum(m, tl.max(x, 0))

    # 整行都是 -inf 时保护一下
    m = tl.where(m == float("-inf"), 0.0, m)

    # ---- pass 2: 分母 ----
    s = 0.0
    for start in range(0, N, BLOCK):
        idx = start + cols
        x = tl.load(base + idx, mask=idx < N, other=float("-inf"))
        s += tl.sum(tl.exp(x - m), 0)

    s = tl.where(s > 0.0, s, 1.0)

    # ---- pass 3: 写回 ----
    for start in range(0, N, BLOCK):
        idx = start + cols
        x = tl.load(base + idx, mask=idx < N, other=float("-inf"))
        tl.store(out_base + idx, tl.exp(x - m) / s, mask=idx < N)


def softmax_chunked(x: torch.Tensor, block: int = 256) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    softmax_chunked_kernel[(m,)](x, out, n, BLOCK=block)
    return out


def main() -> None:
    header("第 06 课 · 参考答案", "分块 softmax（三遍扫描）")
    c = Checker("06 softmax（答案）")

    for n in (1024, 1000, 8192):
        for block in (256, 1024):
            x = torch.randn(4, n, device=DEVICE)
            run_case(
                c,
                f"N={n} BLOCK={block}",
                lambda x=x, b=block: softmax_chunked(x, b),
                torch.softmax(x, -1),
                atol=1e-5,
            )

    x = torch.randn(4, 2048, device=DEVICE) * 30
    run_case(c, "大 logits", lambda: softmax_chunked(x, 256), torch.softmax(x, -1), atol=1e-5)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
