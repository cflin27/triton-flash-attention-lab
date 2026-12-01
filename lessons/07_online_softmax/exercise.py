"""第 07 课 · 练习：Triton 版在线 softmax。

一行一个 program，沿行方向分块。两遍扫描：
    第一遍：维护 (m, l)
    第二遍：写 exp(x - m) / l

TODO：补完两个循环体。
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
def online_softmax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    out_base = out_ptr + row * N
    cols = tl.arange(0, BLOCK)

    # ---- 第一遍：维护 (m, l) ----
    m = -float("inf")
    l = 0.0
    for start in range(0, N, BLOCK):
        idx = start + cols
        x = tl.load(base + idx, mask=idx < N, other=float("-inf"))

        # TODO:
        #   m_new = max(m, 本块最大值)
        #   l = l * exp(m - m_new) + sum(exp(x - m_new))
        #   m = m_new
        m_new = max(m,tl.max(x,0))
        alpha = tl.exp(m-m_new)
        l = l*alpha + tl.sum(tl.exp(x-m_new),0)
        m = m_new

    # 保护：整行 -inf / 分母为 0
    m = tl.where(m == float("-inf"), 0.0, m)
    l = tl.where(l > 0.0, l, 1.0)

    # ---- 第二遍：写回 ----
    for start in range(0, N, BLOCK):
        idx = start + cols
        x = tl.load(base + idx, mask=idx < N, other=float("-inf"))
        # TODO: 写 exp(x - m) / l
        tl.store(out_base+idx,tl.exp(x-m)/l,mask=idx<N)


def online_softmax(x: torch.Tensor, block: int = 256) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    online_softmax_kernel[(m,)](x, out, n, BLOCK=block)
    return out


def main() -> None:
    header("第 07 课 · 练习", "Triton 在线 softmax")
    c = Checker("07 在线 softmax")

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
