"""第 06 课 · 练习：分块 softmax（三遍扫描）。

要求：BLOCK < N，也就是一行必须分多次读完。
    pass 1: 求全局 max
    pass 2: 求 sum(exp(x - m))
    pass 3: 写 exp(x - m) / s

提示：
  - 加载时越界位置用 other=float("-inf")
  - 如果整行都是 -inf，m 会是 -inf，要保护（否则 x - m = nan）
  - 分母 s 可能为 0，除之前也要保护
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
def softmax_chunked_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    out_base = out_ptr + row * N
    cols = tl.arange(0, BLOCK)

    # TODO: pass 1 —— 扫所有块，求 m
    # m = ...
    m = float("-inf")
    for n0 in range(0,N,BLOCK):
        x0 = tl.load(base+n0+cols,mask=n0+cols<N,other=float("-inf"))
        m=max(m,tl.max(x0,0))
    m=tl.where(m==float("-inf"),0.0,m)
    # TODO: pass 2 —— 再扫一遍，求 s
    # s = ...
    s=0.0
    for n0 in range(0,N,BLOCK):
        x0 = tl.load(base+n0+cols,mask=n0+cols<N,other=float("-inf"))
        s+=tl.sum(tl.exp(x0-m),0)
    s=tl.where(s!=0,s,1.0)

    # TODO: pass 3 —— 再扫一遍，写 exp(x - m) / s
    for n0 in range(0,N,BLOCK):
        x0 = tl.load(base+n0+cols,mask=n0+cols<N,other=float("-inf"))
        tl.store(out_base+n0+cols,tl.exp(x0-m)/s,mask=n0+cols<N)



def softmax_chunked(x: torch.Tensor, block: int = 256) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    softmax_chunked_kernel[(m,)](x, out, n, BLOCK=block)
    return out


def main() -> None:
    header("第 06 课 · 练习", "分块 softmax（三遍扫描）")
    c = Checker("06 softmax")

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

    # 大 logits
    x = torch.randn(4, 2048, device=DEVICE) * 30
    run_case(c, "大 logits", lambda: softmax_chunked(x, 256), torch.softmax(x, -1), atol=1e-5)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
