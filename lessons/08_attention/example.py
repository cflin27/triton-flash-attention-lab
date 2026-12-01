"""第 08 课 · 例题：attention v0（整行一个 block，仅用于理解）。

跑通它，重点看两个 tl.dot 的 shape 和因果 mask 的写法。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import math  # noqa: E402

import torch  # noqa: E402
from _common import DEVICE, Checker, header, naive_attention, require_triton  # noqa: E402

require_triton()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def attn_v0_kernel(
    Q,
    K,
    V,
    Out,
    N_CTX,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)  # 要求 BLOCK_N >= N_CTX
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_m[:, None] < N_CTX, other=0.0
    )  # (BM, D)
    k = tl.load(
        K + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_n[:, None] < N_CTX, other=0.0
    )  # (BN, D)
    v = tl.load(V + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=offs_n[:, None] < N_CTX, other=0.0)

    qk = tl.dot(q, tl.trans(k)) * sm_scale  # (BM, BN)

    col_ok = offs_n[None, :] < N_CTX
    qk = tl.where(col_ok, qk, -1.0e6)
    if CAUSAL:
        qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -1.0e6)

    p = tl.exp(qk - tl.max(qk, 1)[:, None])# (BM, BN)
    p = tl.where(col_ok, p, 0.0)
    acc = tl.dot(p.to(v.dtype), v)  # (BM, D)
    out = acc / tl.sum(p, 1)[:, None]

    tl.store(
        Out + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        out.to(Out.dtype.element_ty),
        mask=offs_m[:, None] < N_CTX,
    )


def attention_v0(q, k, v, causal=False, block_m=32):
    b, h, n, d = q.shape
    assert n <= 128, "v0 要求 N <= BLOCK_N（教学用，真实场景必须分块）"
    out = torch.empty_like(q)
    for i in range(b * h):
        qi = q.view(b * h, n, d)[i : i + 1]
        ki = k.view(b * h, n, d)[i]
        vi = v.view(b * h, n, d)[i]
        oi = out.view(b * h, n, d)[i : i + 1]
        attn_v0_kernel[(triton.cdiv(n, block_m),)](
            qi,
            ki,
            vi,
            oi,
            n,
            1.0 / math.sqrt(d),
            HEAD_DIM=d,
            BLOCK_M=block_m,
            BLOCK_N=triton.next_power_of_2(n),
            CAUSAL=causal,
        )
    return out


def main() -> None:
    header("第 08 课 · 例题", "attention v0（两个 dot）")
    c = Checker("例题自检")

    for causal in (False, True):
        for b, h, n, d in [(1, 2, 64, 32), (2, 2, 128, 64)]:
            q = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float16)
            k = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float16)
            v = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float16)
            out = attention_v0(q, k, v, causal=causal)
            ref = naive_attention(q, k, v, causal=causal)
            c.close(f"v0 causal={causal} {b}x{h}x{n}x{d}", out, ref, atol=1e-2, rtol=1e-2)

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
