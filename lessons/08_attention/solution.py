"""第 08 课 · 毕业设计参考答案：分块 FlashAttention 前向。

先自己写。真卡住了再对照，重点看 TODO 里那 8 行在线更新。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import math  # noqa: E402

import torch  # noqa: E402
from _common import DEVICE, Checker, header, naive_attention, require_triton, run_case  # noqa: E402

require_triton()

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def fa_kernel(
    Q,
    K,
    V,
    Out,
    sm_scale,
    stride_qbh,
    stride_qm,
    stride_qd,
    stride_kbh,
    stride_kn,
    stride_kd,
    stride_vbh,
    stride_vn,
    stride_vd,
    stride_obh,
    stride_om,
    stride_od,
    N_CTX,
    NUM_M_BLOCKS,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid % NUM_M_BLOCKS
    pid_bh = pid // NUM_M_BLOCKS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    # TODO 1: 加载 Q
    q_ptrs = Q + pid_bh * stride_qbh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    if EVEN_M:
        q = tl.load(q_ptrs)
    else:
        q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    # TODO 2: 初始化状态
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    total_blocks = tl.cdiv(N_CTX, BLOCK_N)
    if CAUSAL:
        n_blocks = tl.minimum(tl.cdiv((pid_m + 1) * BLOCK_M, BLOCK_N), total_blocks)
    else:
        n_blocks = total_blocks

    k_base = K + pid_bh * stride_kbh
    v_base = V + pid_bh * stride_vbh

    for bn in range(0, n_blocks):
        start_n = bn * BLOCK_N
        n_offs = start_n + offs_n

        # TODO 3: 加载 K/V
        k_ptrs = k_base + n_offs[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = v_base + n_offs[:, None] * stride_vn + offs_d[None, :] * stride_vd
        if EVEN_N:
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        else:
            col_ok = n_offs[:, None] < N_CTX
            k = tl.load(k_ptrs, mask=col_ok, other=0.0)
            v = tl.load(v_ptrs, mask=col_ok, other=0.0)

        # TODO 4: qk / mask / 在线 softmax
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= n_offs[None, :], qk, -1.0e6)
        if not EVEN_N:
            qk = tl.where(n_offs[None, :] < N_CTX, qk, -1.0e6)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk = qk - m_ij[:, None]
        p = tl.exp(qk)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    # TODO 5: 归一化 + 写回
    out = acc / l_i[:, None]
    out_ptrs = Out + pid_bh * stride_obh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    if EVEN_M:
        tl.store(out_ptrs, out.to(Out.dtype.element_ty))
    else:
        tl.store(out_ptrs, out.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def flash_attn(q, k, v, causal=False, block_m=64, block_n=64):
    b, h, n, d = q.shape
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    bh = b * h
    qf, kf, vf = qc.view(bh, n, d), kc.view(bh, n, d), vc.view(bh, n, d)
    out = torch.empty_like(qf)
    num_m = triton.cdiv(n, block_m)
    fa_kernel[(num_m * bh,)](
        qf,
        kf,
        vf,
        out,
        1.0 / math.sqrt(d),
        qf.stride(0),
        qf.stride(1),
        qf.stride(2),
        kf.stride(0),
        kf.stride(1),
        kf.stride(2),
        vf.stride(0),
        vf.stride(1),
        vf.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        n,
        num_m,
        HEAD_DIM=d,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        CAUSAL=causal,
        EVEN_M=(n % block_m == 0),
        EVEN_N=(n % block_n == 0),
    )
    return out.view(b, h, n, d)


def main() -> None:
    header("第 08 课 · 参考答案", "分块 FlashAttention")
    c = Checker("08 FlashAttention（答案）")

    cases = [
        (1, 2, 128, 64, False),
        (2, 2, 256, 64, True),
        (1, 1, 100, 64, True),
        (2, 2, 512, 128, False),
    ]
    for b, h, n, d, causal in cases:
        q = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float16)
        k = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float16)
        v = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float16)
        ref = naive_attention(q, k, v, causal=causal)
        run_case(
            c,
            f"{b}x{h}x{n}x{d} causal={causal}",
            lambda q=q, k=k, v=v, causal=causal: flash_attn(q, k, v, causal=causal),
            ref,
            atol=1e-2,
            rtol=1e-2,
        )

    raise SystemExit(0 if c.summary() else 1)


if __name__ == "__main__":
    main()
