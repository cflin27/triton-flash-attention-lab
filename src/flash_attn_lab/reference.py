"""FlashAttention 的 PyTorch 参考实现（oracle / 对照组）。

!!! 这不是我们要写的算子 !!!

它把完整的注意力分数矩阵 S = QK^T 显式算出来再 softmax，显存 O(N^2)，
慢且吃显存，但逻辑最直白。任何 Triton kernel 的输出都要和它在误差内一致。

可在 CPU / CUDA / NPU 上运行（NPU 需要先 import torch_npu）。
"""

from __future__ import annotations

import math

import torch


def attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    sm_scale: float | None = None,
    upcast: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """朴素注意力。

    Args:
        q, k, v: (B, H, N, D)，dtype 任意浮点（fp16/bf16/fp32）
        causal: 是否因果 mask（下三角可见）
        sm_scale: softmax 前的缩放，默认 1/sqrt(D)
        upcast: 是否上溢到 fp32 计算（推荐 True，作为真值基准）

    Returns:
        out: (B, H, N, D)，dtype 与 v 相同
        lse: (B, H, N) fp32，log-sum-exp（自然对数），便于调试 / 反传
    """
    assert q.shape == k.shape == v.shape, (q.shape, k.shape, v.shape)
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    b, h, n, d = q.shape
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(d)

    out_dtype = v.dtype
    cdt = torch.float32 if upcast else q.dtype
    qf, kf, vf = q.to(cdt), k.to(cdt), v.to(cdt)

    # S = Q K^T * scale      (B,H,N,N)
    s = torch.matmul(qf, kf.transpose(-2, -1)) * sm_scale

    if causal:
        # tril: 第 i 行只看 j <= i
        idx = torch.arange(n, device=q.device)
        mask = idx[:, None] >= idx[None, :]
        s = s.masked_fill(~mask, torch.finfo(cdt).min)

    lse = torch.logsumexp(s, dim=-1)  # (B,H,N)
    p = torch.softmax(s, dim=-1)
    out = torch.matmul(p, vf).to(out_dtype)
    return out, lse


def attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
) -> torch.Tensor:
    """用 PyTorch 官方 SDPA 做第二重校验（它内部也会选 flash / mem-efficient kernel）。

    注意：某些后端（老版本 torch_npu）不一定实现了 SDPA，测试里要做 try/except。
    """
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
    return out


def reference_summary() -> str:
    """一句话说明参考实现的复杂度，打印用。"""
    return "naive attention: 显存 O(B*H*N^2)，时间 O(B*H*N^2*D)"
